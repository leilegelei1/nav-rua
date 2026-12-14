"""Explore mapping facade: start / update / frontiers / save."""

from __future__ import annotations

import base64
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from tools.map.crop import crop_to_known
from tools.map.frontier import (
    align_bool_mask_to_occ,
    extract_frontiers,
    remap_frontiers_to_occ,
)
from tools.map.frontier import select_frontier as pick_frontier
from tools.map.gvd import extract_gvd_key_nodes, extract_gvd_mask
from tools.map.astar import plan_astar_path_world
from tools.map.gvd_graph import plan_gvd_path_world
from tools.map.io import save_occupancy_map
from tools.map.memory import (
    MemoryStore,
    SpatialHasher,
    SpatialMemoryIndex,
    VlmFifoWorker,
    make_keyframe,
)
from tools.map.observation import FullObservation, parse_full_observation
from tools.map.occupancy import create_empty_grid, ensure_covers_world, integrate_depth
from tools.map.timing import TimingStats, timed
from tools.map.types import Frontier, MapperConfig, MapMeta, OccupancyGrid, PoseXZYaw

try:
    from mcp_vlnce.client import VlnceClient
    from mcp_vlnce.pose import StartFrame
except ImportError:  # pragma: no cover
    from mcps.mcp_vlnce.client import VlnceClient  # type: ignore
    from mcps.mcp_vlnce.pose import StartFrame  # type: ignore


class ExploreMapper:
    """Online occupancy + GVD frontiers + spatial-hash keyframe memory."""

    def __init__(
        self,
        client: VlnceClient,
        map_dir: str | Path,
        config: MapperConfig | None = None,
        *,
        vlm_factory: Any | None = None,
    ) -> None:
        self.client = client
        self.map_dir = Path(map_dir)
        self.map_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or MapperConfig()
        self.start_frame: StartFrame | None = None
        self.occ: OccupancyGrid | None = None
        self.episode_id: str | None = None
        self._last_pose: PoseXZYaw | None = None
        self._last_obs: FullObservation | None = None
        self._gvd_mask = None  # dense skeleton edges (for planning)
        self._gvd_nodes = None  # topological endpoints / junctions (viz + frontier)
        self._lock = threading.RLock()
        self._frontiers: list[Frontier] = []
        self.timing = TimingStats()

        self.hasher = SpatialHasher(
            distance_m=self.config.spatial_distance_m,
            yaw_deg=self.config.spatial_yaw_deg,
        )
        # Always persist map_layer (+ optional keyframes) in SQLite.
        self.store = MemoryStore(self.map_dir / "map_memory.db")
        self.index = SpatialMemoryIndex(hasher=self.hasher)
        self._vlm_worker: VlmFifoWorker | None = None
        if self.config.enable_vlm_memory:
            self._vlm_worker = VlmFifoWorker(
                store=self.store,
                index=self.index,
                capacity=int(self.config.vlm_fifo_capacity),
                ingest_interval_sec=float(self.config.vlm_fifo_interval_sec),
                vlm_host=self.config.vlm_host,
                vlm_model=self.config.vlm_model,
                vlm_api_key=self.config.vlm_api_key,
                vlm_provider=self.config.vlm_provider,
                vlm_temperature=float(self.config.vlm_temperature),
                vlm_timeout_sec=float(self.config.vlm_timeout_sec),
                vlm_think=bool(self.config.vlm_think),
                vlm_factory=vlm_factory,
            )

    @property
    def vlm_memory_enabled(self) -> bool:
        return bool(self.config.enable_vlm_memory)

    def memory_count(self) -> int:
        return 0 if self.store is None else self.store.count()

    def memory_vlm_done_count(self) -> int:
        return 0 if self.store is None else self.store.count_vlm_done()

    def memory_progress(self) -> dict[str, Any]:
        """Keyframe / VLM FIFO progress for agent polling."""
        keyframes = self.memory_count()
        vlm_done = self.memory_vlm_done_count()
        pending = max(0, keyframes - vlm_done)
        fifo = None if self._vlm_worker is None else dict(self._vlm_worker.stats)
        fifo_busy = bool(
            fifo is not None
            and (int(fifo.get("queued", 0)) > 0 or int(fifo.get("inflight", 0)) > 0)
        )
        return {
            "vlm_memory_enabled": self.vlm_memory_enabled,
            "keyframe_count": keyframes,
            "vlm_done_count": vlm_done,
            "vlm_pending_count": pending,
            "vlm_fifo": fifo,
            "vlm_fifo_busy": fifo_busy,
            "vlm_complete": (not self.vlm_memory_enabled)
            or (pending == 0 and not fifo_busy),
        }

    def flush_memory(self, timeout_s: float = 120.0) -> None:
        """Wait for the VLM FIFO to drain."""
        if self._vlm_worker is not None:
            self._vlm_worker.flush(timeout_s=timeout_s)

    def enqueue_pending_vlm(self, *, limit: int = 10_000) -> int:
        """Force-enqueue keyframes that still need VLM (catch up dropped FIFO items)."""
        if self._vlm_worker is None or self.store is None:
            return 0
        ids = self.store.list_vlm_pending_ids(limit=limit)
        n = 0
        for rid in ids:
            if self._vlm_worker.enqueue(int(rid), force=True):
                n += 1
        return n

    def drain_vlm_memory(
        self,
        *,
        timeout_s: float = 1800.0,
        poll_s: float = 1.0,
        should_cancel: Callable[[], bool] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Re-queue unfinished keyframes and wait until VLM catches up or timeout."""
        if not self.vlm_memory_enabled or self._vlm_worker is None:
            prog = self.memory_progress()
            prog["drained"] = True
            prog["stop_reason"] = "vlm_disabled"
            return prog

        deadline = time.monotonic() + max(1.0, float(timeout_s))
        last_enqueue = 0.0
        stop_reason = "timeout"
        while time.monotonic() < deadline:
            if should_cancel is not None and should_cancel():
                stop_reason = "cancelled"
                break
            # Periodically refill FIFO with remaining pending ids (capacity-limited).
            now = time.monotonic()
            if now - last_enqueue >= 2.0 or (
                self._vlm_worker.idle() and self.memory_progress()["vlm_pending_count"] > 0
            ):
                self.enqueue_pending_vlm()
                last_enqueue = now
            prog = self.memory_progress()
            if on_progress is not None:
                on_progress(prog)
            if prog["vlm_complete"]:
                stop_reason = "complete"
                break
            time.sleep(max(0.2, float(poll_s)))
        prog = self.memory_progress()
        prog["drained"] = bool(prog["vlm_complete"])
        prog["stop_reason"] = stop_reason
        return prog

    def close(self) -> None:
        """Flush + stop VLM worker."""
        if self._vlm_worker is not None:
            self._vlm_worker.close()
            self._vlm_worker = None

    def start_mapping(
        self,
        *,
        clear_memory: bool = True,
        resume: bool = False,
    ) -> dict[str, Any]:
        """Start or resume online mapping in a fixed map frame (start_baselink).

        ``resume=True`` loads occupancy/GVD + persisted ``start_frame`` from the
        scene DB and continues integrating. Without a saved start_frame the call
        falls back to creating a new map frame from the current world pose.
        """
        if resume and self.store is not None and not clear_memory:
            layer = self.store.load_map_layer()
            if layer is not None:
                resumed = self._try_resume_from_layer(layer)
                if resumed is not None:
                    return resumed
                # Old DB without start_frame cannot stay in the same map系 — rebuild.
                clear_memory = True

        payload = self.client.full_observation()
        self.start_frame = StartFrame.from_world(
            payload["position"], payload["rotation"]
        )
        obs = parse_full_observation(payload, start_frame=self.start_frame)
        self.episode_id = obs.episode_id
        self.occ = create_empty_grid(self.config)
        self._gvd_mask = None
        self._gvd_nodes = None
        self._frontiers = []
        self._last_pose = obs.pose_start
        self._last_obs = obs

        if clear_memory and self.store is not None:
            self.store.clear()
            self.index.clear()
        else:
            self._rebuild_index_from_store()

        self.occ = integrate_depth(
            self.occ, obs.depth, obs.pose_start, obs.intrinsics, self.config
        )
        self._refresh_topology()
        wrote = self._save_keyframe(obs, note="start")
        return {
            "ok": True,
            "resumed": False,
            "episode_id": self.episode_id,
            "pose": obs.pose_start.as_dict() if obs.pose_start else None,
            "frontiers": len(self._frontiers),
            "memory": self.memory_count(),
            "memory_vlm_done": self.memory_vlm_done_count(),
            "keyframe_written": wrote,
            "vlm_memory_enabled": self.vlm_memory_enabled,
            "map_frame": "start_baselink",
            "start_frame": self.start_frame.to_dict(),
        }

    def _rebuild_index_from_store(self) -> None:
        self.index.clear()
        if self.store is None:
            return
        for rec in self.store.list_all():
            self.index.upsert(rec)

    def _try_resume_from_layer(self, layer: Any) -> dict[str, Any] | None:
        meta = layer.meta() if hasattr(layer, "meta") else {}
        raw_sf = meta.get("start_frame") if isinstance(meta, dict) else None
        if not isinstance(raw_sf, dict):
            return None
        try:
            self.start_frame = StartFrame.from_dict(raw_sf)
        except Exception:  # noqa: BLE001
            return None

        self.occ = layer.to_occupancy()
        try:
            self._gvd_mask = layer.to_gvd_mask()
            self._gvd_nodes = layer.to_gvd_nodes()
        except Exception:  # noqa: BLE001
            self._gvd_mask = None
            self._gvd_nodes = None
        self._rebuild_index_from_store()

        payload = self.client.full_observation()
        obs = parse_full_observation(payload, start_frame=self.start_frame)
        self.episode_id = obs.episode_id or (
            meta.get("episode_id") if isinstance(meta, dict) else None
        )
        self._last_pose = obs.pose_start
        self._last_obs = obs
        self.occ = integrate_depth(
            self.occ, obs.depth, obs.pose_start, obs.intrinsics, self.config
        )
        self._refresh_topology()
        wrote = self._save_keyframe(obs, note="resume")
        return {
            "ok": True,
            "resumed": True,
            "episode_id": self.episode_id,
            "pose": obs.pose_start.as_dict() if obs.pose_start else None,
            "frontiers": len(self._frontiers),
            "memory": self.memory_count(),
            "memory_vlm_done": self.memory_vlm_done_count(),
            "keyframe_written": wrote,
            "vlm_memory_enabled": self.vlm_memory_enabled,
            "map_frame": "start_baselink",
            "start_frame": self.start_frame.to_dict(),
            "occ_shape": [int(self.occ.height), int(self.occ.width)],
        }

    def sync_pose_from_step(self, payload: dict[str, Any]) -> PoseXZYaw:
        """Update pose/RGB from a VLNCE ``/step`` response without depth fusion.

        Intentionally **does not** take the map lock so path_follow is not blocked
        by slow async ``integrate_depth``.
        """
        if self.start_frame is None:
            raise RuntimeError("call start_mapping() before sync_pose_from_step()")
        rel = self.start_frame.relative(payload["position"], payload["rotation"])
        pose = PoseXZYaw(x=rel.x, y=rel.y, z=rel.z, yaw_deg=rel.yaw_deg)
        self._last_pose = pose
        if self._last_obs is not None:
            obs = self._last_obs
            if payload.get("rgb_base64"):
                obs.rgb_jpeg = base64.b64decode(payload["rgb_base64"])
            obs.pose_start = pose
            obs.position_world = [float(x) for x in payload["position"]]
            obs.rotation_xyzw = [float(x) for x in payload["rotation"]]
            obs.steps = int(payload.get("steps", obs.steps))
        return pose

    def ingest_full_observation(
        self,
        payload: dict[str, Any],
        *,
        integrate: bool = True,
        refresh_topology: bool = True,
        save_keyframe: bool | None = None,
        note: str = "",
        update_control_pose: bool = True,
    ) -> dict[str, Any]:
        """Ingest an already-fetched ``/full_observation`` payload (thread-safe)."""
        if self.start_frame is None:
            raise RuntimeError("call start_mapping() before ingest_full_observation()")
        obs = parse_full_observation(payload, start_frame=self.start_frame)
        assert obs.pose_start is not None

        # Snapshot under lock, fuse outside lock, then commit.
        with self._lock:
            if self.occ is None:
                raise RuntimeError("occupancy grid not initialized")
            self.episode_id = obs.episode_id or self.episode_id
            self._last_obs = obs
            if update_control_pose:
                self._last_pose = obs.pose_start
            occ_work = self.occ
            old_ox = occ_work.origin_x
            old_oz = occ_work.origin_z
            old_res = occ_work.resolution
            old_shape = occ_work.grid.shape
            old_gvd = None if self._gvd_mask is None else self._gvd_mask.copy()
            old_nodes = None if self._gvd_nodes is None else self._gvd_nodes.copy()
            old_frontiers = list(self._frontiers)
            config = self.config

        if integrate:
            with timed(self.timing, "integrate_depth"):
                # Mutates occ_work in place (same object as self.occ).
                occ_work = integrate_depth(
                    occ_work, obs.depth, obs.pose_start, obs.intrinsics, config
                )

        with self._lock:
            self.occ = occ_work
            if refresh_topology:
                self._refresh_topology()
            elif old_gvd is not None and (
                old_ox != self.occ.origin_x
                or old_oz != self.occ.origin_z
                or old_shape != self.occ.grid.shape
            ):
                with timed(self.timing, "align_frozen_gvd"):
                    self._gvd_mask = align_bool_mask_to_occ(
                        old_gvd,
                        old_origin_x=old_ox,
                        old_origin_z=old_oz,
                        old_resolution=old_res,
                        occ=self.occ,
                    )
                    self._gvd_nodes = (
                        None
                        if old_nodes is None
                        else align_bool_mask_to_occ(
                            old_nodes,
                            old_origin_x=old_ox,
                            old_origin_z=old_oz,
                            old_resolution=old_res,
                            occ=self.occ,
                        )
                    )
                    self._frontiers = remap_frontiers_to_occ(old_frontiers, self.occ)

            wrote = False
            # Default: always persist keyframes (poses+images). VLM enrichment is optional.
            do_save = True if save_keyframe is None else bool(save_keyframe)
            if do_save:
                wrote = self._save_keyframe(obs, note=note)

            known = int(((self.occ.grid == 0) | (self.occ.grid == 1)).sum())
            pose = (
                self._last_pose.as_dict()
                if self._last_pose is not None
                else obs.pose_start.as_dict()
            )
            return {
                "ok": True,
                "episode_id": self.episode_id,
                "steps": obs.steps,
                "pose": pose,
                "known_cells": known,
                "frontiers": len(self._frontiers),
                "keyframe_written": wrote,
                "memory": self.memory_count(),
                "memory_vlm_done": self.memory_vlm_done_count(),
                "vlm_memory_enabled": self.vlm_memory_enabled,
                "vlm_fifo": None
                if self._vlm_worker is None
                else self._vlm_worker.stats,
            }

    def update_from_observation(
        self,
        *,
        integrate: bool = True,
        refresh_topology: bool = False,
        save_keyframe: bool | None = None,
        note: str = "",
        update_control_pose: bool = True,
    ) -> dict[str, Any]:
        payload = self.client.full_observation()
        return self.ingest_full_observation(
            payload,
            integrate=integrate,
            refresh_topology=refresh_topology,
            save_keyframe=save_keyframe,
            note=note,
            update_control_pose=update_control_pose,
        )

    def get_frontiers(self) -> list[Frontier]:
        with self._lock:
            return list(self._frontiers)

    def select_frontier(self) -> Frontier | None:
        with self._lock:
            if self._last_pose is None:
                return self._frontiers[0] if self._frontiers else None
            return pick_frontier(
                self._frontiers,
                self._last_pose,
                dist_power=self.config.frontier_dist_power,
                heading_weight=self.config.frontier_heading_weight,
                occ=self.occ,
                gvd_mask=self._gvd_mask,
                inflate_m=self.config.gvd_inflate_m,
            )

    def plan_to_frontier(
        self,
        frontier: Frontier | None = None,
    ) -> list[tuple[float, float]]:
        """GVD-graph path from current pose to a frontier (world xz).

        Autonomous mapping stays on the skeleton: do not soft-cut through
        unknown/occupied the way VLN ``plan_to_pose`` / image-nav does.
        """
        with self._lock:
            if self.occ is None or self._last_pose is None:
                raise RuntimeError("call start_mapping() before plan_to_frontier()")
            if frontier is not None:
                target = frontier
            else:
                target = pick_frontier(
                    self._frontiers,
                    self._last_pose,
                    dist_power=self.config.frontier_dist_power,
                    heading_weight=self.config.frontier_heading_weight,
                    occ=self.occ,
                    gvd_mask=self._gvd_mask,
                    inflate_m=self.config.gvd_inflate_m,
                )
            if target is None:
                return []
            return plan_gvd_path_world(
                self.occ,
                self._last_pose,
                target.x,
                target.z,
                gvd_mask=self._gvd_mask,
                simplify=True,
                inflate_m=self.config.gvd_inflate_m,
            )

    def ensure_covers_world(
        self,
        x: float,
        z: float,
        *,
        margin_cells: int = 2,
    ) -> dict[str, object]:
        """Expand occupancy so ``(x,z)`` is in-bounds; new cells stay UNKNOWN."""
        with self._lock:
            if self.occ is None:
                raise RuntimeError("call start_mapping() before ensure_covers_world()")
            before = (int(self.occ.height), int(self.occ.width))
            old_origin = (float(self.occ.origin_x), float(self.occ.origin_z))
            self.occ = ensure_covers_world(
                self.occ,
                x=float(x),
                z=float(z),
                margin_cells=int(margin_cells),
            )
            after = (int(self.occ.height), int(self.occ.width))
            expanded = before != after or old_origin != (
                float(self.occ.origin_x),
                float(self.occ.origin_z),
            )
            if expanded:
                if self._gvd_mask is not None:
                    self._gvd_mask = align_bool_mask_to_occ(
                        self._gvd_mask,
                        old_origin_x=old_origin[0],
                        old_origin_z=old_origin[1],
                        old_resolution=float(self.occ.resolution),
                        occ=self.occ,
                    )
                if self._gvd_nodes is not None:
                    self._gvd_nodes = align_bool_mask_to_occ(
                        self._gvd_nodes,
                        old_origin_x=old_origin[0],
                        old_origin_z=old_origin[1],
                        old_resolution=float(self.occ.resolution),
                        occ=self.occ,
                    )
                self._frontiers = remap_frontiers_to_occ(self._frontiers, self.occ)
            gx, gz = self.occ.world_to_grid(float(x), float(z))
            label = None
            if self.occ.in_bounds(gx, gz):
                label = int(self.occ.grid[gz, gx])
            return {
                "expanded": expanded,
                "shape": {"height": after[0], "width": after[1]},
                "goal_cell": {"gx": gx, "gz": gz},
                "goal_label": label,
                "in_bounds": bool(self.occ.in_bounds(gx, gz)),
            }

    def plan_to_pose(
        self,
        goal_x: float,
        goal_z: float,
        *,
        start: PoseXZYaw | None = None,
        simplify: bool = True,
    ) -> list[tuple[float, float]]:
        """Soft-cost A* to an arbitrary start_baselink ``(x, z)`` (VLN / image-nav)."""
        with self._lock:
            if self.occ is None:
                raise RuntimeError("call start_mapping() before plan_to_pose()")
            pose = start if start is not None else self._last_pose
            if pose is None:
                raise RuntimeError("no current pose for planning")
            # Image-nav goals can lie beyond the current canvas → grow as UNKNOWN.
            old_origin = (float(self.occ.origin_x), float(self.occ.origin_z))
            before = (int(self.occ.height), int(self.occ.width))
            self.occ = ensure_covers_world(
                self.occ, x=float(goal_x), z=float(goal_z), margin_cells=2
            )
            after = (int(self.occ.height), int(self.occ.width))
            if before != after or old_origin != (
                float(self.occ.origin_x),
                float(self.occ.origin_z),
            ):
                if self._gvd_mask is not None:
                    self._gvd_mask = align_bool_mask_to_occ(
                        self._gvd_mask,
                        old_origin_x=old_origin[0],
                        old_origin_z=old_origin[1],
                        old_resolution=float(self.occ.resolution),
                        occ=self.occ,
                    )
                if self._gvd_nodes is not None:
                    self._gvd_nodes = align_bool_mask_to_occ(
                        self._gvd_nodes,
                        old_origin_x=old_origin[0],
                        old_origin_z=old_origin[1],
                        old_resolution=float(self.occ.resolution),
                        occ=self.occ,
                    )
                self._frontiers = remap_frontiers_to_occ(self._frontiers, self.occ)
            cfg = self.config
            return plan_astar_path_world(
                self.occ,
                pose,
                float(goal_x),
                float(goal_z),
                free_cost=cfg.astar_free_cost,
                unknown_cost=cfg.astar_unknown_cost,
                occupied_cost=cfg.astar_occupied_cost,
                robot_radius_m=cfg.robot_radius_m,
                simplify=bool(simplify),
            )

    def persist_map_layer(self, *, crop: bool = False) -> bool:
        """Upsert current occupancy + GVD into ``map_layer`` (same DB as keyframes)."""
        if self.store is None or self.occ is None:
            return False
        if crop:
            occ = crop_to_known(self.occ, self.config)
            gvd = extract_gvd_mask(
                occ,
                inflate_m=self.config.gvd_inflate_m,
                spur_prune_m=self.config.gvd_spur_prune_m,
            )
            nodes = extract_gvd_key_nodes(gvd)
            frontiers = extract_frontiers(occ, nodes, self.config)
        else:
            occ = self.occ
            gvd = self._gvd_mask
            nodes = self._gvd_nodes
            if (
                gvd is None
                or nodes is None
                or gvd.shape != occ.grid.shape
                or nodes.shape != occ.grid.shape
            ):
                return False
            frontiers = list(self._frontiers)

        meta = MapMeta(
            frame="start_baselink",
            resolution=self.config.resolution,
            episode_id=self.episode_id,
            params=asdict(self.config),
            frontiers=[f.as_dict() for f in frontiers],
        )
        meta_dict = meta.to_dict()
        meta_dict.update(
            {
                "origin_x": occ.origin_x,
                "origin_z": occ.origin_z,
                "height": occ.height,
                "width": occ.width,
                "cropped": bool(crop),
                # Fixed map frame: world pose of map origin (required for resume).
                "start_frame": None
                if self.start_frame is None
                else self.start_frame.to_dict(),
            }
        )
        self.store.upsert_map_layer(
            occ=occ,
            gvd_mask=gvd,
            gvd_nodes=nodes,
            episode_id=self.episode_id,
            meta=meta_dict,
        )
        return True

    def save_map(
        self,
        out_dir: str | Path | None = None,
        *,
        flush_timeout_s: float | None = None,
    ) -> Path:
        if self.occ is None:
            raise RuntimeError("call start_mapping() before save_map()")

        # Default: short flush so callers can continue draining VLM in a status loop.
        if flush_timeout_s is None:
            flush_timeout_s = 5.0 if self.config.enable_vlm_memory else 1.0
        self.flush_memory(timeout_s=float(flush_timeout_s))
        out = Path(out_dir) if out_dir is not None else self.map_dir
        self.persist_map_layer(crop=True)
        layer = None if self.store is None else self.store.load_map_layer()
        if layer is None:
            raise RuntimeError("persist_map_layer failed; no map_layer in DB")
        cropped = layer.to_occupancy()
        gvd = layer.to_gvd_mask()
        nodes = layer.to_gvd_nodes()
        meta_raw = layer.meta()
        meta = MapMeta(
            frame=str(meta_raw.get("frame", "start_baselink")),
            resolution=float(meta_raw.get("resolution", cropped.resolution)),
            episode_id=meta_raw.get("episode_id", self.episode_id),
            params=meta_raw.get("params")
            if isinstance(meta_raw.get("params"), dict)
            else asdict(self.config),
            frontiers=list(meta_raw.get("frontiers") or []),
        )
        return save_occupancy_map(
            out,
            cropped,
            meta,
            gvd_mask=gvd,
            gvd_nodes=nodes,
            memory_db_src=None if self.store is None else self.store.db_path,
        )

    def refresh_topology(self) -> dict[str, Any]:
        """Recompute GVD + frontiers from the current occupancy (call at goals)."""
        with self._lock:
            t0 = time.perf_counter()
            self._refresh_topology()
            elapsed = time.perf_counter() - t0
            gvd_cells = 0 if self._gvd_mask is None else int(self._gvd_mask.sum())
            gvd_nodes = 0 if self._gvd_nodes is None else int(self._gvd_nodes.sum())
            print(
                f"[topology] refresh frontiers={len(self._frontiers)} "
                f"gvd_cells={gvd_cells} gvd_nodes={gvd_nodes} "
                f"gvd={self.timing.last_s.get('extract_gvd', 0)*1000:.1f}ms "
                f"frontier={self.timing.last_s.get('extract_frontiers', 0)*1000:.1f}ms "
                f"total={elapsed*1000:.1f}ms "
                f"grid={None if self.occ is None else self.occ.grid.shape}",
                flush=True,
            )
            return {
                "ok": True,
                "frontiers": len(self._frontiers),
                "gvd_cells": gvd_cells,
                "gvd_nodes": gvd_nodes,
                "elapsed_s": elapsed,
            }

    def _refresh_topology(self) -> None:
        assert self.occ is not None
        with timed(self.timing, "extract_gvd"):
            self._gvd_mask = extract_gvd_mask(
                self.occ,
                inflate_m=self.config.gvd_inflate_m,
                spur_prune_m=self.config.gvd_spur_prune_m,
            )
            self._gvd_nodes = extract_gvd_key_nodes(self._gvd_mask)
        with timed(self.timing, "extract_frontiers"):
            self._frontiers = extract_frontiers(self.occ, self._gvd_nodes, self.config)
        # Online checkpoint: map_layer used to be empty until final save_map.
        self.persist_map_layer(crop=False)

    def _save_keyframe(self, obs: FullObservation, note: str = "") -> bool:
        """Sync insert keyframe; enqueue VLM enrichment asynchronously when enabled."""
        if self.store is None:
            return False
        pose = obs.pose_start
        if pose is None:
            return False
        if self.index.get_by_pose(pose.x, pose.y, pose.z, pose.yaw_deg) is not None:
            return False
        # Full SE3 agent + camera pose in map frame (start_baselink).
        assert self.start_frame is not None
        p_map, r_map = self.start_frame.relative_se3(
            obs.position_world, obs.rotation_xyzw
        )
        q_map = r_map.as_quat()  # xyzw
        sh = float(obs.intrinsics.sensor_height)
        p_cam = p_map + r_map.apply([0.0, sh, 0.0])
        record = make_keyframe(
            hasher=self.hasher,
            x=pose.x,
            y=pose.y,
            z=pose.z,
            yaw_deg=pose.yaw_deg,
            step=obs.steps,
            image=obs.rgb_jpeg,
            note=note,
            depth=obs.depth,
            qx=float(q_map[0]),
            qy=float(q_map[1]),
            qz=float(q_map[2]),
            qw=float(q_map[3]),
            cam_x=float(p_cam[0]),
            cam_y=float(p_cam[1]),
            cam_z=float(p_cam[2]),
            cam_qx=float(q_map[0]),
            cam_qy=float(q_map[1]),
            cam_qz=float(q_map[2]),
            cam_qw=float(q_map[3]),
            width=int(obs.intrinsics.width),
            height=int(obs.intrinsics.height),
            fx=float(obs.intrinsics.fx),
            fy=float(obs.intrinsics.fy),
            cx=float(obs.intrinsics.cx),
            cy=float(obs.intrinsics.cy),
            hfov_deg=float(obs.intrinsics.hfov_deg),
            sensor_height=sh,
        )
        kept, inserted = self.store.insert_if_absent(record)
        if not inserted:
            return False
        self.index.upsert(kept)
        if self._vlm_worker is not None and kept.id is not None:
            self._vlm_worker.enqueue(int(kept.id))
        return True
