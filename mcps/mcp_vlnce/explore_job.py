"""Background autonomous exploration job (agent starts + polls; does not micro-step)."""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from mcp_vlnce.client import VlnceClient, decode_rgb_jpeg
from tools.map.explore_mapper import ExploreMapper
from tools.map.frontier import select_frontier
from tools.map.types import Frontier, PoseXZYaw
from tools.path_follow import PathFollowConfig, PathFollower

logger = logging.getLogger(__name__)


@dataclass
class ExploreJobState:
    job_id: str
    scene_id: str
    status: str = "queued"  # queued|running|done|failed|cancelled
    phase: str = "init"
    message: str = ""
    started_at: float = 0.0
    updated_at: float = 0.0
    finished_at: float | None = None
    legs: int = 0
    actions: int = 0
    map_updates: int = 0
    frontiers: int = 0
    keyframe_count: int = 0
    vlm_done_count: int = 0
    vlm_pending_count: int = 0
    vlm_fifo: dict[str, Any] | None = None
    vlm_complete: bool | None = None
    stop_reason: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": True,
            "job_id": self.job_id,
            "scene_id": self.scene_id,
            "status": self.status,
            "phase": self.phase,
            "message": self.message,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
            "legs": self.legs,
            "actions": self.actions,
            "map_updates": self.map_updates,
            "frontiers": self.frontiers,
            "keyframe_count": self.keyframe_count,
            "vlm_done_count": self.vlm_done_count,
            "vlm_pending_count": self.vlm_pending_count,
            "vlm_fifo": self.vlm_fifo,
            "vlm_complete": self.vlm_complete,
            "stop_reason": self.stop_reason,
            "error": self.error,
            "running": self.status in {"queued", "running"},
            "result": self.result,
            "history_tail": self.history[-8:],
        }


class ExploreJobRunner:
    """Runs spin → frontier → plan → follow → save in a daemon thread."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self.state: ExploreJobState | None = None

    @property
    def busy(self) -> bool:
        """True while the worker thread is alive (incl. post-done VLM drain)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            return self.state is not None and self.state.status in {"queued", "running"}

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self.state is None:
                return {
                    "success": True,
                    "status": "idle",
                    "running": False,
                    "message": "no autonomous mapping job",
                }
            out = self.state.as_dict()
            # Agent-facing running follows status. Worker may still be draining VLM.
            out["worker_alive"] = bool(
                self._thread is not None and self._thread.is_alive()
            )
            out["geometry_complete"] = bool(
                (out.get("result") or {}).get("geometry_complete")
                or out.get("stop_reason")
            )
            return out

    def request_cancel(self) -> dict[str, Any]:
        self._cancel.set()
        with self._lock:
            if self.state is not None and self.state.status in {"queued", "running"}:
                self.state.message = "cancel requested"
                self.state.updated_at = time.time()
        return self.status()

    def start(
        self,
        *,
        client: VlnceClient,
        scene_id: str,
        bootstrap: Callable[[], dict[str, Any]],
        get_mapper: Callable[[], ExploreMapper | None],
        publish_debug: Callable[..., None],
        finish_save: Callable[[], dict[str, Any]],
        finish_close: Callable[[], dict[str, Any]] | None = None,
        max_actions: int = 4000,
        max_legs: int = 200,
        spin_turns: int = 24,
        enable_vlm_memory: bool | None = True,
        vlm_drain_timeout_s: float = 1800.0,
    ) -> dict[str, Any]:
        with self._lock:
            if self.busy:
                return {
                    "success": False,
                    "error": "autonomous mapping already running",
                    **self.status(),
                }
            self._cancel.clear()
            job_id = uuid.uuid4().hex[:12]
            self.state = ExploreJobState(
                job_id=job_id,
                scene_id=scene_id,
                status="queued",
                phase="bootstrap",
                message="starting",
                started_at=time.time(),
                updated_at=time.time(),
            )
            thread = threading.Thread(
                target=self._run,
                kwargs={
                    "client": client,
                    "bootstrap": bootstrap,
                    "get_mapper": get_mapper,
                    "publish_debug": publish_debug,
                    "finish_save": finish_save,
                    "finish_close": finish_close,
                    "max_actions": int(max_actions),
                    "max_legs": int(max_legs),
                    "spin_turns": int(spin_turns),
                    "vlm_drain_timeout_s": float(vlm_drain_timeout_s),
                },
                name=f"explore-job-{job_id}",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            return self.state.as_dict()

    def _set(self, **kwargs: Any) -> None:
        with self._lock:
            assert self.state is not None
            for k, v in kwargs.items():
                setattr(self.state, k, v)
            self.state.updated_at = time.time()

    def _set_memory(self, mapper: ExploreMapper) -> dict[str, Any]:
        prog = mapper.memory_progress()
        self._set(
            keyframe_count=int(prog["keyframe_count"]),
            vlm_done_count=int(prog["vlm_done_count"]),
            vlm_pending_count=int(prog["vlm_pending_count"]),
            vlm_fifo=prog.get("vlm_fifo"),
            vlm_complete=bool(prog["vlm_complete"]),
        )
        return prog

    def _append_hist(self, item: dict[str, Any]) -> None:
        with self._lock:
            assert self.state is not None
            self.state.history.append(item)
            if len(self.state.history) > 80:
                self.state.history = self.state.history[-80:]

    def _run(
        self,
        *,
        client: VlnceClient,
        bootstrap: Callable[[], dict[str, Any]],
        get_mapper: Callable[[], ExploreMapper | None],
        publish_debug: Callable[..., None],
        finish_save: Callable[[], dict[str, Any]],
        finish_close: Callable[[], dict[str, Any]] | None,
        max_actions: int,
        max_legs: int,
        spin_turns: int,
        vlm_drain_timeout_s: float,
    ) -> None:
        try:
            self._set(status="running", phase="bootstrap", message="start_mapping")
            boot = bootstrap()
            if not boot.get("success", True) and boot.get("error"):
                raise RuntimeError(boot.get("error") or "bootstrap failed")
            mapper = get_mapper()
            if mapper is None:
                raise RuntimeError("mapper missing after bootstrap")
            self._set_memory(mapper)

            follower = PathFollower(client=client, config=PathFollowConfig.for_gvd())
            actions = 0
            map_updates = 0
            excluded: set[tuple[int, int]] = set()
            # Persistently drop GVD-unreachable frontiers. ``excluded`` is only
            # for this visit cycle and gets cleared on reacquire.
            dropped: set[tuple[int, int]] = set()
            dropped_xy: list[tuple[float, float]] = []
            reacquire_streak = 0
            stop_reason = "running"

            def _is_dropped(fr: Frontier) -> bool:
                if (int(fr.gx), int(fr.gz)) in dropped:
                    return True
                return any(
                    math.hypot(float(fr.x) - x, float(fr.z) - z) <= 0.75
                    for x, z in dropped_xy
                )

            def _drop_frontier(fr: Frontier) -> None:
                dropped.add((int(fr.gx), int(fr.gz)))
                dropped_xy.append((float(fr.x), float(fr.z)))

            def _gvd_unreachable(cands: list[Frontier], pose_now: PoseXZYaw) -> list[Frontier]:
                if mapper.occ is None or not cands:
                    return []
                from tools.map.gvd_graph import gvd_travel_costs_m

                graph, travel = gvd_travel_costs_m(
                    mapper.occ,
                    pose_now,
                    gvd_mask=mapper._gvd_mask,  # noqa: SLF001
                    inflate_m=mapper.config.gvd_inflate_m,
                )
                if not travel:
                    return []
                bad: list[Frontier] = []
                for fr in cands:
                    snap = graph.nearest_node(int(fr.gz), int(fr.gx))
                    if snap is None or snap not in travel:
                        bad.append(fr)
                return bad

            def hit_budget() -> bool:
                return actions >= max_actions or self._cancel.is_set()

            def step_action(action: str, *, note: str) -> dict[str, Any]:
                nonlocal actions, map_updates
                payload = client.step(actions=[action])
                actions += 1
                mapper.sync_pose_from_step(payload)
                mapper.update_from_observation(
                    integrate=True,
                    refresh_topology=False,
                    note=note,
                    update_control_pose=True,
                )
                map_updates += 1
                try:
                    rgb = decode_rgb_jpeg(payload)
                except Exception:  # noqa: BLE001
                    rgb = None
                publish_debug(rgb_jpeg=rgb, title=f"explore {note} a={actions}")
                mem = self._set_memory(mapper)
                self._set(
                    actions=actions,
                    map_updates=map_updates,
                    frontiers=len(mapper.get_frontiers()),
                    phase=note,
                    message=(
                        f"{note} actions={actions} "
                        f"vlm={mem['vlm_done_count']}/{mem['keyframe_count']}"
                    ),
                )
                return payload

            # Initial spin for coverage.
            self._set(phase="initial_spin", message=f"spin {spin_turns} turns")
            spun = 0
            for _ in range(max(0, spin_turns)):
                if hit_budget():
                    stop_reason = "cancelled" if self._cancel.is_set() else "max_actions"
                    break
                payload = step_action("TURN_LEFT", note="initial_spin")
                spun += 1
                if payload.get("done"):
                    stop_reason = "episode_done"
                    break
            mapper.refresh_topology()
            self._append_hist({"mode": "initial_spin", "num_actions": spun})
            self._set(frontiers=len(mapper.get_frontiers()))

            leg = 0
            while stop_reason == "running" and not hit_budget() and leg < max_legs:
                pose = mapper._last_pose  # noqa: SLF001
                frontiers = mapper.get_frontiers()
                self._set(
                    phase="select_frontier",
                    legs=leg,
                    frontiers=len(frontiers),
                    message=f"leg={leg} frontiers={len(frontiers)}",
                )
                target: Frontier | None = None
                if pose is not None and frontiers:
                    cfg = mapper.config
                    target = select_frontier(
                        frontiers,
                        pose,
                        exclude=excluded,
                        min_dist_m=0.45,
                        dist_power=cfg.frontier_dist_power,
                        heading_weight=cfg.frontier_heading_weight,
                        occ=mapper.occ,
                        gvd_mask=mapper._gvd_mask,  # noqa: SLF001
                        inflate_m=cfg.gvd_inflate_m,
                    )
                    if target is None:
                        target = select_frontier(
                            frontiers,
                            pose,
                            exclude=excluded,
                            min_dist_m=0.0,
                            dist_power=cfg.frontier_dist_power,
                            heading_weight=cfg.frontier_heading_weight,
                            occ=mapper.occ,
                            gvd_mask=mapper._gvd_mask,  # noqa: SLF001
                            inflate_m=cfg.gvd_inflate_m,
                        )

                if target is None or pose is None:
                    if not frontiers:
                        stop_reason = "no_frontier"
                        break
                    # Frontiers remain but none are selectable (typically
                    # unreachable on the GVD). Spinning in place cannot create
                    # a path, so only reacquire once, then stop instead of
                    # looping TURN_LEFT forever.
                    reacquire_streak += 1
                    if reacquire_streak >= 2:
                        stop_reason = "unreachable_frontiers"
                        break
                    excluded.clear()
                    for _ in range(4):
                        if hit_budget():
                            break
                        payload = step_action("TURN_LEFT", note="reacquire")
                        if payload.get("done"):
                            stop_reason = "episode_done"
                            break
                    mapper.refresh_topology()
                    leg += 1
                    continue
                reacquire_streak = 0

                path = mapper.plan_to_frontier(target)
                if not path:
                    excluded.add((target.gx, target.gz))
                    leg += 1
                    continue

                dist0 = math.hypot(target.x - pose.x, target.z - pose.z)
                self._set(
                    phase="follow_path",
                    message=(
                        f"leg={leg} follow frontier=({target.x:.2f},{target.z:.2f}) "
                        f"dist={dist0:.2f}m wp={len(path)}"
                    ),
                )
                publish_debug(
                    pose=pose,
                    goal=(float(target.x), float(target.z)),
                    path=list(path),
                    title=f"explore plan leg={leg} wp={len(path)}",
                )

                def on_step(evt: dict[str, Any]) -> None:
                    nonlocal actions, map_updates
                    payload = evt.get("payload") or {}
                    mapper.sync_pose_from_step(payload)
                    mapper.update_from_observation(
                        integrate=True,
                        refresh_topology=False,
                        update_control_pose=True,
                    )
                    actions += 1
                    map_updates += 1
                    try:
                        rgb = decode_rgb_jpeg(payload)
                    except Exception:  # noqa: BLE001
                        rgb = None
                    rem = []
                    st = evt.get("state")
                    if st is not None and hasattr(st, "remaining"):
                        rem = list(st.remaining())
                    publish_debug(
                        rgb_jpeg=rgb,
                        pose=mapper._last_pose,  # noqa: SLF001
                        goal=(float(target.x), float(target.z)),
                        path=rem if rem else list(path),
                        title=f"explore follow leg={leg} a={actions}",
                    )
                    self._set(
                        actions=actions,
                        map_updates=map_updates,
                        frontiers=len(mapper.get_frontiers()),
                        phase="follow_path",
                        message=f"leg={leg} following actions={actions}",
                    )
                    if hit_budget():
                        follower.clear()

                actions_before = actions
                follow_result = follower.follow(
                    get_pose=lambda: mapper._last_pose or pose,  # noqa: SLF001
                    waypoints=path,
                    goal_yaw_deg=float(target.yaw_deg),
                    on_step=on_step,
                    stop_on_block=True,
                    max_actions=max(1, max_actions - actions),
                )
                n_act = int(follow_result.get("num_actions") or 0)
                # follow() increments via on_step; keep counters consistent if callback skipped.
                if actions < actions_before + n_act:
                    actions = actions_before + n_act
                reason = str(follow_result.get("stopped_reason") or "")
                self._append_hist(
                    {
                        "leg": leg,
                        "frontier": target.as_dict(),
                        "path_waypoints": len(path),
                        "dist_start_m": dist0,
                        "num_actions": n_act,
                        "stopped_reason": reason,
                        "dist_to_goal_m": follow_result.get("dist_to_goal_m"),
                    }
                )
                if (
                    reason
                    in {
                        "reached",
                        "reached_oriented",
                        "forward_blocked",
                        "turn_stuck",
                        "no_progress",
                    }
                    or n_act == 0
                ):
                    excluded.add((target.gx, target.gz))
                if reason == "episode_done":
                    stop_reason = "episode_done"
                    break
                if self._cancel.is_set():
                    stop_reason = "cancelled"
                    break
                if actions >= max_actions:
                    stop_reason = "max_actions"
                    break

                topo = mapper.refresh_topology()
                self._set(
                    phase="refresh_topology",
                    frontiers=int(topo.get("frontiers") or 0),
                    message=f"leg={leg} topology frontiers={topo.get('frontiers')}",
                )
                leg += 1
                self._set(legs=leg)

            if stop_reason == "running":
                if self._cancel.is_set():
                    stop_reason = "cancelled"
                elif actions >= max_actions:
                    stop_reason = "max_actions"
                elif leg >= max_legs:
                    stop_reason = "max_legs"
                else:
                    stop_reason = "completed"

            remaining_frontiers = len(mapper.get_frontiers())
            budget_note = ""
            if (
                stop_reason in {"max_actions", "max_legs", "unreachable_frontiers"}
                and remaining_frontiers > 0
            ):
                budget_note = (
                    f" (budget stop with {remaining_frontiers} frontiers left; "
                    "map is partial, not fully explored)"
                )
            self._set(
                phase="save_map",
                message=f"saving map{budget_note}",
                stop_reason=stop_reason,
                frontiers=remaining_frontiers,
            )
            try:
                mapper.update_from_observation(
                    note="final",
                    update_control_pose=True,
                    refresh_topology=True,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("final map update failed: %s", exc)
            self._set_memory(mapper)
            save_info = finish_save()
            publish_debug(title=f"explore saved reason={stop_reason}")

            # Geometry is done here. Mark the job done *before* optional VLM drain
            # so the agent can exit instead of polling vlm_drain forever.
            mem0 = self._set_memory(mapper)
            result = {
                "stop_reason": stop_reason,
                "budget_exhausted": stop_reason in {"max_actions", "max_legs"},
                "fully_explored": stop_reason == "no_frontier",
                "unreachable_frontiers": stop_reason == "unreachable_frontiers",
                "geometry_complete": True,
                "actions": actions,
                "legs": leg,
                "map_updates": map_updates,
                "frontiers_remaining": remaining_frontiers,
                "save": save_info,
                "vlm": None,
                "keyframe_count": int(mem0.get("keyframe_count", 0)),
                "vlm_done_count": int(mem0.get("vlm_done_count", 0)),
                "vlm_pending_count": int(mem0.get("vlm_pending_count", 0)),
                "vlm_complete": bool(mem0.get("vlm_complete", True)),
            }
            final_status = "cancelled" if stop_reason == "cancelled" else "done"
            self._set(
                status=final_status,
                phase="done",
                message=(
                    f"finished reason={stop_reason}{budget_note}; "
                    f"geometry saved; vlm="
                    f"{result['vlm_done_count']}/{result['keyframe_count']} "
                    f"pending={result['vlm_pending_count']}"
                ),
                stop_reason=stop_reason,
                actions=actions,
                legs=leg,
                map_updates=map_updates,
                frontiers=remaining_frontiers,
                keyframe_count=result["keyframe_count"],
                vlm_done_count=result["vlm_done_count"],
                vlm_pending_count=result["vlm_pending_count"],
                vlm_complete=result["vlm_complete"],
                finished_at=time.time(),
                result=result,
            )

            # Best-effort VLM catch-up after the agent-visible job is already done.
            vlm_info: dict[str, Any] | None = None
            if mapper.vlm_memory_enabled and final_status == "done":
                self._set(
                    phase="vlm_drain",
                    message="geometry done; draining VLM FIFO in background",
                )

                def _on_vlm_progress(prog: dict[str, Any]) -> None:
                    self._set(
                        # Keep status=done so running=false for the agent.
                        status="done",
                        phase="vlm_drain",
                        keyframe_count=int(prog["keyframe_count"]),
                        vlm_done_count=int(prog["vlm_done_count"]),
                        vlm_pending_count=int(prog["vlm_pending_count"]),
                        vlm_fifo=prog.get("vlm_fifo"),
                        vlm_complete=bool(prog["vlm_complete"]),
                        message=(
                            "geometry done; vlm_drain "
                            f"{prog['vlm_done_count']}/{prog['keyframe_count']} "
                            f"pending={prog['vlm_pending_count']}"
                        ),
                    )

                vlm_info = mapper.drain_vlm_memory(
                    timeout_s=float(vlm_drain_timeout_s),
                    poll_s=2.0,
                    should_cancel=self._cancel.is_set,
                    on_progress=_on_vlm_progress,
                )
                result["vlm"] = vlm_info
                result["keyframe_count"] = int(
                    vlm_info.get("keyframe_count", result["keyframe_count"])
                )
                result["vlm_done_count"] = int(
                    vlm_info.get("vlm_done_count", result["vlm_done_count"])
                )
                result["vlm_pending_count"] = int(
                    vlm_info.get("vlm_pending_count", result["vlm_pending_count"])
                )
                result["vlm_complete"] = bool(
                    vlm_info.get("vlm_complete", result["vlm_complete"])
                )
                if vlm_info.get("stop_reason") == "cancelled":
                    final_status = "cancelled"
                self._set(
                    status=final_status,
                    phase="done",
                    message=(
                        f"finished reason={stop_reason}{budget_note}; "
                        f"vlm={result['vlm_done_count']}/{result['keyframe_count']}"
                    ),
                    keyframe_count=result["keyframe_count"],
                    vlm_done_count=result["vlm_done_count"],
                    vlm_pending_count=result["vlm_pending_count"],
                    vlm_complete=result["vlm_complete"],
                    result=result,
                )

            if finish_close is not None:
                try:
                    finish_close()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("finish_close failed: %s", exc)
        except Exception as exc:  # noqa: BLE001
            logger.exception("explore job failed")
            self._set(
                status="failed",
                phase="failed",
                message=str(exc),
                error=str(exc),
                finished_at=time.time(),
            )
