"""Load map_memory.db and run soft A* planning / keyframe queries."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from tools.map.geometry import point3d_from_kf
from tools.map.gvd import extract_gvd_key_nodes, extract_gvd_mask
from tools.map.astar import plan_astar_path_world
from tools.map.memory.store import KeyframeRecord, MapLayerRecord, MemoryStore
from tools.map.types import OccupancyGrid, PoseXZYaw
from tools.map.web_debug import MapDebugServer

_SCENE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def default_map_root() -> Path:
    return Path(os.environ.get("NAV_ROBOT_MAP_ROOT", "maps")).expanduser()


def sanitize_scene_id(scene_id: str) -> str:
    text = (scene_id or "").strip()
    if not _SCENE_ID_RE.match(text):
        raise ValueError(
            f"invalid scene_id {scene_id!r}; use letters/digits/._- (max 128)"
        )
    return text


@dataclass
class MapService:
    """Read-only map facade over a persisted ``map_memory.db``."""

    store: MemoryStore
    occ: OccupancyGrid
    gvd_mask: np.ndarray
    gvd_nodes: np.ndarray
    layer: MapLayerRecord
    inflate_m: float = 0.1
    robot_radius_m: float = 0.30
    free_cost: float = 1.0
    unknown_cost: float = 5.0
    occupied_cost: float = 20.0
    scene_id: str | None = None
    _debug: MapDebugServer | None = field(default=None, repr=False)

    @staticmethod
    def scene_dir(map_root: str | Path, scene_id: str) -> Path:
        root = Path(map_root).expanduser()
        return root / sanitize_scene_id(scene_id)

    @classmethod
    def scene_db_path(cls, map_root: str | Path, scene_id: str) -> Path:
        return cls.scene_dir(map_root, scene_id) / "map_memory.db"

    @classmethod
    def exists(cls, map_root: str | Path, scene_id: str) -> bool:
        db = cls.scene_db_path(map_root, scene_id)
        if not db.is_file():
            return False
        try:
            store = MemoryStore(db)
            layer = store.load_map_layer()
            return layer is not None
        except Exception:  # noqa: BLE001
            return False

    @classmethod
    def open_scene(
        cls,
        scene_id: str,
        *,
        map_root: str | Path | None = None,
        rebuild_gvd: bool = False,
    ) -> "MapService":
        root = default_map_root() if map_root is None else map_root
        svc = cls.open(cls.scene_db_path(root, scene_id), rebuild_gvd=rebuild_gvd)
        svc.scene_id = sanitize_scene_id(scene_id)
        return svc

    @classmethod
    def open(cls, db_path: str | Path, *, rebuild_gvd: bool = False) -> "MapService":
        store = MemoryStore(db_path)
        layer = store.load_map_layer()
        if layer is None:
            raise FileNotFoundError(f"no map_layer in {db_path}")
        occ = layer.to_occupancy()
        meta = layer.meta()
        params = meta.get("params") if isinstance(meta.get("params"), dict) else {}
        inflate_m = float(params.get("gvd_inflate_m", 0.1))
        spur = float(params.get("gvd_spur_prune_m", 0.4))
        robot_radius_m = float(params.get("robot_radius_m", 0.30))
        free_cost = float(params.get("astar_free_cost", 1.0))
        unknown_cost = float(params.get("astar_unknown_cost", 5.0))
        occupied_cost = float(params.get("astar_occupied_cost", 20.0))

        if rebuild_gvd or not layer.gvd_mask:
            gvd_mask = extract_gvd_mask(occ, inflate_m=inflate_m, spur_prune_m=spur)
            gvd_nodes = extract_gvd_key_nodes(gvd_mask)
        else:
            gvd_mask = layer.to_gvd_mask()
            gvd_nodes = layer.to_gvd_nodes()
            if not np.any(gvd_mask):
                gvd_mask = extract_gvd_mask(occ, inflate_m=inflate_m, spur_prune_m=spur)
                gvd_nodes = extract_gvd_key_nodes(gvd_mask)

        return cls(
            store=store,
            occ=occ,
            gvd_mask=gvd_mask,
            gvd_nodes=gvd_nodes,
            layer=layer,
            inflate_m=inflate_m,
            robot_radius_m=robot_radius_m,
            free_cost=free_cost,
            unknown_cost=unknown_cost,
            occupied_cost=occupied_cost,
        )

    @property
    def db_path(self) -> Path:
        return self.store.db_path

    @property
    def episode_id(self) -> Optional[str]:
        return self.layer.episode_id

    def meta(self) -> dict[str, Any]:
        return self.layer.meta()

    def plan(
        self,
        start: PoseXZYaw,
        goal_x: float,
        goal_z: float,
        *,
        simplify: bool = True,
    ) -> list[tuple[float, float]]:
        """Soft-cost A* path in start_baselink ``[(x, z), ...]``."""
        return plan_astar_path_world(
            self.occ,
            start,
            float(goal_x),
            float(goal_z),
            simplify=simplify,
            robot_radius_m=float(self.robot_radius_m),
            free_cost=float(self.free_cost),
            unknown_cost=float(self.unknown_cost),
            occupied_cost=float(self.occupied_cost),
        )

    def list_keyframes(self) -> list[KeyframeRecord]:
        return self.store.list_all()

    def list_poi_index(self) -> list[dict[str, Any]]:
        return self.store.list_poi_index()

    def get_contents(self, record_ids: Sequence[int]) -> list[dict[str, Any]]:
        return self.store.get_contents(record_ids)

    def get_keyframe(self, record_id: int) -> Optional[KeyframeRecord]:
        return self.store.get_by_id(int(record_id))

    def keyframe_depth(self, record_id: int) -> Optional[np.ndarray]:
        rec = self.get_keyframe(record_id)
        return None if rec is None else rec.depth_array()

    def keyframe_rgb(self, record_id: int) -> Optional[bytes]:
        rec = self.get_keyframe(record_id)
        return None if rec is None else bytes(rec.image or b"")

    def point3d_from_kf(self, record_id: int, u: float, v: float) -> dict[str, Any]:
        rec = self.get_keyframe(record_id)
        if rec is None:
            return {
                "success": False,
                "error": f"keyframe {record_id} not found",
                "kf_id": int(record_id),
                "u": float(u),
                "v": float(v),
            }
        return point3d_from_kf(rec, float(u), float(v))

    def summary(self) -> dict[str, Any]:
        meta = self.meta()
        return {
            "success": True,
            "scene_id": self.scene_id,
            "episode_id": self.episode_id,
            "db_path": str(self.db_path),
            "frame": self.layer.frame,
            "resolution": float(self.occ.resolution),
            "height": int(self.occ.height),
            "width": int(self.occ.width),
            "origin_x": float(self.occ.origin_x),
            "origin_z": float(self.occ.origin_z),
            "keyframe_count": self.store.count(),
            "vlm_done_count": self.store.count_vlm_done(),
            "gvd_node_count": int(np.count_nonzero(self.gvd_nodes)),
            "frontier_count": len(meta.get("frontiers") or []),
            "map_to_grid": self.map_to_grid(),
        }

    def map_to_grid(self) -> dict[str, Any]:
        """Explicit map frame ↔ grid transform used by this layer."""
        return self.layer.map_to_grid()

    def gvd_node_waypoints(self) -> list[dict[str, Any]]:
        """GVD nodes as map-frame ``{x,z,gx,gz}`` for navigation."""
        return self.layer.gvd_node_waypoints()

    def world_to_grid(self, x: float, z: float) -> tuple[int, int]:
        return self.occ.world_to_grid(float(x), float(z))

    def grid_to_world(self, gx: int, gz: int) -> tuple[float, float]:
        return self.occ.grid_to_world(int(gx), int(gz))

    def serve_debug(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8768,
        viz_scale: int = 2,
        title: str | None = None,
    ) -> MapDebugServer:
        """Start (or reuse) a local webpage showing the loaded map layer."""
        if self._debug is None:
            self._debug = MapDebugServer(host=host, port=port, viz_scale=viz_scale)
            self._debug.start()
        rgb = None
        kfs = self.list_keyframes()
        if kfs:
            rgb = bytes(kfs[-1].image or b"")
        self._debug.publish(
            rgb_jpeg=rgb or None,
            occ=self.occ,
            gvd_mask=self.gvd_mask,
            gvd_nodes=self.gvd_nodes,
            title=title or f"map_layer ep={self.episode_id}",
        )
        return self._debug

    def close_debug(self) -> None:
        if self._debug is not None:
            self._debug.close()
            self._debug = None
