"""SQLite persistence: keyframes (RGB+depth+VLM) and occupancy/GVD map layer."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

from tools.map.memory.hash import SpatialHasher
from tools.map.types import OccupancyGrid


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def encode_depth(depth: np.ndarray) -> tuple[bytes, int, int]:
    """Pack HxW float32 depth (little-endian C-order)."""
    arr = np.asarray(depth, dtype="<f4")
    if arr.ndim != 2:
        raise ValueError(f"depth must be HxW, got shape={arr.shape}")
    return arr.tobytes(order="C"), int(arr.shape[0]), int(arr.shape[1])


def decode_depth(blob: bytes, height: int, width: int) -> np.ndarray:
    h, w = int(height), int(width)
    expected = h * w * 4
    raw = bytes(blob or b"")
    if len(raw) != expected:
        raise ValueError(f"depth blob size {len(raw)} != {expected} ({h}x{w})")
    return np.frombuffer(raw, dtype="<f4").reshape(h, w).copy()


def encode_array(arr: np.ndarray, dtype: np.dtype | str) -> bytes:
    return np.asarray(arr, dtype=dtype).tobytes(order="C")


def decode_array(blob: bytes, shape: tuple[int, ...], dtype: np.dtype | str) -> np.ndarray:
    dt = np.dtype(dtype)
    expected = int(np.prod(shape)) * dt.itemsize
    raw = bytes(blob or b"")
    if len(raw) != expected:
        raise ValueError(f"array blob size {len(raw)} != {expected} shape={shape} dtype={dt}")
    return np.frombuffer(raw, dtype=dt).reshape(shape).copy()


MAP_FRAME = "start_baselink"


def map_grid_transform_dict(
    *,
    origin_x: float,
    origin_z: float,
    resolution: float,
    height: int,
    width: int,
    frame: str = MAP_FRAME,
) -> dict[str, Any]:
    """Explicit map(frame) ↔ occupancy grid transform (for nav / grounding)."""
    return {
        "frame": frame,
        "origin_x": float(origin_x),
        "origin_z": float(origin_z),
        "resolution": float(resolution),
        "height": int(height),
        "width": int(width),
        "convention": {
            "gx": "floor((x - origin_x) / resolution)",
            "gz": "floor((z - origin_z) / resolution)",
            "x": "origin_x + (gx + 0.5) * resolution",
            "z": "origin_z + (gz + 0.5) * resolution",
            "indexing": "grid[row=gz, col=gx]",
            "axes": "Habitat Y-up; map x right, z along start forward/-Z agent",
        },
    }


def gvd_nodes_map_list(occ: OccupancyGrid, gvd_nodes: np.ndarray) -> list[dict[str, float | int]]:
    """GVD topological nodes as map-frame waypoints (plus grid indices)."""
    mask = np.asarray(gvd_nodes, dtype=bool)
    if mask.shape != occ.grid.shape:
        raise ValueError(f"gvd_nodes shape {mask.shape} != grid {occ.grid.shape}")
    gz_list, gx_list = np.where(mask)
    out: list[dict[str, float | int]] = []
    for gz, gx in zip(gz_list.tolist(), gx_list.tolist()):
        x, z = occ.grid_to_world(int(gx), int(gz))
        out.append({"x": float(x), "z": float(z), "gx": int(gx), "gz": int(gz)})
    return out


@dataclass
class KeyframeRecord:
    """Keyframe with RGB/depth and full camera pose in the map frame."""

    id: Optional[int]
    spatial_key: str
    x: float
    y: float
    z: float
    yaw_deg: float
    step: int
    note: str
    image: bytes
    stamp: str
    updated_at: str
    room: str = "未知"
    key_pois: tuple[str, ...] = ()
    content: str = ""
    abstract: str = ""
    vlm_done: bool = False
    depth: bytes = b""
    depth_h: int = 0
    depth_w: int = 0
    # Agent base pose in map frame (start_baselink), quat xyzw.
    frame: str = MAP_FRAME
    qx: float = 0.0
    qy: float = 0.0
    qz: float = 0.0
    qw: float = 1.0
    # Camera optical / sensor pose in the same map frame.
    cam_x: float = 0.0
    cam_y: float = 0.0
    cam_z: float = 0.0
    cam_qx: float = 0.0
    cam_qy: float = 0.0
    cam_qz: float = 0.0
    cam_qw: float = 1.0
    # Intrinsics used for grounding.
    width: int = 0
    height: int = 0
    fx: float = 0.0
    fy: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    hfov_deg: float = 90.0
    sensor_height: float = 1.25

    def depth_array(self) -> Optional[np.ndarray]:
        if not self.depth or self.depth_h <= 0 or self.depth_w <= 0:
            return None
        return decode_depth(self.depth, self.depth_h, self.depth_w)

    def agent_pose_map(self) -> dict[str, float | str]:
        return {
            "frame": self.frame,
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "qx": self.qx,
            "qy": self.qy,
            "qz": self.qz,
            "qw": self.qw,
            "yaw_deg": self.yaw_deg,
        }

    def camera_pose_map(self) -> dict[str, float | str]:
        return {
            "frame": self.frame,
            "x": self.cam_x,
            "y": self.cam_y,
            "z": self.cam_z,
            "qx": self.cam_qx,
            "qy": self.cam_qy,
            "qz": self.cam_qz,
            "qw": self.cam_qw,
        }

    def intrinsics_dict(self) -> dict[str, float | int]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "hfov_deg": float(self.hfov_deg),
            "sensor_height": float(self.sensor_height),
        }


@dataclass
class MapLayerRecord:
    """Latest occupancy + GVD snapshot stored in the same DB as keyframes."""

    episode_id: Optional[str]
    resolution: float
    origin_x: float
    origin_z: float
    height: int
    width: int
    grid: bytes
    log_odds: bytes
    gvd_mask: bytes
    gvd_nodes: bytes
    meta_json: str
    updated_at: str
    id: int = 1
    frame: str = MAP_FRAME
    gvd_nodes_json: str = "[]"

    def to_occupancy(self) -> OccupancyGrid:
        shape = (int(self.height), int(self.width))
        return OccupancyGrid(
            grid=decode_array(self.grid, shape, np.int8),
            log_odds=decode_array(self.log_odds, shape, np.float32),
            origin_x=float(self.origin_x),
            origin_z=float(self.origin_z),
            resolution=float(self.resolution),
        )

    def to_gvd_mask(self) -> np.ndarray:
        shape = (int(self.height), int(self.width))
        return decode_array(self.gvd_mask, shape, np.uint8).astype(bool)

    def to_gvd_nodes(self) -> np.ndarray:
        shape = (int(self.height), int(self.width))
        return decode_array(self.gvd_nodes, shape, np.uint8).astype(bool)

    def map_to_grid(self) -> dict[str, Any]:
        meta = self.meta()
        raw = meta.get("map_to_grid")
        if isinstance(raw, dict) and raw:
            return raw
        return map_grid_transform_dict(
            origin_x=self.origin_x,
            origin_z=self.origin_z,
            resolution=self.resolution,
            height=self.height,
            width=self.width,
            frame=self.frame,
        )

    def gvd_node_waypoints(self) -> list[dict[str, float | int]]:
        """Map-frame GVD nodes for navigation (from JSON, else from mask)."""
        try:
            raw = json.loads(self.gvd_nodes_json or "[]")
            if isinstance(raw, list) and raw:
                return raw
        except Exception:  # noqa: BLE001
            pass
        return gvd_nodes_map_list(self.to_occupancy(), self.to_gvd_nodes())

    def meta(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.meta_json or "{}")
            return raw if isinstance(raw, dict) else {}
        except Exception:  # noqa: BLE001
            return {}


class MemoryStore:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._lock = threading.RLock()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS map_keyframe (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    spatial_key TEXT NOT NULL,
                    x REAL NOT NULL,
                    y REAL NOT NULL,
                    z REAL NOT NULL,
                    yaw_deg REAL NOT NULL,
                    step INTEGER NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    image BLOB NOT NULL,
                    stamp TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    room TEXT NOT NULL DEFAULT '未知',
                    key_pois TEXT NOT NULL DEFAULT '[]',
                    content TEXT NOT NULL DEFAULT '',
                    abstract TEXT NOT NULL DEFAULT '',
                    vlm_done INTEGER NOT NULL DEFAULT 0,
                    depth BLOB NOT NULL DEFAULT X'',
                    depth_h INTEGER NOT NULL DEFAULT 0,
                    depth_w INTEGER NOT NULL DEFAULT 0,
                    frame TEXT NOT NULL DEFAULT 'start_baselink',
                    qx REAL NOT NULL DEFAULT 0,
                    qy REAL NOT NULL DEFAULT 0,
                    qz REAL NOT NULL DEFAULT 0,
                    qw REAL NOT NULL DEFAULT 1,
                    cam_x REAL NOT NULL DEFAULT 0,
                    cam_y REAL NOT NULL DEFAULT 0,
                    cam_z REAL NOT NULL DEFAULT 0,
                    cam_qx REAL NOT NULL DEFAULT 0,
                    cam_qy REAL NOT NULL DEFAULT 0,
                    cam_qz REAL NOT NULL DEFAULT 0,
                    cam_qw REAL NOT NULL DEFAULT 1,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    fx REAL NOT NULL DEFAULT 0,
                    fy REAL NOT NULL DEFAULT 0,
                    cx REAL NOT NULL DEFAULT 0,
                    cy REAL NOT NULL DEFAULT 0,
                    hfov_deg REAL NOT NULL DEFAULT 90,
                    sensor_height REAL NOT NULL DEFAULT 1.25
                );
                CREATE INDEX IF NOT EXISTS idx_map_kf_spatial
                    ON map_keyframe(spatial_key);
                CREATE INDEX IF NOT EXISTS idx_map_kf_updated
                    ON map_keyframe(updated_at);

                CREATE TABLE IF NOT EXISTS map_layer (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    episode_id TEXT,
                    frame TEXT NOT NULL DEFAULT 'start_baselink',
                    resolution REAL NOT NULL,
                    origin_x REAL NOT NULL,
                    origin_z REAL NOT NULL,
                    height INTEGER NOT NULL,
                    width INTEGER NOT NULL,
                    grid BLOB NOT NULL,
                    log_odds BLOB NOT NULL,
                    gvd_mask BLOB NOT NULL,
                    gvd_nodes BLOB NOT NULL,
                    gvd_nodes_json TEXT NOT NULL DEFAULT '[]',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._migrate_schema(conn)
            conn.commit()

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(map_keyframe)")}
        alters = [
            ("room", "ALTER TABLE map_keyframe ADD COLUMN room TEXT NOT NULL DEFAULT '未知'"),
            ("key_pois", "ALTER TABLE map_keyframe ADD COLUMN key_pois TEXT NOT NULL DEFAULT '[]'"),
            ("content", "ALTER TABLE map_keyframe ADD COLUMN content TEXT NOT NULL DEFAULT ''"),
            ("abstract", "ALTER TABLE map_keyframe ADD COLUMN abstract TEXT NOT NULL DEFAULT ''"),
            ("vlm_done", "ALTER TABLE map_keyframe ADD COLUMN vlm_done INTEGER NOT NULL DEFAULT 0"),
            ("depth", "ALTER TABLE map_keyframe ADD COLUMN depth BLOB NOT NULL DEFAULT X''"),
            ("depth_h", "ALTER TABLE map_keyframe ADD COLUMN depth_h INTEGER NOT NULL DEFAULT 0"),
            ("depth_w", "ALTER TABLE map_keyframe ADD COLUMN depth_w INTEGER NOT NULL DEFAULT 0"),
            ("frame", "ALTER TABLE map_keyframe ADD COLUMN frame TEXT NOT NULL DEFAULT 'start_baselink'"),
            ("qx", "ALTER TABLE map_keyframe ADD COLUMN qx REAL NOT NULL DEFAULT 0"),
            ("qy", "ALTER TABLE map_keyframe ADD COLUMN qy REAL NOT NULL DEFAULT 0"),
            ("qz", "ALTER TABLE map_keyframe ADD COLUMN qz REAL NOT NULL DEFAULT 0"),
            ("qw", "ALTER TABLE map_keyframe ADD COLUMN qw REAL NOT NULL DEFAULT 1"),
            ("cam_x", "ALTER TABLE map_keyframe ADD COLUMN cam_x REAL NOT NULL DEFAULT 0"),
            ("cam_y", "ALTER TABLE map_keyframe ADD COLUMN cam_y REAL NOT NULL DEFAULT 0"),
            ("cam_z", "ALTER TABLE map_keyframe ADD COLUMN cam_z REAL NOT NULL DEFAULT 0"),
            ("cam_qx", "ALTER TABLE map_keyframe ADD COLUMN cam_qx REAL NOT NULL DEFAULT 0"),
            ("cam_qy", "ALTER TABLE map_keyframe ADD COLUMN cam_qy REAL NOT NULL DEFAULT 0"),
            ("cam_qz", "ALTER TABLE map_keyframe ADD COLUMN cam_qz REAL NOT NULL DEFAULT 0"),
            ("cam_qw", "ALTER TABLE map_keyframe ADD COLUMN cam_qw REAL NOT NULL DEFAULT 1"),
            ("width", "ALTER TABLE map_keyframe ADD COLUMN width INTEGER NOT NULL DEFAULT 0"),
            ("height", "ALTER TABLE map_keyframe ADD COLUMN height INTEGER NOT NULL DEFAULT 0"),
            ("fx", "ALTER TABLE map_keyframe ADD COLUMN fx REAL NOT NULL DEFAULT 0"),
            ("fy", "ALTER TABLE map_keyframe ADD COLUMN fy REAL NOT NULL DEFAULT 0"),
            ("cx", "ALTER TABLE map_keyframe ADD COLUMN cx REAL NOT NULL DEFAULT 0"),
            ("cy", "ALTER TABLE map_keyframe ADD COLUMN cy REAL NOT NULL DEFAULT 0"),
            ("hfov_deg", "ALTER TABLE map_keyframe ADD COLUMN hfov_deg REAL NOT NULL DEFAULT 90"),
            ("sensor_height", "ALTER TABLE map_keyframe ADD COLUMN sensor_height REAL NOT NULL DEFAULT 1.25"),
        ]
        for name, sql in alters:
            if name not in cols:
                conn.execute(sql)

        layer_cols = {row[1] for row in conn.execute("PRAGMA table_info(map_layer)")}
        layer_alters = [
            ("frame", "ALTER TABLE map_layer ADD COLUMN frame TEXT NOT NULL DEFAULT 'start_baselink'"),
            (
                "gvd_nodes_json",
                "ALTER TABLE map_layer ADD COLUMN gvd_nodes_json TEXT NOT NULL DEFAULT '[]'",
            ),
        ]
        for name, sql in layer_alters:
            if name not in layer_cols:
                conn.execute(sql)

    def clear(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM map_keyframe")
            conn.execute("DELETE FROM map_layer")
            conn.commit()

    def insert_if_absent(self, record: KeyframeRecord) -> tuple[KeyframeRecord, bool]:
        """Insert only when spatial_key is new. Never overwrite an existing cell."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM map_keyframe
                WHERE spatial_key = ?
                ORDER BY updated_at DESC LIMIT 1
                """,
                (record.spatial_key,),
            ).fetchone()
            if row:
                return self._row_to_record(row), False

            stamp = record.stamp or _utc_now_iso()
            updated = _utc_now_iso()
            record.stamp = stamp
            record.updated_at = updated
            cur = conn.execute(
                """
                INSERT INTO map_keyframe (
                    spatial_key, x, y, z, yaw_deg, step, note,
                    image, stamp, updated_at,
                    room, key_pois, content, abstract, vlm_done,
                    depth, depth_h, depth_w,
                    frame, qx, qy, qz, qw,
                    cam_x, cam_y, cam_z, cam_qx, cam_qy, cam_qz, cam_qw,
                    width, height, fx, fy, cx, cy, hfov_deg, sensor_height
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    record.spatial_key,
                    record.x,
                    record.y,
                    record.z,
                    record.yaw_deg,
                    record.step,
                    record.note,
                    record.image,
                    stamp,
                    updated,
                    record.room or "未知",
                    json.dumps(list(record.key_pois), ensure_ascii=False),
                    record.content or "",
                    record.abstract or "",
                    1 if record.vlm_done else 0,
                    bytes(record.depth or b""),
                    int(record.depth_h or 0),
                    int(record.depth_w or 0),
                    record.frame or MAP_FRAME,
                    float(record.qx),
                    float(record.qy),
                    float(record.qz),
                    float(record.qw),
                    float(record.cam_x),
                    float(record.cam_y),
                    float(record.cam_z),
                    float(record.cam_qx),
                    float(record.cam_qy),
                    float(record.cam_qz),
                    float(record.cam_qw),
                    int(record.width or 0),
                    int(record.height or 0),
                    float(record.fx),
                    float(record.fy),
                    float(record.cx),
                    float(record.cy),
                    float(record.hfov_deg),
                    float(record.sensor_height),
                ),
            )
            record.id = int(cur.lastrowid)
            conn.commit()
        return record, True

    def get_by_id(self, record_id: int) -> Optional[KeyframeRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM map_keyframe WHERE id = ?",
                (int(record_id),),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def update_vlm(
        self,
        record_id: int,
        *,
        room: str,
        key_pois: Sequence[str],
        content: str,
        abstract: str,
    ) -> Optional[KeyframeRecord]:
        """Write VLM fields onto an existing keyframe (async worker)."""
        updated = _utc_now_iso()
        pois = tuple(dict.fromkeys(p.strip() for p in key_pois if p and str(p).strip()))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE map_keyframe
                SET room = ?, key_pois = ?, content = ?, abstract = ?,
                    vlm_done = 1, updated_at = ?
                WHERE id = ?
                """,
                (
                    (room or "未知").strip() or "未知",
                    json.dumps(list(pois), ensure_ascii=False),
                    content or "",
                    abstract or "",
                    updated,
                    int(record_id),
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM map_keyframe WHERE id = ?",
                (int(record_id),),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def upsert_by_spatial_key(self, record: KeyframeRecord) -> KeyframeRecord:
        kept, _inserted = self.insert_if_absent(record)
        return kept

    def get_by_spatial_key(self, spatial_key: str) -> Optional[KeyframeRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM map_keyframe WHERE spatial_key = ?
                ORDER BY updated_at DESC LIMIT 1
                """,
                (spatial_key,),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def list_all(self) -> List[KeyframeRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM map_keyframe ORDER BY updated_at ASC"
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def list_poi_index(
        self,
        *,
        query: str | None = None,
        only_vlm_done: bool = False,
        compact: bool = True,
        limit: int | None = None,
    ) -> List[dict[str, Any]]:
        """Lightweight POI index for agentic search (no RGB/depth blobs).

        ``query`` matches case-insensitively against room / key_pois / abstract.
        ``compact`` drops pose/spatial/updated fields to keep tool results small.
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, room, key_pois, abstract, vlm_done, step,
                       x, y, z, yaw_deg, spatial_key, updated_at
                FROM map_keyframe
                ORDER BY id ASC
                """
            ).fetchall()
        q = (query or "").strip().lower()
        out: List[dict[str, Any]] = []
        for row in rows:
            keys = set(row.keys())
            vlm_done = bool(int(row["vlm_done"])) if "vlm_done" in keys else False
            if only_vlm_done and not vlm_done:
                continue
            pois_raw = row["key_pois"] if "key_pois" in keys else "[]"
            try:
                pois_list = json.loads(pois_raw or "[]")
                if not isinstance(pois_list, list):
                    pois_list = []
            except Exception:  # noqa: BLE001
                pois_list = []
            room = str(row["room"] if "room" in keys and row["room"] else "未知")
            abstract = str(
                row["abstract"] if "abstract" in keys and row["abstract"] else ""
            )
            pois = [str(p) for p in pois_list]
            if q:
                blob = " ".join([room, abstract, *pois]).lower()
                if q not in blob:
                    continue
            item: dict[str, Any] = {
                "id": int(row["id"]),
                "room": room,
                "key_pois": pois,
                "abstract": abstract,
                "vlm_done": vlm_done,
            }
            if not compact:
                item.update(
                    {
                        "step": int(row["step"]),
                        "pose": {
                            "x": float(row["x"]),
                            "y": float(row["y"]),
                            "z": float(row["z"]),
                            "yaw_deg": float(row["yaw_deg"]),
                        },
                        "spatial_key": str(row["spatial_key"]),
                        "updated_at": str(row["updated_at"]),
                    }
                )
            out.append(item)
            if limit is not None and len(out) >= max(1, int(limit)):
                break
        return out

    def get_contents(self, record_ids: Sequence[int]) -> List[dict[str, Any]]:
        """Return text/pose metadata for selected keyframes (no RGB/depth)."""
        ids = [int(i) for i in record_ids]
        if not ids:
            return []
        out: List[dict[str, Any]] = []
        for rid in ids:
            rec = self.get_by_id(rid)
            if rec is None:
                continue
            out.append(
                {
                    "id": int(rec.id) if rec.id is not None else rid,
                    "room": rec.room,
                    "key_pois": list(rec.key_pois),
                    "content": rec.content,
                    "abstract": rec.abstract,
                    "vlm_done": bool(rec.vlm_done),
                    "step": int(rec.step),
                    "note": rec.note,
                    "pose": rec.agent_pose_map(),
                    "camera_pose": rec.camera_pose_map(),
                    "spatial_key": rec.spatial_key,
                    "updated_at": rec.updated_at,
                    "has_rgb": bool(rec.image),
                    "has_depth": bool(rec.depth) and rec.depth_h > 0 and rec.depth_w > 0,
                    "intrinsics": rec.intrinsics_dict(),
                }
            )
        return out

    def nearest_by_xz(
        self,
        x: float,
        z: float,
        *,
        k: int = 4,
        yaw_deg: float | None = None,
    ) -> List[dict[str, Any]]:
        """Return up to ``k`` nearest keyframes by horizontal (x,z) distance.

        Tie-break by absolute yaw delta when ``yaw_deg`` is provided. Metadata
        only (no RGB/depth blobs).
        """
        import math

        limit = max(1, int(k))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, room, key_pois, abstract, content, note, vlm_done, step,
                       x, y, z, yaw_deg, spatial_key, updated_at,
                       width, height
                FROM map_keyframe
                ORDER BY id ASC
                """
            ).fetchall()
        scored: list[tuple[float, float, dict[str, Any]]] = []
        qx = float(x)
        qz = float(z)
        qyaw = None if yaw_deg is None else float(yaw_deg)
        for row in rows:
            keys = set(row.keys())
            rx = float(row["x"]) if "x" in keys else 0.0
            rz = float(row["z"]) if "z" in keys else 0.0
            ryaw = float(row["yaw_deg"]) if "yaw_deg" in keys else 0.0
            dist = math.hypot(rx - qx, rz - qz)
            if qyaw is None:
                yaw_delta = 0.0
            else:
                yaw_delta = abs((ryaw - qyaw + 180.0) % 360.0 - 180.0)
            pois_raw = row["key_pois"] if "key_pois" in keys else "[]"
            try:
                pois_list = json.loads(pois_raw or "[]")
            except Exception:  # noqa: BLE001
                pois_list = []
            if not isinstance(pois_list, list):
                pois_list = []
            scored.append(
                (
                    dist,
                    yaw_delta,
                    {
                        "id": int(row["id"]),
                        "distance_m": round(dist, 3),
                        "yaw_delta_deg": round(yaw_delta, 1),
                        "x": rx,
                        "y": float(row["y"]) if "y" in keys else 0.0,
                        "z": rz,
                        "yaw_deg": ryaw,
                        "step": int(row["step"]) if "step" in keys else 0,
                        "note": str(row["note"] or "") if "note" in keys else "",
                        "room": str(row["room"] or "") if "room" in keys else "",
                        "key_pois": [str(p) for p in pois_list if str(p).strip()],
                        "abstract": str(row["abstract"] or "")
                        if "abstract" in keys
                        else "",
                        "content": str(row["content"] or "")
                        if "content" in keys
                        else "",
                        "vlm_done": bool(int(row["vlm_done"]))
                        if "vlm_done" in keys
                        else False,
                        "spatial_key": str(row["spatial_key"] or "")
                        if "spatial_key" in keys
                        else "",
                        "width": int(row["width"] or 0) if "width" in keys else 0,
                        "height": int(row["height"] or 0) if "height" in keys else 0,
                        "updated_at": str(row["updated_at"] or "")
                        if "updated_at" in keys
                        else "",
                    },
                )
            )
        scored.sort(key=lambda item: (item[0], item[1], item[2]["id"]))
        return [item[2] for item in scored[:limit]]

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM map_keyframe").fetchone()
        return int(row["n"]) if row else 0

    def count_vlm_done(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM map_keyframe WHERE vlm_done = 1"
            ).fetchone()
        return int(row["n"]) if row else 0

    def count_vlm_pending(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM map_keyframe WHERE vlm_done = 0"
            ).fetchone()
        return int(row["n"]) if row else 0

    def list_vlm_pending_ids(self, *, limit: int = 10_000) -> List[int]:
        lim = max(1, int(limit))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM map_keyframe WHERE vlm_done = 0 ORDER BY id ASC LIMIT ?",
                (lim,),
            ).fetchall()
        return [int(r["id"]) for r in rows if r and r["id"] is not None]

    def upsert_map_layer(
        self,
        *,
        occ: OccupancyGrid,
        gvd_mask: np.ndarray,
        gvd_nodes: np.ndarray,
        episode_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> MapLayerRecord:
        """Replace the single occupancy/GVD snapshot (id=1)."""
        h, w = int(occ.height), int(occ.width)
        if gvd_mask.shape != (h, w) or gvd_nodes.shape != (h, w):
            raise ValueError(
                f"GVD shape mismatch: grid={(h, w)} "
                f"mask={gvd_mask.shape} nodes={gvd_nodes.shape}"
            )
        updated = _utc_now_iso()
        nodes_list = gvd_nodes_map_list(occ, gvd_nodes)
        transform = map_grid_transform_dict(
            origin_x=occ.origin_x,
            origin_z=occ.origin_z,
            resolution=occ.resolution,
            height=h,
            width=w,
            frame=MAP_FRAME,
        )
        meta_out = dict(meta or {})
        meta_out["frame"] = MAP_FRAME
        meta_out["map_to_grid"] = transform
        meta_out["gvd_nodes"] = nodes_list
        record = MapLayerRecord(
            id=1,
            episode_id=episode_id,
            frame=MAP_FRAME,
            resolution=float(occ.resolution),
            origin_x=float(occ.origin_x),
            origin_z=float(occ.origin_z),
            height=h,
            width=w,
            grid=encode_array(occ.grid, np.int8),
            log_odds=encode_array(occ.log_odds, np.float32),
            gvd_mask=encode_array(gvd_mask.astype(np.uint8), np.uint8),
            gvd_nodes=encode_array(gvd_nodes.astype(np.uint8), np.uint8),
            gvd_nodes_json=json.dumps(nodes_list, ensure_ascii=False),
            meta_json=json.dumps(meta_out, ensure_ascii=False),
            updated_at=updated,
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO map_layer (
                    id, episode_id, frame, resolution, origin_x, origin_z,
                    height, width, grid, log_odds, gvd_mask, gvd_nodes,
                    gvd_nodes_json, meta_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    episode_id=excluded.episode_id,
                    frame=excluded.frame,
                    resolution=excluded.resolution,
                    origin_x=excluded.origin_x,
                    origin_z=excluded.origin_z,
                    height=excluded.height,
                    width=excluded.width,
                    grid=excluded.grid,
                    log_odds=excluded.log_odds,
                    gvd_mask=excluded.gvd_mask,
                    gvd_nodes=excluded.gvd_nodes,
                    gvd_nodes_json=excluded.gvd_nodes_json,
                    meta_json=excluded.meta_json,
                    updated_at=excluded.updated_at
                """,
                (
                    1,
                    record.episode_id,
                    record.frame,
                    record.resolution,
                    record.origin_x,
                    record.origin_z,
                    record.height,
                    record.width,
                    record.grid,
                    record.log_odds,
                    record.gvd_mask,
                    record.gvd_nodes,
                    record.gvd_nodes_json,
                    record.meta_json,
                    record.updated_at,
                ),
            )
            conn.commit()
        return record

    def load_map_layer(self) -> Optional[MapLayerRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM map_layer WHERE id = 1 LIMIT 1"
            ).fetchone()
        return self._row_to_layer(row) if row else None

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> KeyframeRecord:
        keys = set(row.keys())
        pois_raw = row["key_pois"] if "key_pois" in keys else "[]"
        try:
            pois_list = json.loads(pois_raw or "[]")
            if not isinstance(pois_list, list):
                pois_list = []
        except Exception:  # noqa: BLE001
            pois_list = []
        def _f(name: str, default: float = 0.0) -> float:
            return float(row[name]) if name in keys and row[name] is not None else default

        def _i(name: str, default: int = 0) -> int:
            return int(row[name] or default) if name in keys else default

        return KeyframeRecord(
            id=int(row["id"]),
            spatial_key=row["spatial_key"],
            x=float(row["x"]),
            y=float(row["y"]),
            z=float(row["z"]),
            yaw_deg=float(row["yaw_deg"]),
            step=int(row["step"]),
            note=str(row["note"] or ""),
            image=bytes(row["image"] or b""),
            stamp=str(row["stamp"]),
            updated_at=str(row["updated_at"]),
            room=str(row["room"] if "room" in keys and row["room"] else "未知"),
            key_pois=tuple(str(p) for p in pois_list),
            content=str(row["content"] if "content" in keys and row["content"] else ""),
            abstract=str(
                row["abstract"] if "abstract" in keys and row["abstract"] else ""
            ),
            vlm_done=bool(int(row["vlm_done"])) if "vlm_done" in keys else False,
            depth=bytes(row["depth"] or b"") if "depth" in keys else b"",
            depth_h=_i("depth_h"),
            depth_w=_i("depth_w"),
            frame=str(row["frame"]) if "frame" in keys and row["frame"] else MAP_FRAME,
            qx=_f("qx"),
            qy=_f("qy"),
            qz=_f("qz"),
            qw=_f("qw", 1.0),
            cam_x=_f("cam_x"),
            cam_y=_f("cam_y"),
            cam_z=_f("cam_z"),
            cam_qx=_f("cam_qx"),
            cam_qy=_f("cam_qy"),
            cam_qz=_f("cam_qz"),
            cam_qw=_f("cam_qw", 1.0),
            width=_i("width"),
            height=_i("height"),
            fx=_f("fx"),
            fy=_f("fy"),
            cx=_f("cx"),
            cy=_f("cy"),
            hfov_deg=_f("hfov_deg", 90.0),
            sensor_height=_f("sensor_height", 1.25),
        )

    @staticmethod
    def _row_to_layer(row: sqlite3.Row) -> MapLayerRecord:
        keys = set(row.keys())
        return MapLayerRecord(
            id=int(row["id"]),
            episode_id=row["episode_id"],
            frame=str(row["frame"]) if "frame" in keys and row["frame"] else MAP_FRAME,
            resolution=float(row["resolution"]),
            origin_x=float(row["origin_x"]),
            origin_z=float(row["origin_z"]),
            height=int(row["height"]),
            width=int(row["width"]),
            grid=bytes(row["grid"] or b""),
            log_odds=bytes(row["log_odds"] or b""),
            gvd_mask=bytes(row["gvd_mask"] or b""),
            gvd_nodes=bytes(row["gvd_nodes"] or b""),
            gvd_nodes_json=str(row["gvd_nodes_json"] or "[]")
            if "gvd_nodes_json" in keys
            else "[]",
            meta_json=str(row["meta_json"] or "{}"),
            updated_at=str(row["updated_at"]),
        )


def make_keyframe(
    *,
    hasher: SpatialHasher,
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    step: int,
    image: bytes,
    note: str = "",
    depth: np.ndarray | bytes | None = None,
    depth_h: int = 0,
    depth_w: int = 0,
    frame: str = MAP_FRAME,
    qx: float = 0.0,
    qy: float = 0.0,
    qz: float = 0.0,
    qw: float = 1.0,
    cam_x: float | None = None,
    cam_y: float | None = None,
    cam_z: float | None = None,
    cam_qx: float | None = None,
    cam_qy: float | None = None,
    cam_qz: float | None = None,
    cam_qw: float | None = None,
    width: int = 0,
    height: int = 0,
    fx: float = 0.0,
    fy: float = 0.0,
    cx: float = 0.0,
    cy: float = 0.0,
    hfov_deg: float = 90.0,
    sensor_height: float = 1.25,
) -> KeyframeRecord:
    key = hasher.key_of(x, y, z, yaw_deg)
    now = _utc_now_iso()
    depth_blob = b""
    dh, dw = int(depth_h), int(depth_w)
    if isinstance(depth, np.ndarray):
        depth_blob, dh, dw = encode_depth(depth)
    elif isinstance(depth, (bytes, bytearray)):
        depth_blob = bytes(depth)
    return KeyframeRecord(
        id=None,
        spatial_key=SpatialHasher.key_to_str(key),
        x=x,
        y=y,
        z=z,
        yaw_deg=yaw_deg,
        step=step,
        note=note,
        image=image,
        stamp=now,
        updated_at=now,
        depth=depth_blob,
        depth_h=dh,
        depth_w=dw,
        frame=frame or MAP_FRAME,
        qx=float(qx),
        qy=float(qy),
        qz=float(qz),
        qw=float(qw),
        cam_x=float(x if cam_x is None else cam_x),
        cam_y=float(y if cam_y is None else cam_y),
        cam_z=float(z if cam_z is None else cam_z),
        cam_qx=float(qx if cam_qx is None else cam_qx),
        cam_qy=float(qy if cam_qy is None else cam_qy),
        cam_qz=float(qz if cam_qz is None else cam_qz),
        cam_qw=float(qw if cam_qw is None else cam_qw),
        width=int(width),
        height=int(height),
        fx=float(fx),
        fy=float(fy),
        cx=float(cx),
        cy=float(cy),
        hfov_deg=float(hfov_deg),
        sensor_height=float(sensor_height),
    )


def build_abstract(
    key_pois: Sequence[str],
    *,
    room: str = "",
) -> str:
    """Compact summary from room and key POIs."""
    room_part = (room or "").strip()
    poi_part = ", ".join(dict.fromkeys(p.strip() for p in key_pois if p.strip()))
    parts: list[str] = []
    if room_part:
        parts.append(f"房间: {room_part}")
    if poi_part:
        parts.append(f"POI: {poi_part}")
    return " | ".join(parts) if parts else "empty scene"
