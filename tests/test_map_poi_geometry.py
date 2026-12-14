"""Unit tests for POI index, scene map paths, and KF unprojection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tools.map.geometry import point3d_from_kf
from tools.map.memory.hash import SpatialHasher
from tools.map.memory.store import MemoryStore, encode_depth, make_keyframe
from tools.map.service import MapService, sanitize_scene_id
from tools.map.types import OccupancyGrid


def _write_layer(store: MemoryStore) -> None:
    occ = OccupancyGrid(
        grid=np.zeros((8, 8), dtype=np.int8),
        log_odds=np.zeros((8, 8), dtype=np.float32),
        origin_x=-1.0,
        origin_z=-1.0,
        resolution=0.25,
    )
    gvd = np.zeros((8, 8), dtype=bool)
    gvd[4, 4] = True
    store.upsert_map_layer(
        occ=occ,
        gvd_mask=gvd,
        gvd_nodes=gvd,
        episode_id="ep0",
        meta={"params": {"gvd_inflate_m": 0.1}},
    )


def test_sanitize_and_scene_paths(tmp_path: Path) -> None:
    assert sanitize_scene_id("Scene_01") == "Scene_01"
    db = MapService.scene_db_path(tmp_path, "Scene_01")
    assert db == tmp_path / "Scene_01" / "map_memory.db"
    assert MapService.exists(tmp_path, "Scene_01") is False


def test_list_poi_index_and_contents(tmp_path: Path) -> None:
    db = tmp_path / "map_memory.db"
    store = MemoryStore(db)
    _write_layer(store)
    hasher = SpatialHasher(distance_m=0.5, yaw_deg=30.0)
    depth = np.full((4, 4), 2.0, dtype=np.float32)
    rec = make_keyframe(
        hasher=hasher,
        x=0.0,
        y=0.0,
        z=0.0,
        yaw_deg=0.0,
        step=1,
        image=b"fake-jpeg",
        depth=depth,
        width=4,
        height=4,
        fx=100.0,
        fy=100.0,
        cx=2.0,
        cy=2.0,
    )
    kept, inserted = store.insert_if_absent(rec)
    assert inserted and kept.id is not None
    store.update_vlm(
        int(kept.id),
        room="客厅",
        key_pois=["红色沙发", "木门"],
        content="客厅有红色沙发",
        abstract="房间: 客厅 | POI: 红色沙发, 木门",
    )

    index = store.list_poi_index()
    assert len(index) == 1
    assert index[0]["key_pois"] == ["红色沙发", "木门"]
    assert index[0]["room"] == "客厅"

    contents = store.get_contents([int(kept.id)])
    assert contents[0]["content"] == "客厅有红色沙发"
    assert contents[0]["has_rgb"] is True
    assert contents[0]["has_depth"] is True

    # Scene open + MapService wrappers
    scene = "demo_scene"
    scene_db = MapService.scene_db_path(tmp_path, scene)
    scene_db.parent.mkdir(parents=True)
    scene_db.write_bytes(db.read_bytes())
    assert MapService.exists(tmp_path, scene)
    svc = MapService.open_scene(scene, map_root=tmp_path)
    assert svc.list_poi_index()[0]["id"] == int(kept.id)
    assert svc.get_contents([int(kept.id)])[0]["room"] == "客厅"


def test_point3d_from_kf_optical_axis() -> None:
    depth = np.full((5, 5), 1.5, dtype=np.float32)
    blob, h, w = encode_depth(depth)
    # Identity camera at origin looking along -Z in map frame.
    rec = make_keyframe(
        hasher=SpatialHasher(distance_m=1.0, yaw_deg=45.0),
        x=0.0,
        y=0.0,
        z=0.0,
        yaw_deg=0.0,
        step=0,
        image=b"x",
        depth=blob,
        depth_h=h,
        depth_w=w,
        cam_x=0.0,
        cam_y=1.25,
        cam_z=0.0,
        cam_qx=0.0,
        cam_qy=0.0,
        cam_qz=0.0,
        cam_qw=1.0,
        width=5,
        height=5,
        fx=100.0,
        fy=100.0,
        cx=2.0,
        cy=2.0,
        sensor_height=1.25,
    )
    out = point3d_from_kf(rec, u=2.0, v=2.0)
    assert out["success"] is True
    assert abs(out["point"]["x"]) < 1e-6
    assert abs(out["point"]["y"] - 1.25) < 1e-6
    assert abs(out["point"]["z"] - (-1.5)) < 1e-6
    assert abs(out["nav_goal"]["z"] - (-1.5)) < 1e-6


def test_point3d_from_kf_with_yaw() -> None:
    depth = np.full((3, 3), 2.0, dtype=np.float32)
    blob, h, w = encode_depth(depth)
    yaw = 90.0
    q = Rotation.from_euler("y", np.deg2rad(yaw)).as_quat()
    rec = make_keyframe(
        hasher=SpatialHasher(distance_m=1.0, yaw_deg=45.0),
        x=1.0,
        y=0.0,
        z=2.0,
        yaw_deg=yaw,
        step=0,
        image=b"x",
        depth=blob,
        depth_h=h,
        depth_w=w,
        qx=float(q[0]),
        qy=float(q[1]),
        qz=float(q[2]),
        qw=float(q[3]),
        cam_x=1.0,
        cam_y=1.0,
        cam_z=2.0,
        cam_qx=float(q[0]),
        cam_qy=float(q[1]),
        cam_qz=float(q[2]),
        cam_qw=float(q[3]),
        width=3,
        height=3,
        fx=50.0,
        fy=50.0,
        cx=1.0,
        cy=1.0,
    )
    out = point3d_from_kf(rec, 1.0, 1.0)
    assert out["success"] is True
    # Optical forward -Z under +90° yaw around Y → world -X.
    assert abs(out["point"]["x"] - (1.0 - 2.0)) < 1e-5
    assert abs(out["point"]["z"] - 2.0) < 1e-5
