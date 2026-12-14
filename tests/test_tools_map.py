"""Unit tests for tools.map without Habitat."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest

from tools.map.crop import crop_to_known
from tools.map.frontier import extract_frontiers
from tools.map.gvd import extract_gvd_key_nodes, extract_gvd_mask
from tools.map.memory import MemoryStore, SpatialHasher, make_keyframe
from tools.map.occupancy import create_empty_grid, integrate_depth
from tools.map.types import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    CameraIntrinsics,
    MapperConfig,
    OccupancyGrid,
    PoseXZYaw,
)


def test_mapper_config_vlm_endpoint_starts_empty() -> None:
    cfg = MapperConfig()
    assert cfg.vlm_host == ""
    assert cfg.vlm_model == ""
    assert cfg.vlm_api_key == ""


def test_spatial_hash_and_store(tmp_path: Path) -> None:
    hasher = SpatialHasher(distance_m=2.0, yaw_deg=60.0)
    store = MemoryStore(tmp_path / "map_memory.db")
    depth = np.full((4, 5), 1.25, dtype=np.float32)
    r1 = make_keyframe(
        hasher=hasher,
        x=0.1,
        y=0.0,
        z=0.2,
        yaw_deg=5.0,
        step=0,
        image=b"jpeg-a",
        note="a",
        depth=depth,
    )
    r1, inserted1 = store.insert_if_absent(r1)
    assert inserted1 is True
    r2 = make_keyframe(
        hasher=hasher,
        x=0.5,
        y=0.0,
        z=0.3,
        yaw_deg=10.0,
        step=1,
        image=b"jpeg-b",
        note="b",
    )
    r2, inserted2 = store.insert_if_absent(r2)
    assert r1.spatial_key == r2.spatial_key
    assert inserted2 is False
    assert store.count() == 1
    got = store.get_by_spatial_key(r1.spatial_key)
    assert got is not None
    # First write wins; later same-cell keyframe is not overwritten.
    assert got.image == b"jpeg-a"
    assert got.step == 0
    depth_got = got.depth_array()
    assert depth_got is not None
    np.testing.assert_allclose(depth_got, depth)

    # Full camera pose in map frame (explicit fields for grounding).
    r3 = make_keyframe(
        hasher=hasher,
        x=3.0,
        y=0.1,
        z=-1.0,
        yaw_deg=0.0,
        step=2,
        image=b"jpeg-c",
        depth=depth,
        qx=0.0,
        qy=0.0,
        qz=0.0,
        qw=1.0,
        cam_x=3.0,
        cam_y=1.35,
        cam_z=-1.0,
        cam_qx=0.0,
        cam_qy=0.0,
        cam_qz=0.0,
        cam_qw=1.0,
        width=5,
        height=4,
        fx=10.0,
        fy=10.0,
        cx=2.5,
        cy=2.0,
        sensor_height=1.25,
    )
    r3, inserted3 = store.insert_if_absent(r3)
    assert inserted3 is True
    got3 = store.get_by_id(int(r3.id))
    assert got3 is not None
    assert got3.camera_pose_map()["y"] == pytest.approx(1.35)
    assert got3.intrinsics_dict()["fx"] == pytest.approx(10.0)


def test_best_yaw_prefers_side_with_more_unknown() -> None:
    from tools.map.frontier import best_yaw_for_visible

    # Unknowns mostly toward +X → StartFrame yaw ≈ -90.
    visibles = [
        (0, 0, -90.0, 1.0),
        (0, 0, -85.0, 1.0),
        (0, 0, -95.0, 1.0),
        (0, 0, 90.0, 2.0),  # one on the opposite side
    ]
    yaw, gain = best_yaw_for_visible(visibles, fov_deg=90.0, yaw_step_deg=15.0)
    assert gain > 0
    # Should face the +X cluster, not the lone opposite unknown.
    assert abs(((yaw + 90.0 + 180.0) % 360.0) - 180.0) < 30.0


def test_select_frontier_balances_gain_distance_heading() -> None:
    from tools.map.frontier import frontier_utility, select_frontier
    from tools.map.types import Frontier

    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)  # facing -Z
    near_mid = Frontier(x=0.0, z=-2.0, size=1, gx=1, gz=1, yaw_deg=0.0, gain=40.0)
    far_high = Frontier(x=0.0, z=-12.0, size=1, gx=2, gz=2, yaw_deg=0.0, gain=120.0)
    behind = Frontier(x=0.0, z=3.0, size=1, gx=3, gz=3, yaw_deg=180.0, gain=200.0)
    # Explicit GVD travel lengths (meters).
    assert frontier_utility(near_mid, pose, travel_m=2.0) > frontier_utility(
        far_high, pose, travel_m=12.0
    )
    assert frontier_utility(near_mid, pose, travel_m=2.0) > frontier_utility(
        behind, pose, travel_m=3.0
    )
    pick = select_frontier(
        [far_high, behind, near_mid],
        pose,
        dist_power=2.5,
        heading_weight=0.85,
    )
    assert pick is near_mid


def test_suppress_clustered_frontiers_keeps_best_per_patch() -> None:
    from tools.map.frontier import suppress_clustered_frontiers
    from tools.map.types import Frontier

    a = Frontier(x=0.0, z=0.0, size=1, gx=0, gz=0, yaw_deg=0.0, gain=50.0)
    b = Frontier(x=0.5, z=0.2, size=1, gx=1, gz=0, yaw_deg=10.0, gain=80.0)
    c = Frontier(x=5.0, z=0.0, size=1, gx=2, gz=0, yaw_deg=0.0, gain=40.0)
    out = suppress_clustered_frontiers([a, b, c], min_spacing_m=2.0)
    assert len(out) == 2
    assert b in out and c in out
    assert a not in out


def test_unknown_hole_fill_removes_small_pockets() -> None:
    from tools.map.frontier import occupancy_with_unknown_holes_filled

    n = 40
    res = 0.05
    grid = np.full((n, n), FREE, dtype=np.int8)
    # Tiny 2x2 unknown hole in free space.
    grid[18:20, 18:20] = UNKNOWN
    # Large unknown region on the right.
    grid[:, 30:] = UNKNOWN
    occ = OccupancyGrid(
        grid=grid,
        log_odds=np.zeros((n, n), dtype=np.float32),
        origin_x=-1.0,
        origin_z=-1.0,
        resolution=res,
    )
    filled = occupancy_with_unknown_holes_filled(occ, fill_m=0.10)
    assert filled.grid[18, 18] == FREE
    assert filled.grid[18, 19] == FREE
    # Large unknown still present (boundary shrinks a bit but core remains).
    assert filled.grid[20, 35] == UNKNOWN


def test_gvd_frontier_requires_clear_los_to_unknown() -> None:
    """GVD node is frontier iff unknown in range with obstacle-free ray."""
    from tools.map.frontier import extract_frontiers, line_of_sight_clear

    n = 60
    res = 0.05
    grid = np.full((n, n), UNKNOWN, dtype=np.int8)
    # Free band; solid wall at gx=30 separates left free from right unknown.
    grid[28:33, 5:30] = FREE
    grid[20:40, 30] = OCCUPIED
    log_odds = np.zeros((n, n), dtype=np.float32)
    occ = OccupancyGrid(
        grid=grid,
        log_odds=log_odds,
        origin_x=-1.5,
        origin_z=-1.5,
        resolution=res,
    )
    gvd = np.zeros_like(grid, dtype=bool)
    gvd[30, 8:30] = True  # only left of wall

    cfg = MapperConfig(
        min_frontier_size=1,
        frontier_range_m=5.0,
        frontier_proximity_m=1.0,
        gvd_inflate_m=0.0,
        robot_radius_m=0.15,
    )
    # Through the wall to right-side unknown → blocked (with robot radius).
    assert line_of_sight_clear(occ, 30, 20, 30, 40, robot_radius_m=0.15) is False
    # Along free band to left unknown → clear.
    assert line_of_sight_clear(occ, 30, 20, 30, 2, robot_radius_m=0.15) is True

    nodes = extract_gvd_key_nodes(gvd)
    frontiers = extract_frontiers(occ, nodes, cfg)
    assert frontiers
    for f in frontiers:
        assert nodes[f.gz, f.gx]
        assert f.gx < 30


def test_gvd_key_nodes_are_endpoints_or_junctions() -> None:
    skel = np.zeros((21, 21), dtype=bool)
    skel[10, 2:19] = True  # horizontal corridor
    skel[4:10, 10] = True  # T-junction upward
    nodes = extract_gvd_key_nodes(skel)
    # Ends of arms + the T junction.
    assert nodes[10, 2] and nodes[10, 18] and nodes[4, 10]
    assert nodes[10, 10]
    # Mid-edge chain pixels are not nodes.
    assert not nodes[10, 5]
    assert int(nodes.sum()) < int(skel.sum())


def test_occupancy_gvd_frontier_crop(tmp_path: Path) -> None:
    config = MapperConfig(
        resolution=0.05,
        initial_size_m=6.0,
        depth_max=4.0,
        min_frontier_size=1,
        frontier_proximity_m=1.5,
        stride_u=4,
        stride_v=4,
        gvd_spur_prune_m=0.0,
    )
    occ = create_empty_grid(config)
    # Synthetic wall ahead: constant depth plane.
    h, w = 48, 64
    depth = np.full((h, w), 2.0, dtype=np.float32)
    intr = CameraIntrinsics(
        width=w,
        height=h,
        fx=32.0,
        fy=32.0,
        cx=32.0,
        cy=24.0,
        sensor_height=1.25,
    )
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)
    occ = integrate_depth(occ, depth, pose, intr, config)
    assert np.any(occ.grid == FREE)
    assert np.any(occ.grid == OCCUPIED)

    gvd0 = extract_gvd_mask(occ, inflate_m=0.0, spur_prune_m=0.0)
    assert np.any(gvd0)
    nodes = extract_gvd_key_nodes(gvd0)
    assert np.any(nodes)
    assert int(nodes.sum()) < int(gvd0.sum())
    frontiers = extract_frontiers(occ, nodes, config)
    # Frontier goals must lie on topological GVD nodes.
    for f in frontiers:
        assert nodes[f.gz, f.gx]

    cropped = crop_to_known(occ, config)
    assert cropped.height <= occ.height
    assert cropped.width <= occ.width
    assert np.any(cropped.grid != UNKNOWN)


def test_decode_depth_roundtrip() -> None:
    from mcp_vlnce.client import decode_depth_float32

    h, w = 4, 5
    depth = np.arange(h * w, dtype=np.float32).reshape(h, w)
    payload = {
        "depth_base64": base64.b64encode(depth.astype("<f4").tobytes()).decode("ascii"),
        "width": w,
        "height": h,
    }
    out = decode_depth_float32(payload)
    np.testing.assert_array_equal(out, depth)


def test_explore_mapper_with_fake_client(tmp_path: Path) -> None:
    from tools.map.explore_mapper import ExploreMapper

    h, w = 48, 64
    depth = np.full((h, w), 1.5, dtype=np.float32)
    # Minimal JPEG
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8)).save(buf, format="JPEG")
    rgb_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    depth_b64 = base64.b64encode(depth.astype("<f4").tobytes()).decode("ascii")

    class FakeClient:
        def __init__(self) -> None:
            self.z = 0.0

        def full_observation(self) -> dict:
            return {
                "ok": True,
                "episode_id": "ep-test",
                "steps": int(abs(self.z) / 0.25),
                "done": False,
                "position": [0.0, 0.0, self.z],
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "yaw": 0.0,
                "rgb_base64": rgb_b64,
                "width": w,
                "height": h,
                "depth_base64": depth_b64,
                "camera_intrinsics": {
                    "width": w,
                    "height": h,
                    "fx": 32.0,
                    "fy": 32.0,
                    "cx": 32.0,
                    "cy": 24.0,
                    "hfov_deg": 90.0,
                    "sensor_height": 1.25,
                    "K": [[32.0, 0.0, 32.0], [0.0, 32.0, 24.0], [0.0, 0.0, 1.0]],
                },
            }

    class _MockVLM:
        def analyze(self, image, yolo_labels):  # noqa: ANN001
            from types import SimpleNamespace

            return SimpleNamespace(
                room="客厅",
                key_pois=("沙发", "茶几"),
                description="测试场景描述",
            )

    client = FakeClient()
    mapper = ExploreMapper(
        client,
        tmp_path / "map",
        config=MapperConfig(
            enable_vlm_memory=True,
            vlm_fifo_interval_sec=0.0,
        ),
        vlm_factory=_MockVLM,
    )  # type: ignore[arg-type]
    assert mapper._vlm_worker is not None

    start = mapper.start_mapping()
    assert start["ok"]
    assert start["memory"] >= 1

    client.z = -0.5
    upd = mapper.update_from_observation()
    assert upd["ok"]
    assert upd["known_cells"] > 0
    mapper.flush_memory(timeout_s=5.0)
    assert mapper.memory_vlm_done_count() >= 1
    assert mapper._vlm_worker.stats["processed"] >= 1

    out = mapper.save_map()
    assert (out / "occupancy.npz").is_file()
    assert (out / "occupancy.png").is_file()
    assert (out / "meta.json").is_file()
    assert (out / "map_memory.db").is_file()
    mapper.close()

    client.z = 0.0
    mapper_off = ExploreMapper(
        client,
        tmp_path / "map_off",
        config=MapperConfig(enable_vlm_memory=False),
    )  # type: ignore[arg-type]
    start_off = mapper_off.start_mapping()
    assert start_off["vlm_memory_enabled"] is False
    # Keyframes are still sync-written; only VLM enrichment is skipped.
    assert start_off["memory"] >= 1
    assert start_off.get("start_frame")
    assert mapper_off.store is not None  # map_layer DB still created
    assert mapper_off._vlm_worker is None

    # Resume must restore the same map-frame StartFrame (not the new spawn).
    mapper_off.persist_map_layer(crop=False)
    mapper_off.close()
    client.z = -1.0
    mapper_resume = ExploreMapper(
        client,
        tmp_path / "map_off",
        config=MapperConfig(enable_vlm_memory=False),
    )  # type: ignore[arg-type]
    resumed = mapper_resume.start_mapping(clear_memory=False, resume=True)
    assert resumed["resumed"] is True
    assert abs(float(resumed["pose"]["z"]) + 1.0) < 1e-3
    mapper_resume.close()
    mapper_off.close()


def test_map_debug_server_serves_latest_frames() -> None:
    import json
    import urllib.request

    from tools.map.web_debug import MapDebugServer

    h, w = 20, 30
    grid = np.full((h, w), FREE, dtype=np.int8)
    grid[0, :] = OCCUPIED
    occ = OccupancyGrid(
        grid=grid,
        log_odds=np.zeros((h, w), dtype=np.float32),
        origin_x=-0.5,
        origin_z=-0.5,
        resolution=0.05,
    )
    srv = MapDebugServer(host="127.0.0.1", port=0, viz_scale=2)
    url = srv.start()
    try:
        srv.publish(
            rgb_jpeg=b"\xff\xd8\xff\xd9",
            occ=occ,
            title="unit-test",
            pose=PoseXZYaw(0.0, 0.0, 0.0, 0.0),
            frontiers=[],
        )
        with urllib.request.urlopen(url + "api/state", timeout=2.0) as resp:
            state = json.loads(resp.read().decode("utf-8"))
        assert state["has_rgb"] and state["has_occ"]
        assert state["title"] == "unit-test"
        with urllib.request.urlopen(url + "occ.png", timeout=2.0) as resp:
            assert resp.headers.get_content_type() == "image/png"
            assert len(resp.read()) > 20
    finally:
        srv.close()


def test_map_service_loads_db_and_plans(tmp_path: Path) -> None:
    from tools.map.service import MapService

    cfg = MapperConfig(resolution=0.05, gvd_inflate_m=0.0, gvd_spur_prune_m=0.0)
    h, w = 40, 60
    grid = np.full((h, w), FREE, dtype=np.int8)
    grid[:, 0] = OCCUPIED
    grid[:, -1] = OCCUPIED
    grid[0, :] = OCCUPIED
    grid[-1, :] = OCCUPIED
    occ = OccupancyGrid(
        grid=grid,
        log_odds=np.zeros((h, w), dtype=np.float32),
        origin_x=-1.5,
        origin_z=-1.0,
        resolution=cfg.resolution,
    )
    gvd = extract_gvd_mask(occ, inflate_m=0.0, spur_prune_m=0.0)
    nodes = extract_gvd_key_nodes(gvd)
    assert np.any(gvd)

    store = MemoryStore(tmp_path / "map_memory.db")
    depth = np.full((8, 10), 2.0, dtype=np.float32)
    kf = make_keyframe(
        hasher=SpatialHasher(2.0, 60.0),
        x=0.0,
        y=0.0,
        z=0.0,
        yaw_deg=0.0,
        step=0,
        image=b"jpeg",
        depth=depth,
    )
    store.insert_if_absent(kf)
    store.upsert_map_layer(
        occ=occ,
        gvd_mask=gvd,
        gvd_nodes=nodes,
        episode_id="ep-plan",
        meta={"params": {"gvd_inflate_m": 0.0, "gvd_spur_prune_m": 0.0}},
    )

    svc = MapService.open(tmp_path / "map_memory.db")
    assert svc.episode_id == "ep-plan"
    assert len(svc.list_keyframes()) == 1
    d = svc.keyframe_depth(1)
    assert d is not None
    np.testing.assert_allclose(d, depth)

    tf = svc.map_to_grid()
    assert tf["frame"] == "start_baselink"
    assert "origin_x" in tf and "convention" in tf
    nodes = svc.gvd_node_waypoints()
    assert nodes
    assert {"x", "z", "gx", "gz"} <= set(nodes[0])
    gx, gz = svc.world_to_grid(float(nodes[0]["x"]), float(nodes[0]["z"]))
    assert (gx, gz) == (nodes[0]["gx"], nodes[0]["gz"])

    start = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)
    goal_x, goal_z = occ.grid_to_world(w - 5, h // 2)
    path = svc.plan(start, goal_x, goal_z)
    assert path
    assert abs(path[-1][0] - goal_x) < 0.2
    assert abs(path[-1][1] - goal_z) < 0.2


