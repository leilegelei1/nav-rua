"""Smoke tests for mcp_vlnce mapping tool registration / session helpers."""

from __future__ import annotations

import json
from pathlib import Path

from mcp_vlnce.mapping_session import MappingSession, ok_json
from mcp_vlnce.server import mcp
from tools.map.memory.hash import SpatialHasher
from tools.map.memory.store import MemoryStore, make_keyframe
from tools.map.service import MapService
from tools.map.types import OccupancyGrid
import numpy as np


def test_mapping_tools_registered() -> None:
    # FastMCP keeps tools in _tool_manager
    tools = mcp._tool_manager.list_tools()  # noqa: SLF001
    names = {getattr(t, "name", str(t)) for t in tools}
    expected = {
        "map_status",
        "load_map",
        "start_mapping",
        "ensure_mapping",
        "navigate_to_image_point",
        "start_autonomous_mapping",
        "get_autonomous_mapping_status",
        "stop_autonomous_mapping",
        "configure_mapping_vlm",
        "get_mapping_vlm_config",
        "update_map",
        "get_frontiers",
        "plan_to_frontier",
        "plan_to_pose",
        "save_map",
        "close_mapping",
        "follow_path",
        "scan_in_place",
        "face_yaw",
        "explore_next_frontier",
        "list_all_kf_poi",
        "search_kf_poi",
        "get_kf_content",
        "get_nearest_map_keyframes",
        "get_pose_history",
        "get_kf_rgb",
        "get_point3d_from_kf",
        "get_instruction",
        "get_episode_info",
        "get_observation",
        "execute_action",
        "execute_actions",
    }
    missing = expected - names
    assert not missing, f"missing tools: {sorted(missing)}"


def test_session_configure_vlm_overrides_mapper_config() -> None:
    session = MappingSession()
    before = session.vlm_config()
    assert "vlm_model" in before
    out = session.configure_vlm(
        model="unit-test-model",
        host="http://127.0.0.1:39999/v1",
        api_key="secret-key-xyz",
    )
    assert out["success"] is True
    assert out["vlm_model"] == "unit-test-model"
    assert out["vlm_host"] == "http://127.0.0.1:39999/v1"
    assert out["vlm_api_key_set"] is True
    assert "secret" not in json.dumps(out)
    cfg = session._build_mapper_config()  # noqa: SLF001
    assert cfg.vlm_model == "unit-test-model"
    assert cfg.vlm_host == "http://127.0.0.1:39999/v1"
    assert cfg.vlm_api_key == "secret-key-xyz"


def test_session_hard_disables_vlm_memory() -> None:
    session = MappingSession()
    denied = session.configure_vlm_memory_allowed(False)
    assert denied["vlm_memory_allowed"] is False
    cfg = session._build_mapper_config(enable_vlm_memory=True)  # noqa: SLF001
    assert cfg.enable_vlm_memory is False
    cfg2 = session._build_mapper_config()  # noqa: SLF001
    assert cfg2.enable_vlm_memory is False
    info = session.vlm_config()
    assert info["vlm_memory_allowed"] is False
    assert info["enable_vlm_memory"] is False


def test_session_map_status_and_poi(tmp_path: Path) -> None:
    session = MappingSession()
    session.configure_root(tmp_path)
    status = session.map_status("room_a")
    assert status["exists"] is False
    assert status["scene_id"] == "room_a"

    # Seed a persisted map with one keyframe.
    db = MapService.scene_db_path(tmp_path, "room_a")
    db.parent.mkdir(parents=True)
    store = MemoryStore(db)
    occ = OccupancyGrid(
        grid=np.zeros((4, 4), dtype=np.int8),
        log_odds=np.zeros((4, 4), dtype=np.float32),
        origin_x=0.0,
        origin_z=0.0,
        resolution=0.5,
    )
    gvd = np.zeros((4, 4), dtype=bool)
    gvd[1, 1] = True
    store.upsert_map_layer(occ=occ, gvd_mask=gvd, gvd_nodes=gvd, episode_id="e1")
    rec = make_keyframe(
        hasher=SpatialHasher(distance_m=0.5, yaw_deg=30.0),
        x=0.0,
        y=0.0,
        z=0.0,
        yaw_deg=0.0,
        step=0,
        image=b"jpeg",
        note="seed",
    )
    kept, _ = store.insert_if_absent(rec)
    store.update_vlm(
        int(kept.id),
        room="厨房",
        key_pois=["冰箱"],
        content="有冰箱",
        abstract="房间: 厨房 | POI: 冰箱",
    )

    status2 = session.map_status("room_a")
    assert status2["exists"] is True
    loaded = session.load_map("room_a")
    assert loaded["success"] is True
    pois = session.list_all_kf_poi()
    assert pois["count"] == 1
    assert pois["records"][0]["key_pois"] == ["冰箱"]
    content = session.get_kf_content([int(kept.id)])
    assert content["records"][0]["content"] == "有冰箱"
    rgb = session.get_kf_rgb_bytes(int(kept.id))
    assert rgb == b"jpeg"
    assert "success" in json.loads(ok_json({"success": True}))

    near = make_keyframe(
        hasher=SpatialHasher(distance_m=0.5, yaw_deg=30.0),
        x=0.4,
        y=0.0,
        z=0.1,
        yaw_deg=10.0,
        step=1,
        image=b"jpeg-near",
        note="near",
    )
    far = make_keyframe(
        hasher=SpatialHasher(distance_m=0.5, yaw_deg=30.0),
        x=5.0,
        y=0.0,
        z=5.0,
        yaw_deg=90.0,
        step=2,
        image=b"jpeg-far",
        note="far",
    )
    store.insert_if_absent(near)
    store.insert_if_absent(far)
    nearest = store.nearest_by_xz(0.0, 0.0, k=2, yaw_deg=0.0)
    assert len(nearest) == 2
    assert nearest[0]["note"] in {"seed", "near"}
    assert nearest[0]["distance_m"] <= nearest[1]["distance_m"]


def test_unmapped_search_helpers() -> None:
    from mcp_vlnce.mapping_session import (
        frontier_near_skipped,
        instruction_turn_delta_deg,
        scan_turns_between_views,
        scan_view_side,
        wrap_yaw_deg,
        yaw_delta_deg,
    )

    assert scan_turns_between_views(4) == 6
    assert abs(yaw_delta_deg(10.0, 350.0) - 20.0) < 1e-6
    assert instruction_turn_delta_deg(turn="left", degrees=90) == 90.0
    assert instruction_turn_delta_deg(turn="right", degrees=90) == -90.0
    assert instruction_turn_delta_deg(turn="右转", degrees=45) == -45.0
    assert instruction_turn_delta_deg(relative_deg=-30) == -30.0
    assert instruction_turn_delta_deg() is None
    assert abs(wrap_yaw_deg(190.0) - (-170.0)) < 1e-6
    assert scan_view_side(45.0) == "left"
    assert scan_view_side(-45.0) == "right"
    assert scan_view_side(0.0) == "ahead"
    assert scan_view_side(180.0) == "behind"
    assert frontier_near_skipped(1.0, 1.0, [(1.2, 1.1)]) is True
    assert frontier_near_skipped(1.0, 1.0, [(4.0, 4.0)]) is False

    session = MappingSession()
    missing = session.explore_next_frontier(client=None)  # type: ignore[arg-type]
    assert missing["success"] is False
    assert "ensure_mapping" in str(missing.get("error"))
    scan_missing = session.scan_in_place(client=None)  # type: ignore[arg-type]
    assert scan_missing["success"] is False


def test_pose_trail_records_and_summarizes() -> None:
    from tools.map.types import PoseXZYaw

    session = MappingSession()
    session.record_pose_trail(PoseXZYaw(0.0, 0.0, 0.0, 0.0))
    session.record_pose_trail(PoseXZYaw(0.01, 0.0, 0.0, 2.0))  # tiny move/turn: refresh last
    session.record_pose_trail(PoseXZYaw(0.3, 0.0, -0.2, 2.0))
    session.record_pose_trail(PoseXZYaw(0.6, 0.0, -0.4, 4.0))
    assert len(session.pose_trail_xy()) == 3
    summary = session.get_pose_history()
    assert summary["success"] is True
    assert summary["count"] == 3
    assert summary["length_m"] > 0.3
    assert abs(summary["start"]["x"] - 0.01) < 1e-6
    assert summary["current"]["x"] == 0.6
    check = session.observation_motion_check()
    assert check["required"] is True
    assert check["trail_legend"] == "blue=earlier, red=later"
    assert "motion=" in check["prompt"]
    session.reset()
    assert session.get_pose_history()["count"] == 0


def test_pose_trail_clears_when_episode_changes_or_resets() -> None:
    from tools.map.types import PoseXZYaw

    session = MappingSession()
    session.sync_pose_trail_episode(
        {"episode_id": "0", "map_scene_id": "scene_a", "steps": 0}
    )
    session.record_pose_trail(PoseXZYaw(0.0, 0.0, 0.0, 0.0))
    session.record_pose_trail(PoseXZYaw(0.4, 0.0, -0.3, 10.0))
    session.sync_pose_trail_episode(
        {"episode_id": "0", "map_scene_id": "scene_a", "steps": 4}
    )
    assert session.get_pose_history()["count"] == 2

    session.sync_pose_trail_episode(
        {"episode_id": "1", "map_scene_id": "scene_a", "steps": 0}
    )
    assert session.get_pose_history()["count"] == 0

    session.record_pose_trail(PoseXZYaw(0.0, 0.0, 0.0, 0.0))
    session.record_pose_trail(PoseXZYaw(0.5, 0.0, 0.1, 0.0))
    session.sync_pose_trail_episode(
        {"episode_id": "1", "map_scene_id": "scene_a", "steps": 6}
    )
    assert session.get_pose_history()["count"] == 2
    session.sync_pose_trail_episode(
        {"episode_id": "1", "map_scene_id": "scene_a", "steps": 0}
    )
    assert session.get_pose_history()["count"] == 0

    session.record_pose_trail(PoseXZYaw(0.0, 0.0, 0.0, 0.0))
    session.record_pose_trail(PoseXZYaw(0.3, 0.0, 0.2, 0.0))
    session.sync_pose_trail_episode(
        {"episode_id": "1", "map_scene_id": "scene_b", "steps": 2}
    )
    assert session.get_pose_history()["count"] == 0


def test_history_trail_draws_blue_to_red() -> None:
    from tools.map.io import render_grid_debug
    from tools.map.types import OccupancyGrid
    import numpy as np

    grid = np.zeros((40, 40), dtype=np.int8)
    occ = OccupancyGrid(
        grid=grid,
        log_odds=np.zeros((40, 40), dtype=np.float32),
        origin_x=0.0,
        origin_z=0.0,
        resolution=0.1,
    )
    history = [(0.4, 0.4), (0.8, 0.8), (1.2, 1.2), (1.6, 1.6)]
    img = render_grid_debug(occ, history=history, scale=4, title="trail")
    pixels = list(img.getdata())
    blues = [p for p in pixels if p[2] > 160 and p[0] < 90 and p[1] < 140]
    reds = [p for p in pixels if p[0] > 160 and p[2] < 90]
    assert blues, "early trail should paint blue pixels"
    assert reds, "late trail should paint red pixels"


def test_pose_history_judges_left_right_against_instruction() -> None:
    from tools.map.types import PoseXZYaw

    session = MappingSession()
    session.record_pose_trail(PoseXZYaw(0.0, 0.0, 0.0, 0.0))
    session.record_pose_trail(PoseXZYaw(0.0, 0.0, 0.0, 30.0))
    session.record_pose_trail(PoseXZYaw(0.0, 0.0, 0.0, 60.0))
    session.record_pose_trail(PoseXZYaw(0.0, 0.0, 0.0, 90.0))
    left = session.get_pose_history(expected_turn="left")
    assert left["recent_turn"] == "left"
    assert left["last_turn"]["turn"] == "left"
    assert left["instruction_match"]["matches"] is True
    wrong = session.get_pose_history(expected_turn="right")
    assert wrong["instruction_match"]["matches"] is False
    assert wrong["instruction_match"]["observed"] == "left"

    session.reset()
    session.record_pose_trail(PoseXZYaw(0.0, 0.0, 0.0, 0.0))
    session.record_pose_trail(PoseXZYaw(0.0, 0.0, 0.0, -45.0))
    session.record_pose_trail(PoseXZYaw(0.0, 0.0, 0.0, -90.0))
    right = session.get_pose_history(expected_turn="右转")
    assert right["recent_turn"] == "right"
    assert right["instruction_match"]["matches"] is True
    assert right["instruction_match"]["expected"] == "right"
