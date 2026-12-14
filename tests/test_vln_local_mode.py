"""Consecutive planning failures enter local escape mode."""

from __future__ import annotations

import numpy as np

from mcp_vlnce.local_waypoints import (
    depth_open_side_actions,
    escape_actions,
)
from mcp_vlnce.mapping_session import MappingSession
from mcp_vlnce.server import mcp


def test_escape_actions_turn_toward_right_patch_then_step() -> None:
    actions = escape_actions(
        [{"id": 1, "bearing_deg_right": 30.0, "range_m": 1.0}]
    )
    assert actions[:2] == ["TURN_RIGHT", "TURN_RIGHT"]
    assert actions[2:] == ["MOVE_FORWARD"] * 4
    assert "STOP" not in actions


def test_escape_actions_turn_left_for_negative_bearing() -> None:
    actions = escape_actions(
        [{"id": 1, "bearing_deg_right": -15.0, "range_m": 0.5}]
    )
    assert actions[0] == "TURN_LEFT"
    assert actions[-1] == "MOVE_FORWARD"


def test_escape_actions_without_candidates_still_move() -> None:
    actions = escape_actions([])
    assert "MOVE_FORWARD" in actions
    assert actions[0].startswith("TURN_")


def test_depth_open_side_prefers_clearer_left() -> None:
    depth = np.full((40, 60), 0.4, dtype=np.float32)
    depth[:, :20] = 2.4
    actions = depth_open_side_actions(depth)
    assert actions[:4] == ["TURN_LEFT"] * 4
    assert actions[-2:] == ["MOVE_FORWARD", "MOVE_FORWARD"]


def test_two_plan_failures_enter_local_mode_and_block_replanning() -> None:
    session = MappingSession()
    first = session._record_plan_failure(None, {"success": False, "error": "unreachable"})
    assert first["consecutive_plan_failures"] == 1
    assert first["local_mode"] is False
    assert session.local_mode is False
    assert session.local_mode_block(None, tool="plan_to_pose") is None

    second = session._record_plan_failure(None, {"success": False, "error": "unreachable"})
    assert second["local_mode"] is True
    assert second["suggested_actions"]
    assert "MOVE_FORWARD" in second["suggested_actions"]
    blocked = session.local_mode_block(None, tool="navigate_to_image_point")
    assert blocked is not None
    assert blocked["error"] == "local_mode"
    assert blocked["suggested_actions"] == second["suggested_actions"] or blocked["suggested_actions"]


def test_discrete_escape_clears_local_mode() -> None:
    session = MappingSession()
    session._record_plan_failure(None, {"success": False})
    session._record_plan_failure(None, {"success": False})
    assert session.local_mode is True
    session.note_discrete_motion()
    assert session.local_mode is False
    assert session.consecutive_plan_failures == 0
    assert session.local_mode_block(None, tool="follow_path") is None


def test_plan_success_resets_failure_streak() -> None:
    session = MappingSession()
    session._record_plan_failure(None, {"success": False})
    session._record_plan_success()
    session._record_plan_failure(None, {"success": False})
    assert session.local_mode is False
    assert session.consecutive_plan_failures == 1


def test_local_waypoint_tool_is_registered() -> None:
    tools = mcp._tool_manager.list_tools()  # noqa: SLF001
    names = {getattr(t, "name", str(t)) for t in tools}
    assert "get_local_waypoints" in names
