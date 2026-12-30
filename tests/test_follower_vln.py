"""Unit tests for VLN path-follow preset, detour progress and nav error reporting."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mcp_vlnce.mapping_session import _follow_stopped_failure
from tools.map.types import PoseXZYaw
from tools.path_follow import PathFollowConfig, PathFollower


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def step(self, actions: list[str]) -> dict:
        self.calls.append(list(actions))
        return {"done": False, "actions_executed": list(actions)}


def test_for_vln_defaults() -> None:
    cfg = PathFollowConfig.for_vln()
    assert cfg.lookahead_m == 0.80
    assert cfg.yaw_tolerance_deg == 9.0
    # for_gvd keeps its stable waypoint-only defaults.
    gvd = PathFollowConfig.for_gvd()
    assert gvd.lookahead_m == 0.0
    assert gvd.yaw_tolerance_deg == 12.0


def test_remaining_path_progress_allows_curved_detour() -> None:
    """Detour away from goal initially increases goal distance, not no_progress."""
    client = _FakeClient()
    follower = PathFollower(client=client, config=PathFollowConfig.for_vln())  # type: ignore[arg-type]
    follower.config.max_no_progress_steps = 10
    follower.config.stuck_forward_steps = 1000
    follower.config.max_turn_only_steps = 1000

    start = PoseXZYaw(x=0.0, y=0.0, z=-2.0, yaw_deg=0.0)
    goal = (0.0, 0.0)
    # Go outward (-Z) first: straight-line distance to goal rises 2m → 5m.
    waypoints = [(0.0, -5.0), (2.0, -5.0), (2.0, 0.0), goal]
    sim = {"pose": start}

    def get_pose() -> PoseXZYaw:
        return sim["pose"]

    def on_step(info: dict) -> None:
        sim["pose"] = follower._simulate(sim["pose"], info["step"]["action"])

    result = follower.follow(
        get_pose=get_pose,
        waypoints=waypoints,
        on_step=on_step,
        stop_on_block=True,
        max_actions=300,
    )
    assert result["stopped_reason"] == "reached"
    assert result["path_done"] is True
    assert result["dist_to_goal_m"] is not None
    assert result["dist_to_goal_m"] <= follower.config.goal_reach_m + 1e-6


def test_follow_stopped_failure_reports_top_level_error_and_fallback() -> None:
    for stopped in (
        "forward_blocked",
        "no_progress",
        "turn_stuck",
        "max_actions",
        "no_pose",
    ):
        out = {"success": True, "stopped_reason": stopped}
        failure = _follow_stopped_failure(out)
        assert failure is not None
        error, fallback = failure
        assert error == stopped
        assert fallback
        assert "MOVE_FORWARD" in fallback or "TURN_*" in fallback

    # success=False with no stopped_reason falls back to follow_out error.
    err_failure = _follow_stopped_failure({"success": False, "error": "boom"})
    assert err_failure is not None
    assert err_failure[0] == "boom"
    assert "boom" in err_failure[1]

    # Reached/success is not a failure.
    assert _follow_stopped_failure(
        {"success": True, "stopped_reason": "reached"}
    ) is None
