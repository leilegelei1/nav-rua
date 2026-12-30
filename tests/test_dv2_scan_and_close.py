"""Unit tests for D-v2 scan pose-trail suppression and close-arrival tolerance."""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mcp_vlnce import mapping_session, server
from mcp_vlnce.mapping_session import MappingSession, _follow_stopped_failure
from tools.map.types import PoseXZYaw


def test_record_pose_trail_respects_suppression_flag() -> None:
    session = MappingSession()
    session._suppress_pose_trail = False
    session.record_pose_trail(PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0))
    assert len(session._pose_trail) == 1

    session._suppress_pose_trail = True
    session.record_pose_trail(PoseXZYaw(x=1.0, y=0.0, z=1.0, yaw_deg=90.0))
    session.record_pose_trail(PoseXZYaw(x=2.0, y=0.0, z=2.0, yaw_deg=180.0))
    assert len(session._pose_trail) == 1

    session._suppress_pose_trail = False
    session.record_pose_trail(PoseXZYaw(x=3.0, y=0.0, z=3.0, yaw_deg=270.0))
    assert len(session._pose_trail) == 2
    assert session._pose_trail[-1] == (3.0, 3.0, 270.0)


def test_follow_stopped_failure_close_arrival_tolerance() -> None:
    for stopped in ("no_progress", "forward_blocked"):
        out = {
            "success": False,
            "stopped_reason": stopped,
            "dist_to_goal_m": 0.55,
        }
        assert _follow_stopped_failure(out) is None
        assert _follow_stopped_failure(out, stopped) is None

        out_far = {
            "success": False,
            "stopped_reason": stopped,
            "dist_to_goal_m": 0.56,
        }
        failure = _follow_stopped_failure(out_far)
        assert failure is not None
        assert failure[0] == stopped

        out_none = {"success": False, "stopped_reason": stopped}
        failure_none = _follow_stopped_failure(out_none)
        assert failure_none is not None
        assert failure_none[0] == stopped

        out_nan = {
            "success": False,
            "stopped_reason": stopped,
            "dist_to_goal_m": math.nan,
        }
        assert _follow_stopped_failure(out_nan) is not None

    # Non-close stop reasons still fail even well within the distance tolerance.
    for stopped in ("turn_stuck", "max_actions", "no_pose"):
        out = {"success": False, "stopped_reason": stopped, "dist_to_goal_m": 0.2}
        failure = _follow_stopped_failure(out)
        assert failure is not None
        assert failure[0] == stopped


def test_scan_in_place_signature_defaults() -> None:
    for fn in (server.scan_in_place, mapping_session.MappingSession.scan_in_place):
        params = inspect.signature(fn).parameters
        assert params["views"].default == 4
        assert params["restore_yaw"].default is False
