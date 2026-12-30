"""Unit tests for MappingSession.navigate_to_keyframe_point."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mcp_vlnce.mapping_session import MappingSession


def _ok_unproj() -> dict:
    return {
        "success": True,
        "nav_goal": {"x": 1.5, "z": -2.0, "yaw_deg": 45.0},
        "coord_space": "norm1000",
    }


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, *args, **kwargs):
        record = {"args": args, "kwargs": kwargs}
        self.calls.append(record)
        return record


def _session(monkeypatch: pytest.MonkeyPatch) -> tuple[MappingSession, list[dict]]:
    session = MappingSession()
    failures: list[dict] = []
    orig_fail = session._record_plan_failure

    def rec_fail(client, result):
        failures.append(dict(result))
        return orig_fail(client, result)

    monkeypatch.setattr(session, "_record_plan_failure", rec_fail)
    return session, failures


def _forbid_ground(monkeypatch: pytest.MonkeyPatch) -> list:
    calls: list = []

    def fake_ground(**kwargs):
        calls.append(kwargs)
        raise AssertionError("validate_ground_nav_point must not be called")

    monkeypatch.setattr("tools.map.geometry.validate_ground_nav_point", fake_ground)
    return calls


def test_happy_path_unproject_plan_follow(monkeypatch: pytest.MonkeyPatch) -> None:
    session, failures = _session(monkeypatch)
    ground_calls = _forbid_ground(monkeypatch)
    unproj_calls: list[tuple] = []
    plan_calls: list[dict] = []
    follow_calls: list[dict] = []

    def fake_unproj(kf_id, u, v):
        unproj_calls.append((kf_id, u, v))
        return _ok_unproj()

    def fake_plan(goal_x, goal_z, **kwargs):
        plan_calls.append({"goal_x": goal_x, "goal_z": goal_z, **kwargs})
        return {
            "success": True,
            "waypoints": [{"x": goal_x, "z": goal_z}],
            "count": 1,
        }

    def fake_follow(client, waypoints, **kwargs):
        follow_calls.append({"waypoints": waypoints, **kwargs})
        return {"success": True, "stopped_reason": ""}

    monkeypatch.setattr(session, "get_point3d_from_kf", fake_unproj)
    monkeypatch.setattr(session, "plan_to_pose", fake_plan)
    monkeypatch.setattr(session, "follow_path", fake_follow)

    client = object()
    result = session.navigate_to_keyframe_point(
        client, 7, 500.0, 600.0, follow=True, update_map=False, max_actions=10
    )

    assert result["success"] is True
    assert result["reachable"] is True
    assert result["kf_id"] == 7
    assert unproj_calls == [(7, 500.0, 600.0)]
    assert plan_calls == [
        {
            "goal_x": 1.5,
            "goal_z": -2.0,
            "client": client,
            "record_outcome": False,
        }
    ]
    assert len(follow_calls) == 1
    follow = follow_calls[0]
    assert follow["goal_yaw_deg"] == 45.0
    assert follow["update_map"] is False
    assert follow["max_actions"] >= 120
    assert follow["record_outcome"] is False
    assert ground_calls == []
    assert failures == []


def test_follow_false_skips_follow_path(monkeypatch: pytest.MonkeyPatch) -> None:
    session, failures = _session(monkeypatch)
    _forbid_ground(monkeypatch)

    monkeypatch.setattr(session, "get_point3d_from_kf", lambda *a: _ok_unproj())
    monkeypatch.setattr(
        session,
        "plan_to_pose",
        lambda *a, **k: {"success": True, "waypoints": [{"x": 1.5, "z": -2.0}]},
    )

    def forbidden_follow(*args, **kwargs):
        raise AssertionError("follow_path must not be called when follow=False")

    monkeypatch.setattr(session, "follow_path", forbidden_follow)

    result = session.navigate_to_keyframe_point(object(), 3, 500.0, 500.0, follow=False)

    assert result["success"] is True
    assert result["reachable"] is True
    assert "follow" not in result
    assert failures == []


def test_unproject_failure_records_plan_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    session, failures = _session(monkeypatch)
    _forbid_ground(monkeypatch)

    def fake_unproj(kf_id, u, v):
        return {"success": False, "error": "keyframe 7 not found", "kf_id": kf_id}

    def forbidden_plan(*args, **kwargs):
        raise AssertionError("plan_to_pose must not be called after unproject failure")

    monkeypatch.setattr(session, "get_point3d_from_kf", fake_unproj)
    monkeypatch.setattr(session, "plan_to_pose", forbidden_plan)

    result = session.navigate_to_keyframe_point(object(), 7, 500.0, 500.0)

    assert result["success"] is False
    assert result["reachable"] is False
    assert result["error"] == "keyframe 7 not found"
    assert result["kf_id"] == 7
    assert result["unprojection"]["success"] is False
    assert "fallback" in result
    assert len(failures) == 1
    assert session.consecutive_plan_failures == 1


def test_plan_failure_skips_follow_path(monkeypatch: pytest.MonkeyPatch) -> None:
    session, failures = _session(monkeypatch)
    _forbid_ground(monkeypatch)

    monkeypatch.setattr(session, "get_point3d_from_kf", lambda *a: _ok_unproj())
    monkeypatch.setattr(
        session,
        "plan_to_pose",
        lambda *a, **k: {"success": False, "error": "no_path"},
    )

    def forbidden_follow(*args, **kwargs):
        raise AssertionError("follow_path must not be called after plan failure")

    monkeypatch.setattr(session, "follow_path", forbidden_follow)

    result = session.navigate_to_keyframe_point(object(), 7, 500.0, 500.0)

    assert result["success"] is False
    assert result["reachable"] is False
    assert result["error"] == "no_path"
    assert "fallback" in result
    assert len(failures) == 1
    assert session.consecutive_plan_failures == 1


def test_follow_forward_blocked_sets_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    session, failures = _session(monkeypatch)
    _forbid_ground(monkeypatch)

    monkeypatch.setattr(session, "get_point3d_from_kf", lambda *a: _ok_unproj())
    monkeypatch.setattr(
        session,
        "plan_to_pose",
        lambda *a, **k: {"success": True, "waypoints": [{"x": 1.5, "z": -2.0}]},
    )
    monkeypatch.setattr(
        session,
        "follow_path",
        lambda *a, **k: {
            "success": False,
            "stopped_reason": "forward_blocked",
            "dist_to_goal_m": 5.0,
        },
    )

    result = session.navigate_to_keyframe_point(object(), 7, 500.0, 500.0)

    assert result["success"] is False
    assert result["reachable"] is False
    assert result["error"] == "forward_blocked"
    assert "fallback" in result
    assert result["follow"]["stopped_reason"] == "forward_blocked"
    assert len(failures) == 1
    assert session.consecutive_plan_failures == 1
