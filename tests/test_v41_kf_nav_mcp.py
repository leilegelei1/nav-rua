"""Unit tests for V41 navigate_to_keyframe_point MCP tool."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mcp_vlnce import server


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ("NAV_ROBOT_MINIMAL_TOOLS", "NAV_ROBOT_DISABLE_TOOLS"):
        monkeypatch.delenv(key, raising=False)
    yield


def test_navigate_to_keyframe_point_forwards_exact_arguments(monkeypatch) -> None:
    calls = {}
    client = object()

    class FakeSession:
        def navigate_to_keyframe_point(
            self, cli, kf_id, u, v, follow, update_map, max_actions
        ):
            calls.update(
                {
                    "client": cli,
                    "kf_id": kf_id,
                    "u": u,
                    "v": v,
                    "follow": follow,
                    "update_map": update_map,
                    "max_actions": max_actions,
                }
            )
            return {"success": True, "navigated": True}

    monkeypatch.setattr(server, "get_session", lambda: FakeSession())
    monkeypatch.setattr(server, "_client_or_raise", lambda: client)

    result = server.navigate_to_keyframe_point(
        7, 100, 200, follow=False, update_map=True, max_actions=12
    )

    assert json.loads(result)["success"] is True
    assert calls == {
        "client": client,
        "kf_id": 7,
        "u": 100.0,
        "v": 200.0,
        "follow": False,
        "update_map": True,
        "max_actions": 12,
    }


def test_navigate_to_keyframe_point_exception_returns_error_json(monkeypatch) -> None:
    class BoomSession:
        def navigate_to_keyframe_point(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(server, "get_session", lambda: BoomSession())
    monkeypatch.setattr(server, "_client_or_raise", lambda: object())

    payload = json.loads(server.navigate_to_keyframe_point(1, 0.0, 0.0))

    assert payload["success"] is False
    assert "boom" in payload["error"]


def test_navigate_to_keyframe_point_not_in_minimal_disabled_tools() -> None:
    assert "navigate_to_keyframe_point" not in server.MINIMAL_DISABLED_TOOLS


def test_navigate_to_keyframe_point_registered_under_minimal_tools(monkeypatch) -> None:
    monkeypatch.setenv("NAV_ROBOT_MINIMAL_TOOLS", "1")
    tool_manager = server.mcp._tool_manager  # noqa: SLF001
    original = dict(tool_manager._tools)  # noqa: SLF001
    try:
        removed = server._apply_tool_filters(server.mcp)
        assert "navigate_to_keyframe_point" not in removed
        names = {getattr(t, "name", "") for t in tool_manager.list_tools()}
        assert "navigate_to_keyframe_point" in names
    finally:
        tool_manager._tools.clear()  # noqa: SLF001
        tool_manager._tools.update(original)  # noqa: SLF001
