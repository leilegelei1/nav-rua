"""Unit tests for V4 MCP server panoramic views, view_index, and tool filters."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest
from mcp.server.fastmcp import FastMCP

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mcp_vlnce import server


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        "NAV_ROBOT_PANORAMIC",
        "NAV_ROBOT_INCLUDE_MAP_IMAGE",
        "NAV_ROBOT_MINIMAL_TOOLS",
        "NAV_ROBOT_DISABLE_TOOLS",
    ):
        monkeypatch.delenv(key, raising=False)
    server.reset_local_state()
    yield
    server.reset_local_state()


def _panoramic_payload():
    views = []
    for idx, name in [(0, "front"), (1, "right"), (2, "back"), (3, "left")]:
        views.append(
            {
                "view_index": idx,
                "name": name,
                "yaw_offset_deg": float(idx * 90),
                "rgb_base64": base64.b64encode(f"jpeg-{idx}".encode()).decode("ascii"),
            }
        )
    return {
        "episode_id": "ep1",
        "map_scene_id": "sceneA",
        "steps": 1,
        "position": [0.0, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "views": list(reversed(views)),
    }


def _tool_names(app: FastMCP) -> set[str]:
    return {getattr(t, "name", "") for t in app._tool_manager.list_tools()}  # noqa: SLF001


def test_image_and_meta_panoramic_emits_four_views(monkeypatch) -> None:
    monkeypatch.setenv("NAV_ROBOT_INCLUDE_MAP_IMAGE", "0")
    content = server._image_and_meta(_panoramic_payload())

    images = [item for item in content if isinstance(item, server.Image)]
    assert len(images) == 4
    assert [img.data for img in images] == [
        f"jpeg-{idx}".encode() for idx in range(4)
    ]
    meta = json.loads(content[-1].text)
    assert meta["panoramic"] is True
    assert meta["image_order"] == [
        "front(view_index=0)",
        "right(view_index=1)",
        "back(view_index=2)",
        "left(view_index=3)",
    ]
    assert meta["views"] == [
        {"view_index": 0, "name": "front", "yaw_offset_deg": 0.0},
        {"view_index": 1, "name": "right", "yaw_offset_deg": 90.0},
        {"view_index": 2, "name": "back", "yaw_offset_deg": 180.0},
        {"view_index": 3, "name": "left", "yaw_offset_deg": 270.0},
    ]
    assert meta["panoramic_hint"]


def test_navigate_to_image_point_forwards_view_index(monkeypatch) -> None:
    calls = {}

    class FakeSession:
        def navigate_to_image_point(self, client, u, v, **kwargs):
            calls.update({"client": client, "u": u, "v": v, **kwargs})
            return {"success": True}

    orig_get_session = server.get_session
    monkeypatch.setattr(server, "get_session", lambda: FakeSession())
    monkeypatch.setattr(server, "_client", object())

    try:
        result = server.navigate_to_image_point(10, 20, view_index=2)
    finally:
        monkeypatch.setattr(server, "get_session", orig_get_session)
    assert json.loads(result)["success"] is True
    assert calls["view_index"] == 2
    assert calls["u"] == 10.0
    assert calls["v"] == 20.0


def _make_mcp_with_dummy_tools():
    app = FastMCP("test")

    @app.tool()
    def follow_path() -> str:
        return ""

    @app.tool()
    def get_frontiers() -> str:
        return ""

    @app.tool()
    def plan_to_frontier() -> str:
        return ""

    @app.tool()
    def plan_to_pose() -> str:
        return ""

    @app.tool()
    def other_tool() -> str:
        return ""

    return app


def test_apply_tool_filters_minimal(monkeypatch) -> None:
    app = _make_mcp_with_dummy_tools()
    monkeypatch.setenv("NAV_ROBOT_MINIMAL_TOOLS", "1")
    removed = server._apply_tool_filters(app)
    assert set(removed) == set(server.MINIMAL_DISABLED_TOOLS)
    names = _tool_names(app)
    for name in server.MINIMAL_DISABLED_TOOLS:
        assert name not in names
    assert "other_tool" in names


def test_apply_tool_filters_minimal_off_keeps_tools(monkeypatch) -> None:
    app = _make_mcp_with_dummy_tools()
    monkeypatch.setenv("NAV_ROBOT_MINIMAL_TOOLS", "0")
    removed = server._apply_tool_filters(app)
    assert removed == []
    names = _tool_names(app)
    for name in server.MINIMAL_DISABLED_TOOLS:
        assert name in names
    assert "other_tool" in names


def test_apply_tool_filters_disable_custom_tools(monkeypatch) -> None:
    app = FastMCP("test")

    @app.tool()
    def custom_a() -> str:
        return ""

    @app.tool()
    def custom_b() -> str:
        return ""

    @app.tool()
    def keep_me() -> str:
        return ""

    monkeypatch.setenv("NAV_ROBOT_DISABLE_TOOLS", "custom_a, custom_b,missing_tool")
    removed = server._apply_tool_filters(app)
    assert set(removed) == {"custom_a", "custom_b"}
    names = _tool_names(app)
    assert "custom_a" not in names
    assert "custom_b" not in names
    assert "keep_me" in names
