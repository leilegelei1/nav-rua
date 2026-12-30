"""Unit tests for panoramic view_index support in navigate_to_image_point."""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mcp_vlnce.mapping_session import (
    MappingSession,
    _select_panoramic_view,
)
from mcp_vlnce.pose import StartFrame
from tools.map.geometry import point3d_from_observation
from tools.map.types import CameraIntrinsics, PoseXZYaw


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _depth_b64(width: int, height: int, value: float = 2.0) -> str:
    arr = np.full((height, width), value, dtype="<f4")
    return _b64(arr.tobytes())


def _pano_payload(
    width: int = 4,
    height: int = 4,
    *,
    include_view_dims: bool = False,
) -> dict:
    offsets = {0: 0.0, 1: -90.0, 2: 180.0, 3: 90.0}
    names = {0: "front", 1: "right", 2: "back", 3: "left"}
    views = []
    for idx in range(4):
        entry = {
            "view_index": idx,
            "name": names[idx],
            "yaw_offset_deg": offsets[idx],
            "rgb_base64": _b64(f"view-rgb-{idx}".encode()),
            "depth_base64": _depth_b64(width, height, 2.0),
        }
        if include_view_dims:
            entry["width"] = width
            entry["height"] = height
        views.append(entry)
    return {
        "episode_id": "ep",
        "steps": 1,
        "done": False,
        "position": [0.0, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "yaw": 0.0,
        "width": width,
        "height": height,
        "rgb_base64": _b64(b"front-rgb"),
        "depth_base64": _depth_b64(width, height, 2.0),
        "camera_intrinsics": {
            "width": width,
            "height": height,
            "fx": 2.0,
            "fy": 2.0,
            "cx": width / 2.0,
            "cy": height / 2.0,
            "sensor_height": 0.0,
        },
        "views": views,
    }


def test_select_panoramic_view_all_indices() -> None:
    payload = _pano_payload()
    expected_names = {0: "front", 1: "right", 2: "back", 3: "left"}
    expected_offsets = {0: 0.0, 1: -90.0, 2: 180.0, 3: 90.0}
    for idx in range(4):
        view = _select_panoramic_view(payload, idx)
        assert view is not None
        assert view["view_index"] == idx
        assert view["name"] == expected_names[idx]
        assert view["yaw_offset_deg"] == expected_offsets[idx]
        assert view["rgb_jpeg"] == f"view-rgb-{idx}".encode()
        assert view["depth"].shape == (4, 4)
        assert float(view["depth"][0, 0]) == pytest.approx(2.0)
        assert view["width"] == 4
        assert view["height"] == 4


def test_select_panoramic_view_falls_back_to_payload_dims() -> None:
    payload = _pano_payload(width=6, height=4, include_view_dims=False)
    view = _select_panoramic_view(payload, 2)
    assert view is not None
    assert view["width"] == 6 and view["height"] == 4
    assert view["depth"].shape == (4, 6)


def test_select_panoramic_view_invalid_index_lists_valid() -> None:
    payload = _pano_payload()
    with pytest.raises(ValueError) as exc:
        _select_panoramic_view(payload, 7)
    assert "7" in str(exc.value)
    for idx in ("0", "1", "2", "3"):
        assert idx in str(exc.value)


def test_select_panoramic_view_non_panoramic_payload() -> None:
    payload = {"width": 4, "height": 4}
    assert _select_panoramic_view(payload, 0) is None
    with pytest.raises(ValueError) as exc:
        _select_panoramic_view(payload, 1)
    assert "panoramic views are not available" in str(exc.value)


def _center_unproj(yaw_offset_deg: float) -> tuple[float, float]:
    width, height = 4, 4
    intr = CameraIntrinsics(
        width=width,
        height=height,
        fx=2.0,
        fy=2.0,
        cx=width / 2.0,
        cy=height / 2.0,
        sensor_height=0.0,
    )
    depth = np.full((height, width), 2.0, dtype=np.float32)
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0 + yaw_offset_deg)
    out = point3d_from_observation(
        depth=depth,
        intrinsics=intr,
        pose=pose,
        u=width / 2.0,
        v=height / 2.0,
    )
    assert out["success"]
    return float(out["point"]["x"]), float(out["point"]["z"])


def test_raycast_unprojection_directions_per_view() -> None:
    expected = {
        0: (0.0, -2.0),
        1: (2.0, 0.0),
        2: (0.0, 2.0),
        3: (-2.0, 0.0),
    }
    offsets = {0: 0.0, 1: -90.0, 2: 180.0, 3: 90.0}
    for idx, (ex, ez) in expected.items():
        x, z = _center_unproj(offsets[idx])
        assert x == pytest.approx(ex, abs=1e-5), f"view {idx} x"
        assert z == pytest.approx(ez, abs=1e-5), f"view {idx} z"


class _FakeMapper:
    def __init__(self, start_frame: StartFrame) -> None:
        self.start_frame = start_frame
        self.occ = None
        self._last_pose = None
        self._last_obs = None

    def update_from_observation(self, **kwargs):
        return {}

    def refresh_topology(self):
        return {}

    def ensure_covers_world(self, x: float, z: float):
        return {"expanded": False}


class _FakeClient:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def full_observation(self) -> dict:
        return self._payload


def test_navigate_to_image_point_view_index_rotates_goal_and_uses_robot_yaw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _pano_payload()
    session = MappingSession()
    start_frame = StartFrame.from_world([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    session.mapper = _FakeMapper(start_frame)
    session.scene_id = "scene"

    pick_calls: list[dict] = []

    def fake_publish(rgb_jpeg, u, v, *, ok=True, label=None, meta=None):
        pick_calls.append(
            {"rgb_jpeg": rgb_jpeg, "u": u, "v": v, "ok": ok, "label": label, "meta": meta}
        )

    plan_calls: list[dict] = []

    def fake_plan(goal_x, goal_z, **kwargs):
        plan_calls.append({"goal_x": goal_x, "goal_z": goal_z, **kwargs})
        return {
            "success": True,
            "waypoints": [{"x": goal_x, "z": goal_z}],
            "count": 1,
        }

    ground_calls: list[dict] = []

    def fake_ground(**kwargs):
        ground_calls.append(kwargs)
        return {"success": True}

    monkeypatch.setattr(session, "publish_nav_pick", fake_publish)
    monkeypatch.setattr(session, "plan_to_pose", fake_plan)
    monkeypatch.setattr("tools.map.geometry.validate_ground_nav_point", fake_ground)

    # u=v=2000/3 norm1000 -> pixel (2.0, 2.0) -> exact image center.
    u_center = 2000.0 / 3.0
    result = session.navigate_to_image_point(
        _FakeClient(payload),
        u_center,
        u_center,
        follow=False,
        update_map=False,
        view_index=1,
    )

    assert result["success"] is True
    assert result["view_index"] == 1
    assert result["view_name"] == "right"
    assert result["view_yaw_offset_deg"] == pytest.approx(-90.0)
    assert result["unprojection"]["view_index"] == 1
    assert result["unprojection"]["view_name"] == "right"
    assert result["unprojection"]["view_yaw_offset_deg"] == pytest.approx(-90.0)

    # View 1 (right, -90 deg yaw offset) centers the depth ray on +X.
    assert len(plan_calls) == 1
    call = plan_calls[0]
    assert call["goal_x"] == pytest.approx(2.0, abs=1e-3)
    assert call["goal_z"] == pytest.approx(0.0, abs=1e-3)
    # Planning starts from the ACTUAL robot pose, not the rotated view pose.
    assert call["start_x"] == pytest.approx(0.0)
    assert call["start_z"] == pytest.approx(0.0)
    assert call["start_yaw_deg"] == pytest.approx(0.0)

    assert ground_calls
    assert ground_calls[0]["image_height"] == 4

    assert pick_calls
    assert pick_calls[0]["rgb_jpeg"] == b"view-rgb-1"
    assert pick_calls[0]["label"].startswith("pick v1 ")


def test_navigate_to_image_point_invalid_view_index_fails_cleanly() -> None:
    payload = _pano_payload()
    session = MappingSession()
    start_frame = StartFrame.from_world([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    session.mapper = _FakeMapper(start_frame)
    session.scene_id = "scene"

    result = session.navigate_to_image_point(
        _FakeClient(payload),
        500.0,
        500.0,
        follow=False,
        update_map=False,
        view_index=9,
    )
    assert result["success"] is False
    assert "9" in result["error"]
    assert result["view_index"] == 9
