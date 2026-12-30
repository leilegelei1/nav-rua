"""Unit tests for V3 geometry (pose.y elevation) and relative-Y ground diagnosis."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mcp_vlnce.mapping_session import _build_ground_diagnosis
from tools.map.geometry import point3d_from_observation, validate_ground_nav_point
from tools.map.types import CameraIntrinsics, PoseXZYaw

_STAIRS_WORDS = "prefer short discrete TURN_LEFT/TURN_RIGHT + MOVE_FORWARD"


def test_point3d_from_observation_includes_pose_y():
    depth = np.full((10, 10), 2.0, dtype=np.float32)
    intrinsics = CameraIntrinsics(
        width=10, height=10, fx=10.0, fy=10.0, cx=5.0, cy=5.0, sensor_height=1.25
    )
    pose = PoseXZYaw(x=0.0, y=-0.40, z=0.0, yaw_deg=0.0)
    out = point3d_from_observation(
        depth=depth, intrinsics=intrinsics, pose=pose, u=5.0, v=5.0
    )
    assert out["success"] is True
    assert abs(out["point"]["y"] - (1.25 - 0.40)) < 1e-6


def test_validate_ground_nav_point_relative_to_agent_y():
    kwargs = dict(
        point_y=-0.66,
        goal_x=0.5,
        goal_z=-0.5,
        occ=None,
        image_v=800.0,
        image_height=1000,
    )
    accepted = validate_ground_nav_point(agent_y=-0.40, **kwargs)
    assert accepted["success"] is True
    assert accepted["agent_y"] == -0.40
    assert abs(accepted["rel_y"] - (-0.26)) < 1e-6

    rejected = validate_ground_nav_point(agent_y=0.0, **kwargs)
    assert rejected["success"] is True
    assert rejected["agent_y"] == 0.0
    assert abs(rejected["rel_y"] - (-0.66)) < 1e-6

    rejected_deep = validate_ground_nav_point(
        point_y=-1.80,
        goal_x=0.5,
        goal_z=-0.5,
        occ=None,
        image_v=800.0,
        image_height=1000,
        agent_y=0.0,
    )
    assert rejected_deep["success"] is False
    assert any("not near floor" in r for r in rejected_deep["reasons"])


def test_ground_diagnosis_uses_rel_y_when_present():
    ground = {
        "success": False,
        "point_y": 0.85,
        "rel_y": 0.05,
        "occ_label": "free",
        "v_ratio": 0.7,
    }
    diag = _build_ground_diagnosis(510.0, 700.0, 652.8, 448.0, 1.5, ground)
    assert diag["rel_y"] == 0.05
    assert "hit_vertical_surface" not in diag["issues"]
    assert "below_floor" not in diag["issues"]
    assert "rel_y=0.05" in diag["hint"]
    assert _STAIRS_WORDS not in diag["hint"]


def test_ground_diagnosis_appends_stairs_advice_for_vertical_and_occupied_hits():
    ground = {
        "success": False,
        "point_y": 0.90,
        "rel_y": 1.30,
        "occ_label": "occupied",
        "v_ratio": 0.5,
    }
    diag = _build_ground_diagnosis(510.0, 500.0, 652.8, 320.0, 1.2, ground)
    assert "hit_vertical_surface" in diag["issues"]
    assert "hit_occupied_cell" in diag["issues"]
    assert _STAIRS_WORDS in diag["hint"]
    assert "newel posts" in diag["hint"]
