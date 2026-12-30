"""Tests for opt-in native panoramic RGB-D sensors in VLNCEEnv."""

import ast
import base64
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vlnce import env as vlnce_env
from vlnce import server as vlnce_server


def _views_obs():
    views = []
    for idx, name, yaw, _rgb_uuid, _depth_uuid in vlnce_env.PANORAMIC_VIEWS:
        views.append(
            {
                "view_index": idx,
                "name": name,
                "yaw_offset_deg": yaw,
                "rgb": np.zeros((4, 5, 4), dtype=np.uint8),
                "depth": np.full((4, 5, 1), 1.5, dtype=np.float32),
            }
        )
    return {
        "episode_id": "ep1",
        "trajectory_id": "traj1",
        "scene_id": "sceneA",
        "map_scene_id": "sceneA",
        "steps": 0,
        "done": False,
        "position": [0.0, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "yaw": 0.0,
        "rgb": np.zeros((4, 5, 3), dtype=np.uint8),
        "depth": np.full((4, 5, 1), 1.5, dtype=np.float32),
        "views": views,
    }


def test_panoramic_views_ordering_and_yaw_signs():
    views = vlnce_env.PANORAMIC_VIEWS
    assert views == (
        (0, "front", 0.0, "rgb", "depth"),
        (1, "right", -90.0, "rgb_right", "depth_right"),
        (2, "back", 180.0, "rgb_back", "depth_back"),
        (3, "left", 90.0, "rgb_left", "depth_left"),
    )
    forward = np.array([0.0, 0.0, -1.0])
    expected = {
        "front": np.array([0.0, 0.0, -1.0]),
        "right": np.array([1.0, 0.0, 0.0]),
        "back": np.array([0.0, 0.0, 1.0]),
        "left": np.array([-1.0, 0.0, 0.0]),
    }
    for _idx, name, yaw_deg, _rgb, _depth in views:
        rot = Rotation.from_euler("y", yaw_deg, degrees=True)
        direction = rot.apply(forward)
        assert np.allclose(direction, expected[name], atol=1e-6), name


def test_panoramic_from_env(monkeypatch):
    for value in ("1", "true", "YES", " on "):
        monkeypatch.setenv("VLNCE_PANORAMIC", value)
        assert vlnce_env.panoramic_from_env() is True
    for value in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("VLNCE_PANORAMIC", value)
        assert vlnce_env.panoramic_from_env() is False
    monkeypatch.delenv("VLNCE_PANORAMIC", raising=False)
    assert vlnce_env.panoramic_from_env() is False


def test_agent_safe_obs_rgb_only_views():
    payload = vlnce_server._agent_safe_obs(_views_obs(), include_rgb=True)
    assert "views" in payload
    assert len(payload["views"]) == 4
    for i, view in enumerate(payload["views"]):
        assert view["view_index"] == i
        assert view["name"] == vlnce_env.PANORAMIC_VIEWS[i][1]
        assert view["yaw_offset_deg"] == vlnce_env.PANORAMIC_VIEWS[i][2]
        assert view["rgb_format"] == "jpeg"
        assert view["width"] == 5
        assert view["height"] == 4
        assert base64.b64decode(view["rgb_base64"])
        assert "depth_base64" not in view
        assert "depth_format" not in view


def test_agent_safe_obs_rgb_and_depth_views():
    payload = vlnce_server._agent_safe_obs(
        _views_obs(), include_rgb=True, include_depth=True
    )
    assert len(payload["views"]) == 4
    for view in payload["views"]:
        assert view["rgb_format"] == "jpeg"
        assert view["depth_format"] == "float32"
        assert view["depth_dtype"] == "float32"
        assert view["depth_unit"] == "meter"
        assert view["width"] == 5
        assert view["height"] == 4
        raw = base64.b64decode(view["depth_base64"])
        assert len(raw) == 4 * 5 * 4
        assert np.allclose(
            np.frombuffer(raw, dtype=np.float32), 1.5
        )


def test_agent_safe_obs_depth_only_views_sets_size():
    payload = vlnce_server._agent_safe_obs(
        _views_obs(), include_rgb=False, include_depth=True
    )
    for view in payload["views"]:
        assert "rgb_base64" not in view
        assert view["depth_base64"]
        assert view["width"] == 5
        assert view["height"] == 4


def test_agent_safe_obs_omits_views_when_absent():
    obs = _views_obs()
    obs.pop("views")
    payload = vlnce_server._agent_safe_obs(obs, include_rgb=True)
    assert "views" not in payload
    assert "rgb_base64" in payload


def test_py36_ast_parse():
    for rel in ("vlnce/env.py", "vlnce/server.py"):
        source = (_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(source, filename=rel)
