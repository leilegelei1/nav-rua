"""Unit tests for failed ground-pick diagnosis in navigate_to_image_point."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mcp_vlnce.mapping_session import _build_ground_diagnosis


def test_vertical_obstacle_hit_reports_surface_and_occupied_issues():
    ground = {
        "success": False,
        "point_y": 0.912,
        "occ_label": "occupied",
        "v_ratio": 0.42,
    }
    diag = _build_ground_diagnosis(512.0, 420.0, 655.36, 268.8, 2.3456, ground)

    assert diag["norm_uv"] == [512.0, 420.0]
    assert diag["pixel_uv"] == [655.4, 268.8]
    assert diag["depth_m"] == 2.346
    assert diag["point_y"] == 0.912
    assert diag["occ_label"] == "occupied"
    assert "hit_vertical_surface" in diag["issues"]
    assert "hit_occupied_cell" in diag["issues"]
    assert "below_floor" not in diag["issues"]
    assert "too_high_in_image" not in diag["issues"]
    assert diag["looks_like_default_guess"] is False
    hint = diag["hint"]
    for fragment in ("512.0", "420.0", "0.912", "occupied", "2.346"):
        assert fragment in hint
    assert "vertical surface" in hint
    assert "default guess" not in hint.lower()


def test_occupied_floor_edge_hits_occupied_cell_only():
    ground = {
        "success": False,
        "point_y": 0.021,
        "occ_label": "occupied",
        "v_ratio": 0.82,
    }
    diag = _build_ground_diagnosis(640.0, 820.0, 819.2, 524.8, 1.5, ground)

    assert diag["issues"] == ["hit_occupied_cell"]
    assert diag["point_y"] == 0.021
    assert diag["occ_label"] == "occupied"
    assert diag["looks_like_default_guess"] is False
    assert "occupied map cell" in diag["hint"]
    assert "clearly away from the failed pixel" in diag["hint"]


def test_rounded_default_guess_is_detected_and_warned():
    ground = {
        "success": False,
        "point_y": 0.05,
        "occ_label": "unknown",
        "v_ratio": 0.5,
    }
    diag = _build_ground_diagnosis(500.0, 500.0, 640.0, 320.0, 3.0, ground)

    assert diag["looks_like_default_guess"] is True
    assert diag["norm_uv"] == [500.0, 500.0]
    hint = diag["hint"].lower()
    assert "default guess" in hint
    assert "multiples of 50" in hint
    assert "do not guess" in hint


def test_non_rounded_off_multiple_point_is_not_default_guess():
    ground = {
        "success": False,
        "point_y": 0.05,
        "occ_label": "unknown",
        "v_ratio": 0.5,
    }
    diag = _build_ground_diagnosis(525.0, 510.0, 672.0, 326.4, None, ground)

    assert diag["looks_like_default_guess"] is False
    assert diag["depth_m"] is None
    assert "default guess" not in diag["hint"].lower()


def test_valid_near_floor_non_rounded_point_has_no_issues():
    ground = {
        "success": True,
        "point_y": 0.047,
        "occ_label": "free",
        "v_ratio": 0.716,
    }
    diag = _build_ground_diagnosis(612.3, 715.8, 783.7, 458.1, 1.8764, ground)

    assert diag["norm_uv"] == [612.3, 715.8]
    assert diag["pixel_uv"] == [783.7, 458.1]
    assert diag["depth_m"] == 1.876
    assert diag["point_y"] == 0.047
    assert diag["occ_label"] == "free"
    assert diag["issues"] == []
    assert diag["looks_like_default_guess"] is False
    hint = diag["hint"]
    assert "612.3" in hint and "715.8" in hint
    assert "0.047" in hint and "free" in hint and "1.876" in hint
    assert "pick a different open-floor (u,v)" in hint


def test_too_high_in_image_and_below_floor_tags():
    ground = {
        "success": False,
        "point_y": -1.8,
        "occ_label": "oob",
        "v_ratio": 0.2,
    }
    diag = _build_ground_diagnosis(311.0, 200.0, 398.1, 128.0, 4.0, ground)

    assert "too_high_in_image" in diag["issues"]
    assert "below_floor" in diag["issues"]
    assert "hit_vertical_surface" not in diag["issues"]
    assert "hit_occupied_cell" not in diag["issues"]
