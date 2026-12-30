"""Unit tests for navigate_to_image_point max_distance_m waypoint truncation."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mcp_vlnce import server
from mcp_vlnce.mapping_session import (
    MappingSession,
    _truncate_waypoints_by_distance,
)


def test_truncate_mid_segment_interpolates() -> None:
    wps = [{"x": 1.0, "z": 0.0}, {"x": 2.0, "z": 0.0}]
    out = _truncate_waypoints_by_distance(0.0, 0.0, wps, 1.5)
    assert len(out) == 2
    assert out[0]["x"] == 1.0
    assert out[1]["x"] == 1.5 and out[1]["z"] == 0.0
    # preserves extra keys on interpolated waypoint
    wps2 = [{"x": 2.0, "z": 0.0, "tag": "a"}]
    out2 = _truncate_waypoints_by_distance(0.0, 0.0, wps2, 1.0)
    assert out2 == [{"x": 1.0, "z": 0.0, "tag": "a"}]


def test_truncate_full_polyline_shorter_than_limit() -> None:
    wps = [{"x": 1.0, "z": 0.0}, {"x": 1.0, "z": 1.0}]
    out = _truncate_waypoints_by_distance(0.0, 0.0, wps, 10.0)
    assert out == wps


def test_truncate_empty_and_non_positive_limit() -> None:
    assert _truncate_waypoints_by_distance(0.0, 0.0, [], 1.0) == []
    wps = [{"x": 1.0, "z": 0.0}]
    assert _truncate_waypoints_by_distance(0.0, 0.0, wps, 0.0) is wps
    assert _truncate_waypoints_by_distance(0.0, 0.0, wps, -1.0) is wps


def test_navigate_to_image_point_accepts_max_distance() -> None:
    sig = inspect.signature(server.navigate_to_image_point)
    assert "max_distance_m" in sig.parameters
    assert sig.parameters["max_distance_m"].default is None
    ms_sig = inspect.signature(MappingSession.navigate_to_image_point)
    assert ms_sig.parameters["max_distance_m"].default is None
