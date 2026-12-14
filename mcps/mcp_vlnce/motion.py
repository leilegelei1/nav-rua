"""Measured movement of a discrete batch or a closed-loop follow."""

from __future__ import annotations

import math
from typing import Any


def motion_summary(observations: list[dict[str, Any]], executed: int) -> dict[str, float | None]:
    # Do not infer motion from intended actions (especially on stairs or after a collision).
    result: dict[str, float | None] = {
        "travel_m": None, "delta_height_m": None, "delta_yaw_deg": None,
    }
    if len(observations) != executed:
        return result
    pairs = [(o.get("previous_position"), o.get("position")) for o in observations]
    if all(before is not None and after is not None for before, after in pairs):
        result["travel_m"] = round(sum(math.dist(a, b) for a, b in pairs), 3)
        result["delta_height_m"] = round(sum(b[1] - a[1] for a, b in pairs), 3)
    if all(o.get("previous_yaw") is not None and o.get("yaw") is not None for o in observations):
        # Wrap per step, then sum: twelve right turns give -180, not +180.
        turns = (math.degrees(o["yaw"] - o["previous_yaw"]) for o in observations)
        result["delta_yaw_deg"] = round(sum(math.remainder(t, 360.0) for t in turns), 1)
    return result
