"""Short-lived, egocentric floor proposals from one level-camera RGB-D view."""

from __future__ import annotations

import hashlib
import io
import json
import math
from typing import Any

from PIL import Image, ImageDraw

from tools.map.observation import FullObservation


def frame_id(payload: dict[str, Any]) -> str:
    # In particular a turn (even with zero translation), blocked step or reset
    # invalidates a selection. The pose also distinguishes views on older servers.
    key = [payload.get(k) for k in ("episode_instance", "episode_id", "steps", "position", "rotation")]
    return hashlib.blake2s(json.dumps(key).encode(), digest_size=8).hexdigest()


def propose(obs: FullObservation) -> list[dict[str, Any]]:
    """Project a small metric cross on the expected floor; require depth support.

    Compare axial (not radial) depth at all five projections. This rejects e.g.
    a wall at a floor junction that could pass a single point-height test.
    Neither the proposals nor their ordering depend on the episode instruction.
    """
    k = obs.intrinsics
    h, w = obs.depth.shape
    if min(k.fx, k.fy, k.sensor_height) <= 0 or min(h, w) < 2:
        return []

    def supported(x: float, z: float) -> bool:
        for dx, dz in ((0, 0), (-0.12, 0), (0.12, 0), (0, -0.22), (0, 0.22)):
            u = round(k.cx + k.fx * (x + dx) / (z + dz))
            v = round(k.cy + k.fy * k.sensor_height / (z + dz))
            if not (0 <= u < w and 0 <= v < h):
                return False
            d = float(obs.depth[v, u])
            if not math.isfinite(d) or abs(d - (z + dz)) > max(0.10, 0.04 * z):
                return False
        return True

    def pick(center: float, depths: tuple[float, ...]) -> tuple[int, float, float] | None:
        for z in depths:
            for offset in (0, -0.07, 0.07, -0.13, 0.13):
                u = round((center + offset) * (w - 1))
                x = (u - k.cx) * z / k.fx
                if supported(x, z):
                    return u, z, x
        return None

    # One near and one further choice per horizontal sector. Try multiple rays
    # within each sector so narrow passages aren't dependent on one pixel column.
    choices: list[dict[str, Any]] = []
    for center in (0.20, 0.50, 0.80):
        for depths in ((1.0, 1.35, 1.7, 2.05, 2.35), (3.0, 2.7, 3.35, 3.6)):
            point = pick(center, depths)
            if point is None:
                continue
            u, z, x = point
            v = round(k.cy + k.fy * k.sensor_height / z)
            choices.append({
                "id": len(choices) + 1,
                "u": round(1000 * u / (w - 1), 2),
                "v": round(1000 * v / (h - 1), 2),
                "bearing_deg_right": round(math.degrees(math.atan2(x, z)), 1),
                "range_m": round(math.hypot(x, z), 2),
            })
    return choices


TURN_STEP_DEG = 15.0
FORWARD_STEP_M = 0.25
LOCAL_MODE_AFTER_FAILURES = 2
_FALLBACK_ESCAPE = ["TURN_LEFT", "TURN_LEFT", "TURN_LEFT", "TURN_LEFT", "MOVE_FORWARD", "MOVE_FORWARD"]


def escape_actions(choices: list[dict[str, Any]]) -> list[str]:
    """Turn toward a nearby floor patch and step forward. No map planning."""
    if not choices:
        return list(_FALLBACK_ESCAPE)

    def score(item: dict[str, Any]) -> tuple[float, float]:
        bearing = abs(float(item.get("bearing_deg_right") or 0.0))
        rng = float(item.get("range_m") or 0.0)
        # Prefer open floor that is still roughly ahead, then longer free range.
        return (rng - 0.012 * bearing, -bearing)

    chosen = max(choices, key=score)
    bearing = float(chosen.get("bearing_deg_right") or 0.0)
    turn_steps = int(round(abs(bearing) / TURN_STEP_DEG))
    turn_steps = max(0, min(turn_steps, 6))
    actions: list[str] = []
    if abs(bearing) >= 8.0 and turn_steps:
        actions.extend(["TURN_RIGHT" if bearing > 0.0 else "TURN_LEFT"] * turn_steps)
    forward_steps = int(round(min(max(float(chosen.get("range_m") or 0.5), 0.25), 1.0) / FORWARD_STEP_M))
    forward_steps = max(1, min(forward_steps, 4))
    actions.extend(["MOVE_FORWARD"] * forward_steps)
    return actions[:12]


def depth_open_side_actions(depth: Any) -> list[str]:
    """When no floor patch is visible, turn toward the more open side and step."""
    import numpy as np

    arr = np.asarray(depth)
    if arr.ndim != 2 or min(arr.shape) < 2:
        return list(_FALLBACK_ESCAPE)
    h, w = arr.shape
    band = arr[int(h * 0.45) : max(int(h * 0.85), int(h * 0.45) + 1), :]
    finite = np.where(np.isfinite(band), band, 0.0)
    third = max(1, w // 3)
    left = float(np.median(finite[:, :third]))
    center = float(np.median(finite[:, third : 2 * third]))
    right = float(np.median(finite[:, 2 * third :]))
    if center >= 0.85 and center >= left - 0.05 and center >= right - 0.05:
        return ["MOVE_FORWARD", "MOVE_FORWARD"]
    if left >= right:
        return ["TURN_LEFT"] * 4 + ["MOVE_FORWARD", "MOVE_FORWARD"]
    return ["TURN_RIGHT"] * 4 + ["MOVE_FORWARD", "MOVE_FORWARD"]


def annotate(jpeg: bytes, choices: list[dict[str, Any]]) -> bytes:
    if not choices:
        return jpeg
    with Image.open(io.BytesIO(jpeg)) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    radius = max(8, min(16, w // 55))
    for item in choices:
        u = round(item["u"] * (w - 1) / 1000)
        v = round(item["v"] * (h - 1) / 1000)
        draw.ellipse((u - radius, v - radius, u + radius, v + radius), fill="#15334c", outline="yellow", width=2)
        draw.text((u, v), str(item["id"]), anchor="mm", fill="white")
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=88)
    return buf.getvalue()
