"""Pixel → map-frame 3D helpers (live RGB-D or keyframe)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from tools.map.memory.store import MAP_FRAME, KeyframeRecord
from tools.map.types import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    CameraIntrinsics,
    OccupancyGrid,
    PoseXZYaw,
)


def resolve_image_uv(
    u: float,
    v: float,
    *,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Resolve agent grounding ``(u,v)`` in 0..1000 → absolute pixels.

    MCP tools accept **only** VLM-native normalized coords (inclusive
    ``[0, 1000]``), then denormalize:

        pixel_u = u / 1000 * (width - 1)
        pixel_v = v / 1000 * (height - 1)

    Raw image pixels are **not** accepted (ambiguous with 0..1000 on ≤1000px images).
    """
    w = max(1, int(width))
    h = max(1, int(height))
    uu = float(u)
    vv = float(v)
    if not (0.0 <= uu <= 1000.0 and 0.0 <= vv <= 1000.0):
        return {
            "success": False,
            "error": (
                f"(u,v)=({uu},{vv}) must be VLM grounding coords in [0,1000]; "
                f"got out-of-range (image is {w}x{h} px after denorm)"
            ),
            "u_in": uu,
            "v_in": vv,
            "width": w,
            "height": h,
            "coord_space": "norm1000",
        }
    pu = uu / 1000.0 * float(max(w - 1, 0))
    pv = vv / 1000.0 * float(max(h - 1, 0))
    return {
        "success": True,
        "u": pu,
        "v": pv,
        "u_in": uu,
        "v_in": vv,
        "coord_space": "norm1000",
        "width": w,
        "height": h,
    }


def validate_ground_nav_point(
    *,
    point_y: float,
    goal_x: float,
    goal_z: float,
    occ: OccupancyGrid | None,
    image_v: float,
    image_height: int,
    y_min: float = -1.50,
    y_max: float = 0.55,
    min_v_ratio: float = 0.28,
    agent_y: float = 0.0,
) -> dict[str, Any]:
    """Reject wall / furniture / ceiling clicks; require near-floor traversable cell."""
    reasons: list[str] = []
    h = max(1, int(image_height))
    v_ratio = float(image_v) / float(h)
    if v_ratio < float(min_v_ratio):
        reasons.append(
            f"pixel too high in image (v_ratio={v_ratio:.2f}<{min_v_ratio}); "
            "click lower on open floor"
        )
    y_min_eff = float(agent_y) + float(y_min)
    y_max_eff = float(agent_y) + float(y_max)
    if not (y_min_eff <= float(point_y) <= y_max_eff):
        reasons.append(
            f"3D point y={float(point_y):.2f} not near floor "
            f"[{y_min_eff},{y_max_eff}]; likely wall/object/ceiling"
        )

    cell = None
    occ_label = None
    if occ is not None:
        gx, gz = occ.world_to_grid(float(goal_x), float(goal_z))
        cell = {"gx": gx, "gz": gz}
        if not occ.in_bounds(gx, gz):
            # Should be rare after ensure_covers_world; OOB is not UNKNOWN.
            reasons.append(
                "goal outside occupancy canvas (map expand failed); "
                "pick a nearer floor point or MOVE_FORWARD to grow the map"
            )
            occ_label = "oob"
        else:
            val = int(occ.grid[gz, gx])
            if val == OCCUPIED:
                occ_label = "occupied"
                reasons.append("goal cell is OCCUPIED (wall/obstacle)")
            elif val == UNKNOWN:
                # Soft A* can traverse unknown at higher cost; still prefer free floor.
                occ_label = "unknown"
            elif val == FREE:
                occ_label = "free"
            else:
                occ_label = str(val)
                reasons.append(f"goal cell unexpected label={val}")

    ok = len(reasons) == 0
    return {
        "success": ok,
        "valid": ok,
        "reasons": reasons,
        "point_y": float(point_y),
        "agent_y": float(agent_y),
        "rel_y": float(point_y) - float(agent_y),
        "v_ratio": float(v_ratio),
        "occ_label": occ_label,
        "cell": cell,
        "error": None if ok else "; ".join(reasons),
    }


def _sample_depth(depth: np.ndarray, u: float, v: float) -> float | None:
    h, w = depth.shape
    ui = int(round(float(u)))
    vi = int(round(float(v)))
    if ui < 0 or vi < 0 or ui >= w or vi >= h:
        return None
    # Prefer a small valid neighborhood if the exact pixel is invalid.
    best = None
    best_dist = 1e9
    for dv in range(-1, 2):
        for du in range(-1, 2):
            x = ui + du
            y = vi + dv
            if x < 0 or y < 0 or x >= w or y >= h:
                continue
            d = float(depth[y, x])
            if not np.isfinite(d) or d <= 0.0:
                continue
            dist = abs(du) + abs(dv)
            if dist < best_dist:
                best = d
                best_dist = dist
    return best


def point3d_from_kf(
    record: KeyframeRecord,
    u: float,
    v: float,
    *,
    depth_min: float = 0.05,
    depth_max: float = 20.0,
) -> dict[str, Any]:
    """Unproject ``(u, v)`` through KF depth/intrinsics into ``start_baselink``.

    Camera optical convention matches occupancy integration:
    ``x=(u-cx)/fx*d``, ``y=-(v-cy)/fy*d``, ``z=-d``, then rigid transform by
    the stored camera pose in the map frame.
    """
    depth = record.depth_array()
    if depth is None:
        return {
            "success": False,
            "error": "keyframe has no depth",
            "kf_id": record.id,
            "u": float(u),
            "v": float(v),
        }
    if record.fx <= 0 or record.fy <= 0:
        return {
            "success": False,
            "error": "keyframe missing camera intrinsics",
            "kf_id": record.id,
            "u": float(u),
            "v": float(v),
        }

    d = _sample_depth(depth, u, v)
    if d is None or d < depth_min or d > depth_max:
        return {
            "success": False,
            "error": "invalid depth at pixel",
            "kf_id": record.id,
            "u": float(u),
            "v": float(v),
            "depth_m": d,
            "valid": False,
        }

    x_c = (float(u) - float(record.cx)) / float(record.fx) * d
    y_c = -(float(v) - float(record.cy)) / float(record.fy) * d
    z_c = -d
    p_cam = np.array([x_c, y_c, z_c], dtype=np.float64)
    R = Rotation.from_quat(
        [record.cam_qx, record.cam_qy, record.cam_qz, record.cam_qw]
    )
    t = np.array([record.cam_x, record.cam_y, record.cam_z], dtype=np.float64)
    p_map = R.apply(p_cam) + t

    goal_x = float(p_map[0])
    goal_z = float(p_map[2])
    # Face the object from the keyframe agent pose toward the projected point.
    dx = goal_x - float(record.x)
    dz = goal_z - float(record.z)
    if math.hypot(dx, dz) > 1e-3:
        goal_yaw_deg = math.degrees(math.atan2(-dx, -dz))
    else:
        goal_yaw_deg = float(record.yaw_deg)

    return {
        "success": True,
        "valid": True,
        "kf_id": record.id,
        "u": float(u),
        "v": float(v),
        "depth_m": float(d),
        "frame": record.frame or MAP_FRAME,
        "point": {
            "x": float(p_map[0]),
            "y": float(p_map[1]),
            "z": float(p_map[2]),
        },
        "nav_goal": {
            "x": goal_x,
            "z": goal_z,
            "yaw_deg": float(goal_yaw_deg),
        },
        "keyframe_pose": record.agent_pose_map(),
    }


def point3d_from_observation(
    *,
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    pose: PoseXZYaw,
    u: float,
    v: float,
    depth_min: float = 0.05,
    depth_max: float = 20.0,
) -> dict[str, Any]:
    """Unproject a current-view pixel into the map frame (start_baselink).

    Same optical convention as occupancy fusion: camera at
    ``(0, sensor_height, 0)`` in agent frame, then rigid to map via ``pose``.
    """
    d = _sample_depth(depth, u, v)
    if d is None or d < depth_min or d > depth_max:
        return {
            "success": False,
            "error": "invalid depth at pixel",
            "u": float(u),
            "v": float(v),
            "depth_m": d,
            "valid": False,
        }
    if intrinsics.fx <= 0 or intrinsics.fy <= 0:
        return {
            "success": False,
            "error": "missing camera intrinsics",
            "u": float(u),
            "v": float(v),
        }

    x_c = (float(u) - float(intrinsics.cx)) / float(intrinsics.fx) * d
    y_c = -(float(v) - float(intrinsics.cy)) / float(intrinsics.fy) * d
    z_c = -d
    sh = float(intrinsics.sensor_height)
    p_agent = np.array([x_c, y_c + sh, z_c], dtype=np.float64)
    yaw = math.radians(float(pose.yaw_deg))
    R = Rotation.from_euler("y", yaw).as_matrix()
    t = np.array([float(pose.x), float(pose.y), float(pose.z)], dtype=np.float64)
    p_map = (R @ p_agent) + t

    goal_x = float(p_map[0])
    goal_z = float(p_map[2])
    dx = goal_x - float(pose.x)
    dz = goal_z - float(pose.z)
    if math.hypot(dx, dz) > 1e-3:
        goal_yaw_deg = math.degrees(math.atan2(-dx, -dz))
    else:
        goal_yaw_deg = float(pose.yaw_deg)

    return {
        "success": True,
        "valid": True,
        "u": float(u),
        "v": float(v),
        "depth_m": float(d),
        "frame": MAP_FRAME,
        "point": {
            "x": float(p_map[0]),
            "y": float(p_map[1]),
            "z": float(p_map[2]),
        },
        "nav_goal": {
            "x": goal_x,
            "z": goal_z,
            "yaw_deg": float(goal_yaw_deg),
        },
        "agent_pose": pose.as_dict(),
        "hint": (
            "Agent (u,v) must be [0,1000] grounding coords; MCP denormalizes. "
            "If plan_to_pose / navigate_to_image_point fails (stairs, unknown), "
            "fall back to discrete MOVE_FORWARD / TURN_*."
        ),
    }
