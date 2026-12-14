"""Local 2.5D free/occ classification → overlay onto global start_baselink grid."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from tools.map.types import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    CameraIntrinsics,
    MapperConfig,
    OccupancyGrid,
    PoseXZYaw,
)

# log_odds reused as per-cell max *local* height (m above robot feet).
_UNOBS_ELEV = np.float32(-1.0e3)


def create_empty_grid(config: MapperConfig) -> OccupancyGrid:
    n = max(8, int(math.ceil(config.initial_size_m / config.resolution)))
    half = 0.5 * n * config.resolution
    grid = np.full((n, n), UNKNOWN, dtype=np.int8)
    elev = np.full((n, n), _UNOBS_ELEV, dtype=np.float32)
    return OccupancyGrid(
        grid=grid,
        log_odds=elev,
        origin_x=-half,
        origin_z=-half,
        resolution=config.resolution,
    )


def _ensure_capacity(
    occ: OccupancyGrid,
    xs: np.ndarray,
    zs: np.ndarray,
    margin_cells: int = 2,
) -> OccupancyGrid:
    if xs.size == 0:
        return occ
    min_gx, min_gz = occ.world_to_grid(float(xs.min()), float(zs.min()))
    max_gx, max_gz = occ.world_to_grid(float(xs.max()), float(zs.max()))
    pad_left = max(0, margin_cells - min_gx)
    pad_right = max(0, max_gx + 1 + margin_cells - occ.width)
    pad_top = max(0, margin_cells - min_gz)
    pad_bottom = max(0, max_gz + 1 + margin_cells - occ.height)
    if pad_left == pad_right == pad_top == pad_bottom == 0:
        return occ

    new_h = occ.height + pad_top + pad_bottom
    new_w = occ.width + pad_left + pad_right
    grid = np.full((new_h, new_w), UNKNOWN, dtype=np.int8)
    elev = np.full((new_h, new_w), _UNOBS_ELEV, dtype=np.float32)
    grid[pad_top : pad_top + occ.height, pad_left : pad_left + occ.width] = occ.grid
    elev[pad_top : pad_top + occ.height, pad_left : pad_left + occ.width] = occ.log_odds
    occ.grid = grid
    occ.log_odds = elev
    occ.origin_x -= pad_left * occ.resolution
    occ.origin_z -= pad_top * occ.resolution
    return occ


def ensure_covers_world(
    occ: OccupancyGrid,
    *,
    x: float,
    z: float,
    margin_cells: int = 2,
) -> OccupancyGrid:
    """Grow the occupancy canvas so ``(x, z)`` is in-bounds (new cells = UNKNOWN).

    Soft A* / image-nav may aim beyond the current map extent; OOB is not the
    same as UNKNOWN-inside-grid, so expand first then plan with unknown cost.
    """
    xs = np.asarray([float(x)], dtype=np.float64)
    zs = np.asarray([float(z)], dtype=np.float64)
    return _ensure_capacity(occ, xs, zs, margin_cells=int(margin_cells))


def _bresenham(x0: int, y0: int, x1: int, y1: int):
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        yield x, y
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy


def _depth_to_agent_local(
    depth: np.ndarray,
    intr: CameraIntrinsics,
    config: MapperConfig,
) -> np.ndarray:
    """
    Back-project depth into **current agent/base_link local frame** (N,3).

    Agent: +Y up from feet, forward -Z (Habitat). Camera assumed at
    ``(0, sensor_height, 0)`` in agent frame (extra sensor pitch ignored unless
    provided later).
    """
    h, w = depth.shape
    vs = np.arange(0, h, max(1, int(config.stride_v)))
    us = np.arange(0, w, max(1, int(config.stride_u)))
    uu, vv = np.meshgrid(us, vs)
    d = depth[vv, uu]
    valid = (d >= config.depth_min) & (d <= config.depth_max) & np.isfinite(d)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64)

    uu = uu[valid].astype(np.float64)
    vv = vv[valid].astype(np.float64)
    d = d[valid].astype(np.float64)
    # Camera optical frame → then shift into agent base (feet origin).
    x_c = (uu - intr.cx) / intr.fx * d
    y_c = -(vv - intr.cy) / intr.fy * d
    z_c = -d
    sh = float(intr.sensor_height)
    return np.stack([x_c, y_c + sh, z_c], axis=-1)


def _agent_to_start_baselink(
    pts_agent: np.ndarray,
    pose: PoseXZYaw,
) -> np.ndarray:
    """Rigid transform agent-local points into start_baselink (global map frame)."""
    if pts_agent.size == 0:
        return pts_agent
    yaw = math.radians(pose.yaw_deg)
    R = Rotation.from_euler("y", yaw).as_matrix()
    # Only xz from pose — local height already measured vs robot feet.
    t = np.array([pose.x, 0.0, pose.z], dtype=np.float64)
    return (R @ pts_agent.T).T + t


def _carve_free_to_obstacles(
    occ: OccupancyGrid,
    cam_gx: int,
    cam_gz: int,
    occ_gxs: np.ndarray,
    occ_gzs: np.ndarray,
) -> None:
    if occ_gxs.size == 0:
        return
    ends = np.unique(np.stack([occ_gxs, occ_gzs], axis=1), axis=0)
    grid = occ.grid
    h, w = grid.shape
    for gx, gz in ends:
        gx_i, gz_i = int(gx), int(gz)
        for cx, cz in _bresenham(cam_gx, cam_gz, gx_i, gz_i):
            if cx == gx_i and cz == gz_i:
                break
            if cx < 0 or cz < 0 or cx >= w or cz >= h:
                continue
            if grid[cz, cx] == OCCUPIED:
                break
            grid[cz, cx] = FREE


def integrate_depth(
    occ: OccupancyGrid,
    depth: np.ndarray,
    pose: PoseXZYaw,
    intr: CameraIntrinsics,
    config: MapperConfig,
) -> OccupancyGrid:
    """
    1) Depth → **agent local** points
    2) Classify free/occ by **local height** (above robot feet)
    3) Transform xz into start_baselink and overlay on the global grid
    """
    pts_local = _depth_to_agent_local(depth, intr, config)
    if pts_local.size == 0:
        return occ

    # --- local classification (relative to robot feet, y≈0 on flat floor) ---
    h_local = pts_local[:, 1] - float(config.ground_y)
    h_min = float(config.obstacle_above_ground_m)
    h_max = config.height_max

    # Drop ceiling / too-high points so they cannot mark distant cells.
    keep = np.ones(h_local.shape, dtype=bool)
    if h_max is not None:
        keep &= h_local <= float(h_max)
    if not np.any(keep):
        return occ
    pts_local = pts_local[keep]
    h_local = h_local[keep]

    # --- to global map frame, then overlay ---
    pts_global = _agent_to_start_baselink(pts_local, pose)
    xs, zs = pts_global[:, 0], pts_global[:, 2]
    occ = _ensure_capacity(occ, xs, zs)

    gxs = np.floor((xs - occ.origin_x) / occ.resolution).astype(np.int32)
    gzs = np.floor((zs - occ.origin_z) / occ.resolution).astype(np.int32)
    inb = (gxs >= 0) & (gzs >= 0) & (gxs < occ.width) & (gzs < occ.height)
    gxs, gzs = gxs[inb], gzs[inb]
    h_local = h_local[inb].astype(np.float32)
    if gxs.size == 0:
        return occ

    flat = gzs.astype(np.int64) * int(occ.width) + gxs.astype(np.int64)
    elev_map = occ.log_odds.reshape(-1)
    grid_flat = occ.grid.reshape(-1)
    n_cells = int(occ.grid.size)

    # Per-cell max local height this frame (ceiling points already dropped).
    frame_max = np.full(n_cells, _UNOBS_ELEV, dtype=np.float32)
    np.maximum.at(frame_max, flat, h_local)
    touched = frame_max > (_UNOBS_ELEV + 1.0)
    np.maximum(elev_map, frame_max, out=elev_map, where=touched)

    # 2.5D: max height in band → OCCUPIED; only low points → FREE.
    # Sticky OCCUPIED is not cleared by later free hits (walls stay).
    cell_max = frame_max[touched]
    cell_idx = np.flatnonzero(touched)
    mark_occ = cell_max >= h_min
    mark_free = ~mark_occ
    if np.any(mark_occ):
        grid_flat[cell_idx[mark_occ]] = OCCUPIED
    if np.any(mark_free):
        free_idx = cell_idx[mark_free]
        writable = grid_flat[free_idx] != OCCUPIED
        grid_flat[free_idx[writable]] = FREE

    # Carve free to this-frame obstacle cells (unique), camera at robot xz.
    if np.any(mark_occ):
        occ_idx = cell_idx[mark_occ]
        occ_gxs = (occ_idx % int(occ.width)).astype(np.int32)
        occ_gzs = (occ_idx // int(occ.width)).astype(np.int32)
        cam_gx, cam_gz = occ.world_to_grid(pose.x, pose.z)
        _carve_free_to_obstacles(occ, cam_gx, cam_gz, occ_gxs, occ_gzs)

    rgx, rgz = occ.world_to_grid(pose.x, pose.z)
    if occ.in_bounds(rgx, rgz) and occ.grid[rgz, rgx] != OCCUPIED:
        occ.grid[rgz, rgx] = FREE
        if occ.log_odds[rgz, rgx] < 0.0:
            occ.log_odds[rgz, rgx] = np.float32(0.0)

    return occ
