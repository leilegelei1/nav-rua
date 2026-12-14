"""Frontier = GVD nodes that can see unknown within range via clear LOS."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from skimage.morphology import disk, binary_dilation

from tools.map.types import FREE, OCCUPIED, UNKNOWN, Frontier, MapperConfig, OccupancyGrid, PoseXZYaw


def _bresenham(gz0: int, gx0: int, gz1: int, gx1: int) -> list[tuple[int, int]]:
    """Grid line from (gz0,gx0) to (gz1,gx1), inclusive."""
    points: list[tuple[int, int]] = []
    dz = abs(gz1 - gz0)
    dx = abs(gx1 - gx0)
    sz = 1 if gz0 < gz1 else -1
    sx = 1 if gx0 < gx1 else -1
    err = dx - dz
    z, x = gz0, gx0
    while True:
        points.append((z, x))
        if z == gz1 and x == gx1:
            break
        e2 = 2 * err
        if e2 > -dz:
            err -= dz
            x += sx
        if e2 < dx:
            err += dx
            z += sz
    return points


def inflate_occupied_mask(
    occ: OccupancyGrid,
    *,
    robot_radius_m: float,
) -> np.ndarray:
    """Boolean HxW: occupied dilated by robot radius (meters)."""
    blocked = occ.grid == OCCUPIED
    cells = int(math.ceil(float(robot_radius_m) / max(float(occ.resolution), 1e-6)))
    if cells <= 0 or not np.any(blocked):
        return blocked.astype(bool)
    return binary_dilation(blocked.astype(bool), footprint=disk(cells))


def line_of_sight_clear(
    occ: OccupancyGrid,
    gz0: int,
    gx0: int,
    gz1: int,
    gx1: int,
    *,
    robot_radius_m: float = 0.15,
    blocked_mask: np.ndarray | None = None,
) -> bool:
    """
    True if the segment stays clear of obstacles including robot radius.

    Intermediate cells must not fall inside occupied dilated by ``robot_radius_m``.
    End cell may be UNKNOWN/FREE.
    """
    if not occ.in_bounds(gx0, gz0) or not occ.in_bounds(gx1, gz1):
        return False
    blocked = (
        blocked_mask
        if blocked_mask is not None
        else inflate_occupied_mask(occ, robot_radius_m=robot_radius_m)
    )
    cells = _bresenham(gz0, gx0, gz1, gx1)
    for z, x in cells[:-1]:
        if blocked[z, x]:
            return False
    return True


def gvd_node_sees_unknown(
    occ: OccupancyGrid,
    gz: int,
    gx: int,
    *,
    range_m: float,
    robot_radius_m: float = 0.15,
    blocked_mask: np.ndarray | None = None,
    max_samples: int = 64,
) -> int:
    """
    Count unknown cells within ``range_m`` of a GVD node with clear LOS.

    Ray origin is the GVD node (viewpoint on the skeleton). LOS accounts for
    ``robot_radius_m`` clearance around the ray.
    """
    if not occ.in_bounds(gx, gz):
        return 0
    res = float(occ.resolution)
    r_cells = int(math.ceil(range_m / max(res, 1e-6)))
    if r_cells <= 0:
        return 0

    blocked = (
        blocked_mask
        if blocked_mask is not None
        else inflate_occupied_mask(occ, robot_radius_m=robot_radius_m)
    )

    h, w = occ.grid.shape
    z0, z1 = max(0, gz - r_cells), min(h, gz + r_cells + 1)
    x0, x1 = max(0, gx - r_cells), min(w, gx + r_cells + 1)
    sub = occ.grid[z0:z1, x0:x1]
    ys, xs = np.where(sub == UNKNOWN)
    if ys.size == 0:
        return 0

    ys = ys + z0
    xs = xs + x0
    dist2 = (ys.astype(np.float64) - gz) ** 2 + (xs.astype(np.float64) - gx) ** 2
    order = np.argsort(dist2)
    range_cells2 = float(r_cells * r_cells)
    visible = 0
    checked = 0
    for idx in order:
        if checked >= max_samples:
            break
        d2 = float(dist2[idx])
        if d2 > range_cells2 or d2 < 1e-9:
            continue
        uz, ux = int(ys[idx]), int(xs[idx])
        checked += 1
        if line_of_sight_clear(
            occ,
            gz,
            gx,
            uz,
            ux,
            robot_radius_m=robot_radius_m,
            blocked_mask=blocked,
        ):
            visible += 1
            if visible >= 8:
                break
    return visible


def _angle_diff_deg(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def _bearing_deg(dx: float, dz: float) -> float:
    """StartFrame/Habitat yaw that faces direction (dx, dz)."""
    return math.degrees(math.atan2(-dx, -dz))


def visible_unknowns_at_node(
    occ: OccupancyGrid,
    gz: int,
    gx: int,
    *,
    range_m: float,
    robot_radius_m: float,
    blocked_mask: np.ndarray,
    max_samples: int = 128,
) -> list[tuple[int, int, float, float]]:
    """
    Return list of (uz, ux, bearing_deg, dist_m) for unknowns with clear LOS.
    """
    if not occ.in_bounds(gx, gz):
        return []
    res = float(occ.resolution)
    r_cells = int(math.ceil(range_m / max(res, 1e-6)))
    if r_cells <= 0:
        return []

    h, w = occ.grid.shape
    z0, z1 = max(0, gz - r_cells), min(h, gz + r_cells + 1)
    x0, x1 = max(0, gx - r_cells), min(w, gx + r_cells + 1)
    sub = occ.grid[z0:z1, x0:x1]
    ys, xs = np.where(sub == UNKNOWN)
    if ys.size == 0:
        return []

    ys = ys + z0
    xs = xs + x0
    dist2 = (ys.astype(np.float64) - gz) ** 2 + (xs.astype(np.float64) - gx) ** 2
    order = np.argsort(dist2)
    range_cells2 = float(r_cells * r_cells)
    out: list[tuple[int, int, float, float]] = []
    for idx in order:
        if len(out) >= max_samples:
            break
        d2 = float(dist2[idx])
        if d2 > range_cells2 or d2 < 1e-9:
            continue
        uz, ux = int(ys[idx]), int(xs[idx])
        if not line_of_sight_clear(
            occ,
            gz,
            gx,
            uz,
            ux,
            robot_radius_m=robot_radius_m,
            blocked_mask=blocked_mask,
        ):
            continue
        dx = (ux - gx) * res
        dz = (uz - gz) * res
        dist_m = math.hypot(dx, dz)
        out.append((uz, ux, _bearing_deg(dx, dz), dist_m))
    return out


def best_yaw_for_visible(
    visibles: Sequence[tuple[int, int, float, float]],
    *,
    fov_deg: float = 90.0,
    yaw_step_deg: float = 15.0,
) -> tuple[float, float]:
    """
    Choose yaw maximizing unknown count inside the camera FOV.

    Primary score: number of clear-LOS unknowns in FOV.
    Tie-break: smaller mean |bearing-yaw| and nearer cells.
    Returns ``(best_yaw_deg, gain)`` where gain is the FOV unknown count.
    """
    if not visibles:
        return 0.0, 0.0
    half = 0.5 * float(fov_deg)
    step = max(1.0, float(yaw_step_deg))
    candidates = [float(y) for y in np.arange(-180.0, 180.0, step)]
    candidates.extend(float(v[2]) for v in visibles)

    best_yaw = 0.0
    best_rank: tuple[float, float, float] | None = None
    for yaw in candidates:
        in_fov: list[tuple[float, float]] = []
        for _uz, _ux, bearing, dist_m in visibles:
            err = abs(_angle_diff_deg(bearing, yaw))
            if err <= half:
                in_fov.append((err, dist_m))
        count = float(len(in_fov))
        if count <= 0:
            continue
        mean_err = sum(e for e, _ in in_fov) / count
        mean_dist = sum(d for _, d in in_fov) / count
        # Maximize count, then alignment, then nearness.
        rank = (count, -mean_err, -mean_dist)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_yaw = float((yaw + 180.0) % 360.0 - 180.0)

    return best_yaw, float(0.0 if best_rank is None else best_rank[0])


def _near_unknown_mask(occ: OccupancyGrid, proximity_m: float) -> np.ndarray:
    """Cells within ``proximity_m`` of any UNKNOWN (including UNKNOWN itself)."""
    unknown = occ.grid == UNKNOWN
    if not np.any(unknown):
        return np.zeros_like(unknown, dtype=bool)
    cells = int(math.ceil(float(proximity_m) / max(float(occ.resolution), 1e-6)))
    if cells <= 0:
        return unknown.astype(bool)
    return binary_dilation(unknown.astype(bool), footprint=disk(cells))


def occupancy_with_unknown_holes_filled(
    occ: OccupancyGrid,
    *,
    fill_m: float,
) -> OccupancyGrid:
    """
    Dilate known (free∪occupied) into UNKNOWN by ``fill_m``.

    Small unknown pockets fully covered by the dilation are painted FREE so
    frontier extraction ignores them. The returned grid is a shallow view for
    frontier logic only — the live map is unchanged.
    """
    fill_m = float(fill_m)
    if fill_m <= 0.0:
        return occ
    cells = int(math.ceil(fill_m / max(float(occ.resolution), 1e-6)))
    if cells <= 0:
        return occ
    grid = np.array(occ.grid, copy=True)
    known = (grid == FREE) | (grid == OCCUPIED)
    if not np.any(known):
        return occ
    grown = binary_dilation(known.astype(bool), footprint=disk(cells))
    fill = (grid == UNKNOWN) & grown
    if np.any(fill):
        grid[fill] = FREE
    return OccupancyGrid(
        grid=grid,
        log_odds=occ.log_odds,
        origin_x=occ.origin_x,
        origin_z=occ.origin_z,
        resolution=occ.resolution,
    )


def suppress_clustered_frontiers(
    frontiers: list[Frontier],
    *,
    min_spacing_m: float,
) -> list[Frontier]:
    """
    Preemptive / greedy NMS over frontier positions.

    Sort by ``(gain, size)`` descending; each kept frontier claims a disk of
    radius ``min_spacing_m`` so nearby viewpoints of the same patch are dropped.
    """
    if not frontiers or float(min_spacing_m) <= 0.0:
        return list(frontiers)
    ordered = sorted(frontiers, key=lambda f: (f.gain, f.size), reverse=True)
    kept: list[Frontier] = []
    min_d2 = float(min_spacing_m) ** 2
    for f in ordered:
        fx, fz = float(f.x), float(f.z)
        dominated = False
        for k in kept:
            if (fx - float(k.x)) ** 2 + (fz - float(k.z)) ** 2 < min_d2:
                dominated = True
                break
        if not dominated:
            kept.append(f)
    return kept


def extract_frontiers(
    occ: OccupancyGrid,
    gvd_nodes: np.ndarray,
    config: MapperConfig,
) -> list[Frontier]:
    """
    Frontiers are **topological GVD nodes** that sit near the unknown frontier.

    A node qualifies only if:
    1. it lies within ``frontier_proximity_m`` of UNKNOWN, and
    2. it has clear LOS to at least one UNKNOWN within ``frontier_range_m``.

    Each frontier stores the heading with max FOV information gain. Nearby
    duplicates of the same patch are removed by greedy NMS (``frontier_nms_m``).
    Small unknown holes are ignored by dilating known cells
    (``frontier_unknown_fill_m``) before extraction.
    """
    if gvd_nodes is None or not np.any(gvd_nodes):
        return []
    if gvd_nodes.shape != occ.grid.shape:
        return []

    range_m = float(getattr(config, "frontier_range_m", 5.0))
    proximity_m = float(getattr(config, "frontier_proximity_m", 1.5))
    nms_m = float(getattr(config, "frontier_nms_m", 2.0))
    fill_m = float(getattr(config, "frontier_unknown_fill_m", 0.25))
    # Prefer dedicated frontier LOS radius; fall back to a conservative fraction
    # of path robot_radius so old configs do not kill doorway frontiers.
    if hasattr(config, "frontier_los_radius_m"):
        los_r = float(getattr(config, "frontier_los_radius_m"))
    else:
        los_r = min(0.15, float(getattr(config, "robot_radius_m", 0.15)))
    fov = float(getattr(config, "frontier_fov_deg", 90.0))
    yaw_step = float(getattr(config, "frontier_yaw_step_deg", 15.0))

    # Work on a hole-filled copy so tiny UNKNOWN pockets do not spawn frontiers.
    occ_f = occupancy_with_unknown_holes_filled(occ, fill_m=fill_m)
    blocked = inflate_occupied_mask(occ_f, robot_radius_m=los_r)
    near_unknown = _near_unknown_mask(occ_f, proximity_m)

    # Only evaluate topological nodes that are already close to the frontier.
    candidates = gvd_nodes.astype(bool) & near_unknown
    zs, xs = np.where(candidates)
    if zs.size == 0:
        return []

    frontiers: list[Frontier] = []
    for gz_i, gx_i in zip(zs.tolist(), xs.tolist()):
        gz, gx = int(gz_i), int(gx_i)
        n_vis = gvd_node_sees_unknown(
            occ_f,
            gz,
            gx,
            range_m=range_m,
            robot_radius_m=los_r,
            blocked_mask=blocked,
        )
        if n_vis <= 0:
            continue
        visibles = visible_unknowns_at_node(
            occ_f,
            gz,
            gx,
            range_m=range_m,
            robot_radius_m=los_r,
            blocked_mask=blocked,
        )
        yaw_deg, gain = best_yaw_for_visible(
            visibles, fov_deg=fov, yaw_step_deg=yaw_step
        )
        x, z = occ.grid_to_world(gx, gz)
        frontiers.append(
            Frontier(
                x=x,
                z=z,
                size=int(n_vis),
                gx=gx,
                gz=gz,
                yaw_deg=yaw_deg,
                gain=gain,
            )
        )

    frontiers = suppress_clustered_frontiers(frontiers, min_spacing_m=nms_m)
    frontiers.sort(key=lambda f: (f.gain, f.size), reverse=True)
    return frontiers


def select_nearest_frontier(
    frontiers: list[Frontier],
    pose: PoseXZYaw,
    *,
    exclude: set[tuple[int, int]] | None = None,
    min_dist_m: float = 0.0,
) -> Frontier | None:
    if not frontiers:
        return None
    best = None
    best_d = float("inf")
    excluded = exclude or set()
    for f in frontiers:
        if (f.gx, f.gz) in excluded:
            continue
        d = math.hypot(f.x - pose.x, f.z - pose.z)
        if d < min_dist_m:
            continue
        if d < best_d:
            best_d = d
            best = f
    return best


def frontier_utility(
    frontier: Frontier,
    pose: PoseXZYaw,
    *,
    travel_m: float,
    dist_power: float = 2.5,
    heading_weight: float = 0.85,
) -> float:
    """
    Trade off information gain vs **GVD travel** / U-turn cost.

    ``travel_m`` should be path length along the GVD (not Euclidean). Heading
    still uses the straight bearing to the frontier for the forward lobe.
    """
    dx = float(frontier.x) - float(pose.x)
    dz = float(frontier.z) - float(pose.z)
    eucl = math.hypot(dx, dz)
    dist = max(float(travel_m), 0.0)
    gain = max(float(frontier.gain), 0.1)
    power = max(float(dist_power), 0.0)
    score = gain / ((1.0 + dist) ** power)
    hw = min(max(float(heading_weight), 0.0), 1.0)
    if hw > 0.0 and eucl > 1e-3:
        bearing = _bearing_deg(dx, dz)
        turn = abs(_angle_diff_deg(bearing, float(pose.yaw_deg)))  # 0..180
        forward = 0.5 * (1.0 + math.cos(math.radians(turn)))  # 1 ahead, 0 behind
        score *= (1.0 - hw) + hw * forward
    return float(score)


def select_frontier(
    frontiers: list[Frontier],
    pose: PoseXZYaw,
    *,
    exclude: set[tuple[int, int]] | None = None,
    min_dist_m: float = 0.0,
    dist_power: float = 2.5,
    heading_weight: float = 0.85,
    occ: OccupancyGrid | None = None,
    gvd_mask: np.ndarray | None = None,
    inflate_m: float = 0.1,
) -> Frontier | None:
    """
    Pick frontier maximizing :func:`frontier_utility`.

    When ``occ`` (+ optional ``gvd_mask``) is provided, travel cost is the GVD
    path length from ``pose``; otherwise falls back to Euclidean distance.
    """
    if not frontiers:
        return None
    excluded = exclude or set()

    graph = None
    travel: dict[tuple[int, int], float] | None = None
    if occ is not None:
        from tools.map.gvd_graph import gvd_travel_costs_m

        graph, travel = gvd_travel_costs_m(
            occ, pose, gvd_mask=gvd_mask, inflate_m=inflate_m
        )
        if not travel:
            travel = None
            graph = None

    best: Frontier | None = None
    best_score = float("-inf")
    for f in frontiers:
        if (f.gx, f.gz) in excluded:
            continue
        if travel is not None and graph is not None:
            snap = graph.nearest_node(int(f.gz), int(f.gx))
            if snap is None or snap not in travel:
                # Unreachable on GVD — skip (do not fall back to Euclidean).
                continue
            d = float(travel[snap])
        else:
            d = math.hypot(f.x - pose.x, f.z - pose.z)
        if d < min_dist_m:
            continue
        score = frontier_utility(
            f,
            pose,
            travel_m=d,
            dist_power=dist_power,
            heading_weight=heading_weight,
        )
        if score > best_score:
            best_score = score
            best = f
    return best


def align_bool_mask_to_occ(
    mask: np.ndarray,
    *,
    old_origin_x: float,
    old_origin_z: float,
    old_resolution: float,
    occ: OccupancyGrid,
) -> np.ndarray:
    """Remap a frozen boolean mask into a (possibly expanded) occupancy grid."""
    out = np.zeros((occ.height, occ.width), dtype=bool)
    if mask is None or mask.size == 0:
        return out
    ys, xs = np.where(mask)
    res = float(old_resolution)
    for gz, gx in zip(ys.tolist(), xs.tolist()):
        wx = old_origin_x + (gx + 0.5) * res
        wz = old_origin_z + (gz + 0.5) * res
        ngx, ngz = occ.world_to_grid(wx, wz)
        if occ.in_bounds(ngx, ngz):
            out[ngz, ngx] = True
    return out


def remap_frontiers_to_occ(
    frontiers: list[Frontier],
    occ: OccupancyGrid,
) -> list[Frontier]:
    """Refresh frontier grid indices after occupancy origin/size changes."""
    out: list[Frontier] = []
    for f in frontiers:
        gx, gz = occ.world_to_grid(f.x, f.z)
        if not occ.in_bounds(gx, gz):
            continue
        out.append(
            Frontier(
                x=f.x,
                z=f.z,
                size=f.size,
                gx=gx,
                gz=gz,
                yaw_deg=f.yaw_deg,
                gain=f.gain,
            )
        )
    return out
