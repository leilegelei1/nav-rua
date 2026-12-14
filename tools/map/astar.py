"""Grid A* on occupancy with soft unknown/obstacle costs + robot-radius inflation."""

from __future__ import annotations

import heapq
import math
from typing import Iterable

import numpy as np
from scipy import ndimage

from tools.map.types import FREE, OCCUPIED, UNKNOWN, OccupancyGrid, PoseXZYaw

NEIGHBOR_8 = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def build_traversal_cost(
    occ: OccupancyGrid,
    *,
    free_cost: float = 1.0,
    unknown_cost: float = 5.0,
    occupied_cost: float = 20.0,
    robot_radius_m: float = 0.30,
) -> np.ndarray:
    """Per-cell traversal multiplier after soft inflation by ``robot_radius_m``.

    FREE / UNKNOWN / OCCUPIED are all traversable. Unknown and occupied are
    more expensive than free. Inflation takes the **max** cost under the robot
    disk so paths prefer clearance but can still cross soft barriers.
    """
    grid = occ.grid
    cost = np.full(grid.shape, float(unknown_cost), dtype=np.float32)
    cost[grid == FREE] = float(free_cost)
    cost[grid == UNKNOWN] = float(unknown_cost)
    cost[grid == OCCUPIED] = float(occupied_cost)

    res = max(float(occ.resolution), 1e-6)
    radius_cells = int(math.ceil(float(robot_radius_m) / res))
    if radius_cells <= 0:
        return cost

    yy, xx = np.ogrid[-radius_cells : radius_cells + 1, -radius_cells : radius_cells + 1]
    footprint = (yy * yy + xx * xx) <= (radius_cells * radius_cells)
    # Max-filter: near obstacle/unknown inherits the higher soft cost.
    return ndimage.maximum_filter(
        cost,
        footprint=footprint,
        mode="nearest",
    ).astype(np.float32, copy=False)


def _heuristic(gz: int, gx: int, goal_gz: int, goal_gx: int) -> float:
    dz = float(gz - goal_gz)
    dx = float(gx - goal_gx)
    # Octile distance in cells (admissible with min step cost >= 1 after free).
    adz = abs(dz)
    adx = abs(dx)
    return (adz + adx) + (math.sqrt(2.0) - 2.0) * min(adz, adx)


def _simplify_grid_path(path: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(path) <= 2:
        return path
    out = [path[0]]
    for i in range(1, len(path) - 1):
        z0, x0 = out[-1]
        z1, x1 = path[i]
        z2, x2 = path[i + 1]
        if (z1 - z0, x1 - x0) != (z2 - z1, x2 - x1):
            out.append(path[i])
    out.append(path[-1])
    return out


def plan_astar_path_cells(
    occ: OccupancyGrid,
    *,
    start_gz: int,
    start_gx: int,
    goal_gz: int,
    goal_gx: int,
    free_cost: float = 1.0,
    unknown_cost: float = 5.0,
    occupied_cost: float = 20.0,
    robot_radius_m: float = 0.30,
    simplify: bool = True,
    cost_map: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """8-connected A* on soft-cost occupancy. Returns ``[(gz, gx), ...]``."""
    h, w = int(occ.height), int(occ.width)
    if not (0 <= start_gx < w and 0 <= start_gz < h):
        return []
    if not (0 <= goal_gx < w and 0 <= goal_gz < h):
        return []

    costs = (
        cost_map
        if cost_map is not None
        else build_traversal_cost(
            occ,
            free_cost=free_cost,
            unknown_cost=unknown_cost,
            occupied_cost=occupied_cost,
            robot_radius_m=robot_radius_m,
        )
    )
    start = (int(start_gz), int(start_gx))
    goal = (int(goal_gz), int(goal_gx))
    if start == goal:
        return [start]

    # g-score is path cost in "cell-length * soft multiplier" units.
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    open_heap: list[tuple[float, float, tuple[int, int]]] = []
    heapq.heappush(open_heap, (_heuristic(*start, *goal), 0.0, start))
    closed: set[tuple[int, int]] = set()

    while open_heap:
        _f, g, node = heapq.heappop(open_heap)
        if node in closed:
            continue
        closed.add(node)
        if node == goal:
            break
        gz, gx = node
        for dz, dx in NEIGHBOR_8:
            nz, nx = gz + dz, gx + dx
            if not (0 <= nx < w and 0 <= nz < h):
                continue
            nxt = (nz, nx)
            if nxt in closed:
                continue
            step = math.sqrt(2.0) if dz != 0 and dx != 0 else 1.0
            # Pay the destination cell's inflated soft cost.
            ng = g + step * float(costs[nz, nx])
            if ng < g_score.get(nxt, float("inf")):
                g_score[nxt] = ng
                came_from[nxt] = node
                f = ng + _heuristic(nz, nx, goal[0], goal[1]) * float(free_cost)
                heapq.heappush(open_heap, (f, ng, nxt))

    if goal not in came_from and goal != start:
        return []

    path: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = goal
    while cur is not None:
        path.append(cur)
        cur = came_from.get(cur)
    path.reverse()
    if simplify and path:
        path = _simplify_grid_path(path)
    return path


def plan_astar_path_world(
    occ: OccupancyGrid,
    pose: PoseXZYaw,
    goal_x: float,
    goal_z: float,
    *,
    free_cost: float = 1.0,
    unknown_cost: float = 5.0,
    occupied_cost: float = 20.0,
    robot_radius_m: float = 0.30,
    simplify: bool = True,
) -> list[tuple[float, float]]:
    """Plan soft-cost A* and return world waypoints ``[(x, z), ...]``."""
    sgx, sgz = occ.world_to_grid(pose.x, pose.z)
    ggx, ggz = occ.world_to_grid(goal_x, goal_z)
    cells = plan_astar_path_cells(
        occ,
        start_gz=sgz,
        start_gx=sgx,
        goal_gz=ggz,
        goal_gx=ggx,
        free_cost=free_cost,
        unknown_cost=unknown_cost,
        occupied_cost=occupied_cost,
        robot_radius_m=robot_radius_m,
        simplify=simplify,
    )
    if not cells:
        return []

    waypoints = [occ.grid_to_world(gx, gz) for gz, gx in cells]
    while waypoints and math.hypot(waypoints[0][0] - pose.x, waypoints[0][1] - pose.z) < 0.15:
        if len(waypoints) == 1:
            break
        waypoints.pop(0)

    if math.hypot(waypoints[-1][0] - goal_x, waypoints[-1][1] - goal_z) > 0.05:
        waypoints.append((goal_x, goal_z))
    # Thin dense A* polylines so the follower does not micro-turn every cell.
    if simplify and len(waypoints) > 2:
        waypoints = _thin_waypoints_m(waypoints, min_spacing_m=0.45)
    return waypoints


def _thin_waypoints_m(
    waypoints: list[tuple[float, float]],
    *,
    min_spacing_m: float = 0.45,
) -> list[tuple[float, float]]:
    if len(waypoints) <= 2:
        return waypoints
    out = [waypoints[0]]
    for pt in waypoints[1:-1]:
        px, pz = out[-1]
        if math.hypot(pt[0] - px, pt[1] - pz) >= float(min_spacing_m):
            out.append(pt)
    goal = waypoints[-1]
    if math.hypot(goal[0] - out[-1][0], goal[1] - out[-1][1]) < 1e-3:
        return out
    out.append(goal)
    return out


def path_length_m(waypoints: Iterable[tuple[float, float]]) -> float:
    pts = list(waypoints)
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for (x0, z0), (x1, z1) in zip(pts[:-1], pts[1:]):
        total += math.hypot(x1 - x0, z1 - z0)
    return total
