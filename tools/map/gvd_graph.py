"""Build a GVD adjacency graph and plan grid/world paths on it."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from tools.map.gvd import extract_gvd_mask
from tools.map.types import OccupancyGrid, PoseXZYaw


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


@dataclass(frozen=True)
class GridNode:
    gz: int
    gx: int

    def as_tuple(self) -> tuple[int, int]:
        return (self.gz, self.gx)


@dataclass
class GvdGraph:
    """Sparse 8-connected graph over GVD pixels."""

    nodes: set[tuple[int, int]]
    edges: dict[tuple[int, int], list[tuple[tuple[int, int], float]]]
    gvd_mask: np.ndarray

    def nearest_node(self, gz: int, gx: int) -> tuple[int, int] | None:
        if not self.nodes:
            return None
        if (gz, gx) in self.nodes:
            return (gz, gx)
        # Search expanding ring; fall back to global min if needed.
        h, w = self.gvd_mask.shape
        for radius in range(1, max(h, w) + 1):
            z0, z1 = max(0, gz - radius), min(h, gz + radius + 1)
            x0, x1 = max(0, gx - radius), min(w, gx + radius + 1)
            ys, xs = np.where(self.gvd_mask[z0:z1, x0:x1])
            if ys.size == 0:
                continue
            ys = ys + z0
            xs = xs + x0
            dist2 = (ys - gz) ** 2 + (xs - gx) ** 2
            i = int(np.argmin(dist2))
            return (int(ys[i]), int(xs[i]))
        return None


def build_gvd_graph(
    occ: OccupancyGrid,
    gvd_mask: np.ndarray | None = None,
    *,
    inflate_m: float = 0.5,
) -> GvdGraph:
    mask = (
        extract_gvd_mask(occ, inflate_m=inflate_m)
        if gvd_mask is None
        else gvd_mask.astype(bool)
    )
    ys, xs = np.where(mask)
    nodes = {(int(z), int(x)) for z, x in zip(ys.tolist(), xs.tolist())}
    edges: dict[tuple[int, int], list[tuple[tuple[int, int], float]]] = {n: [] for n in nodes}
    for gz, gx in nodes:
        for dz, dx in NEIGHBOR_8:
            nz, nx = gz + dz, gx + dx
            if (nz, nx) not in nodes:
                continue
            cost = math.sqrt(2.0) if dz != 0 and dx != 0 else 1.0
            edges[(gz, gx)].append(((nz, nx), cost))
    return GvdGraph(nodes=nodes, edges=edges, gvd_mask=mask)


def _dijkstra_distances(
    graph: GvdGraph,
    start: tuple[int, int],
) -> dict[tuple[int, int], float]:
    """Single-source Dijkstra; edge weights are in **grid cells** (1 or √2)."""
    if start not in graph.nodes:
        return {}
    dist: dict[tuple[int, int], float] = {start: 0.0}
    heap: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
    visited: set[tuple[int, int]] = set()
    while heap:
        d, node = heapq.heappop(heap)
        if node in visited:
            continue
        visited.add(node)
        for nxt, w in graph.edges.get(node, []):
            nd = d + w
            if nd < dist.get(nxt, float("inf")):
                dist[nxt] = nd
                heapq.heappush(heap, (nd, nxt))
    return dist


def gvd_travel_costs_m(
    occ: OccupancyGrid,
    pose: PoseXZYaw,
    *,
    gvd_mask: np.ndarray | None = None,
    inflate_m: float = 0.5,
) -> tuple[GvdGraph, dict[tuple[int, int], float]]:
    """
    Path length (meters) along the GVD from ``pose`` to every skeleton cell.

    Returns ``(graph, costs)`` so callers can snap frontier cells with
    ``graph.nearest_node`` and read ``costs[node]``.
    """
    graph = build_gvd_graph(occ, gvd_mask=gvd_mask, inflate_m=inflate_m)
    sgx, sgz = occ.world_to_grid(pose.x, pose.z)
    start = graph.nearest_node(sgz, sgx)
    if start is None:
        return graph, {}
    dist_cells = _dijkstra_distances(graph, start)
    res = float(occ.resolution)
    costs = {n: float(d) * res for n, d in dist_cells.items()}
    return graph, costs


def _dijkstra(
    graph: GvdGraph,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    if start not in graph.nodes or goal not in graph.nodes:
        return []
    if start == goal:
        return [start]

    dist: dict[tuple[int, int], float] = {start: 0.0}
    prev: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    heap: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
    visited: set[tuple[int, int]] = set()

    while heap:
        d, node = heapq.heappop(heap)
        if node in visited:
            continue
        visited.add(node)
        if node == goal:
            break
        for nxt, w in graph.edges.get(node, []):
            nd = d + w
            if nd < dist.get(nxt, float("inf")):
                dist[nxt] = nd
                prev[nxt] = node
                heapq.heappush(heap, (nd, nxt))

    if goal not in prev and goal != start:
        return []
    path: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = goal
    while cur is not None:
        path.append(cur)
        cur = prev.get(cur)
    path.reverse()
    return path


def _simplify_grid_path(path: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(path) <= 2:
        return path
    out = [path[0]]
    for i in range(1, len(path) - 1):
        z0, x0 = out[-1]
        z1, x1 = path[i]
        z2, x2 = path[i + 1]
        # Keep bends / direction changes.
        if (z1 - z0, x1 - x0) != (z2 - z1, x2 - x1):
            out.append(path[i])
    out.append(path[-1])
    return out


def plan_gvd_path_cells(
    occ: OccupancyGrid,
    *,
    start_gz: int,
    start_gx: int,
    goal_gz: int,
    goal_gx: int,
    gvd_mask: np.ndarray | None = None,
    simplify: bool = True,
    inflate_m: float = 0.5,
) -> list[tuple[int, int]]:
    graph = build_gvd_graph(occ, gvd_mask=gvd_mask, inflate_m=inflate_m)
    start = graph.nearest_node(start_gz, start_gx)
    goal = graph.nearest_node(goal_gz, goal_gx)
    if start is None or goal is None:
        return []
    path = _dijkstra(graph, start, goal)
    if simplify and path:
        path = _simplify_grid_path(path)
    return path


def plan_gvd_path_world(
    occ: OccupancyGrid,
    pose: PoseXZYaw,
    goal_x: float,
    goal_z: float,
    *,
    gvd_mask: np.ndarray | None = None,
    simplify: bool = True,
    inflate_m: float = 0.5,
    allow_direct_fallback: bool = False,
) -> list[tuple[float, float]]:
    """Plan on GVD and return world waypoints ``[(x, z), ...]`` in start_baselink.

    If start/goal lie on disconnected GVD components (or no skeleton), returns ``[]``
    unless ``allow_direct_fallback=True`` (legacy straight-line). Callers must treat
    empty as unreachable — do not silently navigate.
    """
    sgx, sgz = occ.world_to_grid(pose.x, pose.z)
    ggx, ggz = occ.world_to_grid(goal_x, goal_z)
    cells = plan_gvd_path_cells(
        occ,
        start_gz=sgz,
        start_gx=sgx,
        goal_gz=ggz,
        goal_gx=ggx,
        gvd_mask=gvd_mask,
        simplify=simplify,
        inflate_m=inflate_m,
    )
    if not cells:
        if allow_direct_fallback:
            return [(goal_x, goal_z)]
        return []

    waypoints = [occ.grid_to_world(gx, gz) for gz, gx in cells]
    # Drop the first node if it is already under the robot — follower should
    # chase the next GVD node / goal, not instantly "arrive".
    while waypoints and math.hypot(waypoints[0][0] - pose.x, waypoints[0][1] - pose.z) < 0.15:
        if len(waypoints) == 1:
            break
        waypoints.pop(0)

    # Always end at the true goal (frontier), not only its GVD snap.
    if math.hypot(waypoints[-1][0] - goal_x, waypoints[-1][1] - goal_z) > 0.05:
        waypoints.append((goal_x, goal_z))
    return waypoints


def gvd_goal_reachable(
    occ: OccupancyGrid,
    pose: PoseXZYaw,
    goal_x: float,
    goal_z: float,
    *,
    gvd_mask: np.ndarray | None = None,
    inflate_m: float = 0.5,
) -> dict[str, object]:
    """Check whether goal's nearest GVD node is in the same component as start."""
    graph = build_gvd_graph(occ, gvd_mask=gvd_mask, inflate_m=inflate_m)
    sgx, sgz = occ.world_to_grid(pose.x, pose.z)
    ggx, ggz = occ.world_to_grid(goal_x, goal_z)
    start = graph.nearest_node(sgz, sgx)
    goal = graph.nearest_node(ggz, ggx)
    if start is None or goal is None:
        return {
            "reachable": False,
            "reason": "no_gvd_near_start_or_goal",
            "start_node": start,
            "goal_node": goal,
        }
    dist = _dijkstra_distances(graph, start)
    reachable = goal in dist
    return {
        "reachable": reachable,
        "reason": "ok" if reachable else "disconnected_gvd_component",
        "start_node": start,
        "goal_node": goal,
        "path_cost_cells": None if not reachable else float(dist[goal]),
    }


def path_length_m(waypoints: Iterable[tuple[float, float]]) -> float:
    pts = list(waypoints)
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for (x0, z0), (x1, z1) in zip(pts[:-1], pts[1:]):
        total += math.hypot(x1 - x0, z1 - z0)
    return total
