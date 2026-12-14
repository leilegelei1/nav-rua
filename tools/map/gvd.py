"""GVD skeleton + topological key nodes (endpoints / junctions)."""

from __future__ import annotations

import math

import numpy as np
from skimage.morphology import disk, binary_erosion, skeletonize

from tools.map.types import FREE, OccupancyGrid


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


def _inflate_cells(inflate_m: float, resolution: float) -> int:
    if inflate_m <= 0 or resolution <= 0:
        return 0
    return int(math.ceil(float(inflate_m) / float(resolution)))


def erode_free_for_clearance(
    free: np.ndarray,
    *,
    inflate_m: float,
    resolution: float,
) -> np.ndarray:
    """Erode free space by robot/obstacle inflation radius (meters)."""
    cells = _inflate_cells(inflate_m, resolution)
    if cells <= 0:
        return free.astype(bool)
    return binary_erosion(free.astype(bool), footprint=disk(cells))


def skeleton_degree_map(skel: np.ndarray) -> np.ndarray:
    """8-neighbor degree for each set pixel (0 elsewhere)."""
    sk = skel.astype(bool)
    deg = np.zeros(sk.shape, dtype=np.int8)
    for dz, dx in NEIGHBOR_8:
        shifted = np.zeros_like(sk, dtype=bool)
        z0, z1 = max(0, dz), sk.shape[0] + min(0, dz)
        x0, x1 = max(0, dx), sk.shape[1] + min(0, dx)
        shifted[z0:z1, x0:x1] = sk[z0 - dz : z1 - dz, x0 - dx : x1 - dx]
        deg = deg + shifted.astype(np.int8)
    deg = np.where(sk, deg, np.int8(0))
    return deg


def prune_skeleton_spurs(skel: np.ndarray, *, max_len_cells: int) -> np.ndarray:
    """
    Shorten / remove thin spurs by iteratively deleting current endpoints.

    ``max_len_cells`` iterations removes spurs shorter than that and trims
    longer branches by the same amount (keeps the medial structure).
    """
    out = skel.astype(bool).copy()
    n = max(0, int(max_len_cells))
    for _ in range(n):
        deg = skeleton_degree_map(out)
        endpoints = out & (deg == 1)
        if not np.any(endpoints):
            break
        out[endpoints] = False
    return out


def extract_gvd_key_nodes(skel: np.ndarray) -> np.ndarray:
    """
    Topological skeleton nodes: endpoints (deg==1) and junctions (deg>=3).

    These are the true graph vertices; chain pixels between them are edges.
    """
    sk = skel.astype(bool)
    if not np.any(sk):
        return np.zeros_like(sk, dtype=bool)
    deg = skeleton_degree_map(sk)
    nodes = sk & ((deg == 1) | (deg >= 3))
    # Degenerate tiny components (single pixel / digon): keep remaining pixels.
    if not np.any(nodes):
        return sk.copy()
    return nodes


def extract_gvd_mask(
    occ: OccupancyGrid,
    *,
    inflate_m: float = 0.5,
    spur_prune_m: float = 0.4,
) -> np.ndarray:
    """
    Boolean HxW mask of the GVD medial-axis **edge** pixels.

    Free space is eroded by ``inflate_m``, skeletonized, then short spurs of
    length ``spur_prune_m`` are pruned. Use :func:`extract_gvd_key_nodes` for
    the sparse graph vertices (endpoints / junctions).
    """
    free = occ.grid == FREE
    if not np.any(free):
        return np.zeros_like(occ.grid, dtype=bool)
    free_safe = erode_free_for_clearance(
        free, inflate_m=inflate_m, resolution=occ.resolution
    )
    if not np.any(free_safe):
        return np.zeros_like(occ.grid, dtype=bool)
    skel = skeletonize(free_safe).astype(bool)
    prune_cells = _inflate_cells(spur_prune_m, occ.resolution)
    if prune_cells > 0:
        skel = prune_skeleton_spurs(skel, max_len_cells=prune_cells)
    return skel


def gvd_indices(gvd_mask: np.ndarray) -> np.ndarray:
    """Return (N,2) array of (gz, gx) indices."""
    zs, xs = np.where(gvd_mask)
    if zs.size == 0:
        return np.zeros((0, 2), dtype=np.int32)
    return np.stack([zs, xs], axis=1).astype(np.int32)
