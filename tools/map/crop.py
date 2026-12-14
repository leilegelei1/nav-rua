"""Crop occupancy grid to known region + margin."""

from __future__ import annotations

import numpy as np

from tools.map.types import FREE, OCCUPIED, UNKNOWN, MapperConfig, OccupancyGrid


def crop_to_known(occ: OccupancyGrid, config: MapperConfig) -> OccupancyGrid:
    known = (occ.grid == FREE) | (occ.grid == OCCUPIED)
    if not np.any(known):
        # Keep a tiny empty map around origin.
        n = max(8, int(round(2.0 / occ.resolution)))
        half = 0.5 * n * occ.resolution
        return OccupancyGrid(
            grid=np.full((n, n), UNKNOWN, dtype=np.int8),
            log_odds=np.zeros((n, n), dtype=np.float32),
            origin_x=-half,
            origin_z=-half,
            resolution=occ.resolution,
        )

    zs, xs = np.where(known)
    margin = max(1, int(round(config.crop_margin_m / occ.resolution)))
    z0 = max(0, int(zs.min()) - margin)
    z1 = min(occ.height, int(zs.max()) + 1 + margin)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(occ.width, int(xs.max()) + 1 + margin)

    return OccupancyGrid(
        grid=occ.grid[z0:z1, x0:x1].copy(),
        log_odds=occ.log_odds[z0:z1, x0:x1].copy(),
        origin_x=occ.origin_x + x0 * occ.resolution,
        origin_z=occ.origin_z + z0 * occ.resolution,
        resolution=occ.resolution,
    )
