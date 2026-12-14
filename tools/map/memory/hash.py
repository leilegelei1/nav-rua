"""Spatial hashing over (x, y, z, yaw) — aligned with robot_memory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SpatialKey = tuple[int, int, int, int]


@dataclass(frozen=True)
class SpatialHasher:
    """
    Quantize pose into discrete bins.

    bins = (x // d, y // d, z // d, yaw_deg // yaw_bin).
    """

    distance_m: float = 2.0
    yaw_deg: float = 60.0

    def key_of(self, x: float, y: float, z: float, yaw_deg: float) -> SpatialKey:
        d = self.distance_m
        yaw_bin = self.yaw_deg
        x_bin = int(np.floor(x / d))
        y_bin = int(np.floor(y / d))
        z_bin = int(np.floor(z / d))
        yaw_bin_i = int(np.floor(yaw_deg / yaw_bin))
        return (x_bin, y_bin, z_bin, yaw_bin_i)

    @staticmethod
    def key_to_str(key: SpatialKey) -> str:
        return f"{key[0]},{key[1]},{key[2]},{key[3]}"

    @staticmethod
    def str_to_key(s: str) -> SpatialKey:
        parts = s.split(",")
        if len(parts) != 4:
            raise ValueError(f"invalid spatial key: {s!r}")
        return tuple(int(p) for p in parts)  # type: ignore[return-value]
