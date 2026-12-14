"""World pose → start_baselink using scipy rotations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    z: float
    yaw_deg: float

    def as_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "z": self.z, "yaw_deg": self.yaw_deg}


@dataclass
class StartFrame:
    """World pose that defines the map frame (start_baselink / map系)."""

    position: np.ndarray
    rotation: Rotation

    @classmethod
    def from_world(cls, position: list[float], rotation_xyzw: list[float]) -> StartFrame:
        return cls(
            position=np.asarray(position, dtype=np.float64),
            rotation=Rotation.from_quat(rotation_xyzw),
        )

    def to_dict(self) -> dict:
        """Persist map-frame definition (world pose of map origin)."""
        q = self.rotation.as_quat()  # xyzw
        return {
            "position": [float(x) for x in self.position.tolist()],
            "rotation_xyzw": [float(x) for x in q.tolist()],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> StartFrame:
        if not isinstance(payload, dict):
            raise ValueError("start_frame payload must be a dict")
        pos = payload.get("position")
        quat = payload.get("rotation_xyzw") or payload.get("rotation")
        if pos is None or quat is None:
            raise ValueError("start_frame requires position and rotation_xyzw")
        return cls.from_world(
            [float(x) for x in pos],
            [float(x) for x in quat],
        )

    def relative_se3(
        self, position: list[float], rotation_xyzw: list[float]
    ) -> tuple[np.ndarray, Rotation]:
        """Return ``(p_map, R_map)`` of the pose in start_baselink / map frame."""
        p = np.asarray(position, dtype=np.float64)
        r = Rotation.from_quat(rotation_xyzw)
        # T_start^{-1} * T_curr
        p_rel = self.rotation.inv().apply(p - self.position)
        r_rel = self.rotation.inv() * r
        return p_rel, r_rel

    def relative(self, position: list[float], rotation_xyzw: list[float]) -> Pose2D:
        p_rel, r_rel = self.relative_se3(position, rotation_xyzw)
        forward = r_rel.apply([0.0, 0.0, -1.0])
        yaw = math.atan2(-forward[0], -forward[2])
        return Pose2D(
            x=float(p_rel[0]),
            y=float(p_rel[1]),
            z=float(p_rel[2]),
            yaw_deg=float(math.degrees(yaw)),
        )
