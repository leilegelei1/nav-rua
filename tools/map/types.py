"""Shared types for occupancy mapping."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

UNKNOWN = -1
FREE = 0
OCCUPIED = 1


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    hfov_deg: float = 90.0
    sensor_height: float = 1.25

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> CameraIntrinsics:
        return cls(
            width=int(payload["width"]),
            height=int(payload["height"]),
            fx=float(payload["fx"]),
            fy=float(payload["fy"]),
            cx=float(payload["cx"]),
            cy=float(payload["cy"]),
            hfov_deg=float(payload.get("hfov_deg", 90.0)),
            sensor_height=float(payload.get("sensor_height", 1.25)),
        )


@dataclass
class PoseXZYaw:
    """Planar pose in start_baselink (Habitat Y-up: x right, z forward-negative in agent frame)."""

    x: float
    y: float
    z: float
    yaw_deg: float

    def as_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "z": self.z, "yaw_deg": self.yaw_deg}


@dataclass
class Frontier:
    """GVD frontier goal: position + best-gain heading in start_baselink."""

    x: float
    z: float
    size: int
    gx: int
    gz: int
    # Heading that maximizes visible unknown within FOV (StartFrame/Habitat yaw).
    yaw_deg: float = 0.0
    # Visibility score at that heading (unknown cells with clear LOS in FOV).
    gain: float = 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "x": self.x,
            "z": self.z,
            "size": self.size,
            "gx": self.gx,
            "gz": self.gz,
            "yaw_deg": self.yaw_deg,
            "gain": self.gain,
        }


@dataclass
class OccupancyGrid:
    """
    2D occupancy in start_baselink.

    grid[row=gz, col=gx] with:
      world_x = origin_x + (gx + 0.5) * resolution
      world_z = origin_z + (gz + 0.5) * resolution
    """

    grid: np.ndarray  # int8 HxW, UNKNOWN/FREE/OCCUPIED
    log_odds: np.ndarray  # float32 HxW
    origin_x: float
    origin_z: float
    resolution: float

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    def world_to_grid(self, x: float, z: float) -> tuple[int, int]:
        gx = int(np.floor((x - self.origin_x) / self.resolution))
        gz = int(np.floor((z - self.origin_z) / self.resolution))
        return gx, gz

    def grid_to_world(self, gx: int, gz: int) -> tuple[float, float]:
        x = self.origin_x + (gx + 0.5) * self.resolution
        z = self.origin_z + (gz + 0.5) * self.resolution
        return x, z

    def in_bounds(self, gx: int, gz: int) -> bool:
        return 0 <= gx < self.width and 0 <= gz < self.height


@dataclass
class MapMeta:
    frame: str = "start_baselink"
    resolution: float = 0.05
    episode_id: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    frontiers: list[dict[str, Any]] = field(default_factory=list)
    notes: str = (
        "grid[gz,gx]; x = origin_x + (gx+0.5)*res; z = origin_z + (gz+0.5)*res"
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MapperConfig:
    resolution: float = 0.05
    depth_min: float = 0.1
    depth_max: float = 4.0
    # Local (agent-base) height band for obstacles (feet≈0).
    obstacle_above_ground_m: float = 0.2
    ground_y: float = 0.0
    # Ignore points above this local height (ceiling); None = no ceiling filter.
    height_max: float | None = 2.0
    # Alias of obstacle_above_ground_m (kept in sync in __post_init__).
    height_min: float = 0.2
    hit_log_odds: float = 0.85
    miss_log_odds: float = -0.40
    occ_threshold: float = 0.5
    free_threshold: float = -0.5
    log_odds_min: float = -5.0
    log_odds_max: float = 5.0
    initial_size_m: float = 10.0
    crop_margin_m: float = 1.0
    min_frontier_size: int = 1
    frontier_connectivity: int = 8
    # Gain / LOS: count unknowns out to this range when scoring a frontier.
    frontier_range_m: float = 5.0
    # Candidate must lie within this distance of UNKNOWN (near the frontier).
    frontier_proximity_m: float = 1.5
    # Greedy NMS: higher-gain frontier claims a disk; neighbors inside are dropped.
    frontier_nms_m: float = 2.0
    # Dilate known (free∪occ) into UNKNOWN by this radius before frontier extract;
    # only tiny unknown holes disappear (0.10 m ≈ 2 cells @ 5 cm).
    frontier_unknown_fill_m: float = 0.10
    # Utility: score = gain/(1+dist)^power * blend(forward_lobe).
    # Higher power → stronger preference for nearby frontiers (less backtracking).
    frontier_dist_power: float = 2.5
    # 0..1 blend of forward lobe 0.5*(1+cosΔyaw); 1 = ignore targets behind.
    frontier_heading_weight: float = 0.85
    # Horizontal FOV used to score the best frontier heading.
    frontier_fov_deg: float = 90.0
    # Yaw sample step when searching max-gain heading at a frontier node.
    frontier_yaw_step_deg: float = 15.0
    # Soft A* cost inflation (disk max-filter). Keep this for path clearance.
    robot_radius_m: float = 0.30
    # Frontier LOS inflation only. Keep << robot_radius_m so doorway-scale free
    # space can still see UNKNOWN; using 0.30 here previously stopped explore
    # with no_frontier while large unknown regions remained.
    frontier_los_radius_m: float = 0.15
    # Soft A* cell costs (all classes traversable; unknown/occ more expensive).
    astar_free_cost: float = 1.0
    astar_unknown_cost: float = 5.0
    astar_occupied_cost: float = 20.0
    # Obstacle inflation before GVD skeletonize (erode free by this radius).
    gvd_inflate_m: float = 0.1
    # Prune skeleton spurs shorter than this (meters) before extracting nodes.
    gvd_spur_prune_m: float = 0.4
    spatial_distance_m: float = 2.0
    spatial_yaw_deg: float = 60.0
    # Spatial-hash keyframe + async VLM enrichment via the in-repo vision client.
    enable_vlm_memory: bool = True
    jpeg_quality: int = 85
    # VLM FIFO (only VLM calls are async; keyframe SQLite insert is sync).
    vlm_fifo_capacity: int = 64
    vlm_fifo_interval_sec: float = 1.0
    # OpenAI-compatible VLM endpoint, filled at runtime from env or agent-server.
    # Empty host / model / api_key means mapping VLM stays unconfigured.
    vlm_host: str = ""
    vlm_model: str = ""
    vlm_api_key: str = ""
    vlm_provider: str = "openai"
    vlm_temperature: float = 0.2
    vlm_timeout_sec: float = 120.0
    vlm_think: bool = False
    # Depth pixel stride for occupancy fusion (larger = faster; 8 ≈ real-time).
    stride_u: int = 8
    stride_v: int = 8

    def __post_init__(self) -> None:
        self.obstacle_above_ground_m = float(self.obstacle_above_ground_m)
        self.height_min = float(self.height_min)
        # Keep aliases identical; prefer obstacle_above_ground_m as source of truth.
        if abs(self.height_min - self.obstacle_above_ground_m) > 1e-9:
            self.height_min = self.obstacle_above_ground_m
        if self.height_max is not None:
            self.height_max = float(self.height_max)
