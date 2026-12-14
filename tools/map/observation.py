"""Decode VLNCE full_observation payloads into arrays + relative pose."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tools.map.types import CameraIntrinsics, PoseXZYaw

try:
    from mcp_vlnce.pose import StartFrame
except ImportError:  # pragma: no cover - allow standalone import path tweaks
    from mcps.mcp_vlnce.pose import StartFrame  # type: ignore


@dataclass
class FullObservation:
    episode_id: str
    steps: int
    done: bool
    position_world: list[float]
    rotation_xyzw: list[float]
    yaw_world: float
    rgb_jpeg: bytes
    depth: np.ndarray  # HxW float32 meters
    intrinsics: CameraIntrinsics
    pose_start: PoseXZYaw | None = None


def decode_rgb_jpeg(payload: dict[str, Any]) -> bytes:
    import base64

    raw = payload.get("rgb_base64")
    if not raw:
        raise RuntimeError("observation missing rgb_base64")
    return base64.b64decode(raw)


def decode_depth_float32(payload: dict[str, Any]) -> np.ndarray:
    """Decode metric depth as little-endian float32 HxW."""
    import base64

    raw = payload.get("depth_base64")
    if not raw:
        raise RuntimeError("observation missing depth_base64")
    width = int(payload["width"])
    height = int(payload["height"])
    buf = base64.b64decode(raw)
    expected = width * height * 4
    if len(buf) != expected:
        raise RuntimeError(
            f"depth bytes length {len(buf)} != expected {expected} for {height}x{width}"
        )
    depth = np.frombuffer(buf, dtype="<f4").reshape((height, width)).astype(np.float32)
    return depth


def parse_full_observation(
    payload: dict[str, Any],
    *,
    start_frame: StartFrame | None = None,
) -> FullObservation:
    intr = payload.get("camera_intrinsics") or {}
    if not intr:
        raise RuntimeError("full_observation missing camera_intrinsics")
    obs = FullObservation(
        episode_id=str(payload.get("episode_id", "")),
        steps=int(payload.get("steps", 0)),
        done=bool(payload.get("done", False)),
        position_world=[float(x) for x in payload["position"]],
        rotation_xyzw=[float(x) for x in payload["rotation"]],
        yaw_world=float(payload.get("yaw", 0.0)),
        rgb_jpeg=decode_rgb_jpeg(payload),
        depth=decode_depth_float32(payload),
        intrinsics=CameraIntrinsics.from_payload(intr),
    )
    if start_frame is not None:
        rel = start_frame.relative(obs.position_world, obs.rotation_xyzw)
        obs.pose_start = PoseXZYaw(
            x=rel.x, y=rel.y, z=rel.z, yaw_deg=rel.yaw_deg
        )
    return obs
