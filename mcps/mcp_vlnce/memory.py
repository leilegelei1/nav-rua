"""Explicit keyframe memory for the VLN agent."""

from __future__ import annotations

from dataclasses import dataclass, field

from mcp_vlnce.pose import Pose2D


@dataclass
class Keyframe:
    index: int
    step: int
    pose: Pose2D
    rgb_jpeg: bytes
    note: str = ""


@dataclass
class KeyframeMemory:
    max_frames: int = 32
    frames: list[Keyframe] = field(default_factory=list)

    def clear(self) -> None:
        self.frames.clear()

    def __len__(self) -> int:
        return len(self.frames)

    def save(
        self,
        *,
        step: int,
        pose: Pose2D,
        rgb_jpeg: bytes,
        note: str = "",
    ) -> Keyframe:
        if len(self.frames) >= self.max_frames:
            raise RuntimeError(
                f"Keyframe memory full ({self.max_frames}). "
                "Keep keyframes sparse; do not save every step."
            )
        frame = Keyframe(
            index=len(self.frames),
            step=step,
            pose=pose,
            rgb_jpeg=rgb_jpeg,
            note=note or "",
        )
        self.frames.append(frame)
        return frame

    def recent(self, num_frames: int) -> list[Keyframe]:
        if num_frames <= 0:
            return []
        return self.frames[-num_frames:]
