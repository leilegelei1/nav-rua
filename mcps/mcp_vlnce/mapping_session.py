"""Session state for map / path-follow MCP tools inside mcp_vlnce."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any

from mcp_vlnce.client import VlnceClient, decode_depth_float32, decode_rgb_jpeg
from mcp_vlnce.explore_job import ExploreJobRunner
from mcp_vlnce.pose import StartFrame
from tools.map.explore_mapper import ExploreMapper
from tools.map.io import annotate_nav_pick_jpeg
from tools.map.service import MapService, default_map_root, sanitize_scene_id
from tools.map.types import Frontier, MapperConfig, PoseXZYaw
from tools.map.web_debug import MapDebugServer
from tools.path_follow import PathFollowConfig, PathFollower

logger = logging.getLogger(__name__)


def yaw_delta_deg(target_yaw_deg: float, current_yaw_deg: float) -> float:
    """Signed yaw error in (-180, 180], Habitat/start_baselink convention."""
    return (float(target_yaw_deg) - float(current_yaw_deg) + 180.0) % 360.0 - 180.0


def wrap_yaw_deg(yaw_deg: float) -> float:
    """Wrap a heading into (-180, 180]."""
    return (float(yaw_deg) + 180.0) % 360.0 - 180.0


_PANO_DEFAULT_YAW_OFFSET_DEG = {0: 0.0, 1: -90.0, 2: 180.0, 3: 90.0}


def _select_panoramic_view(
    payload: dict[str, Any], view_index: int
) -> dict[str, Any] | None:
    """Decode panoramic view ``view_index`` (0=front, 1=right, 2=back, 3=left).

    Returns ``None`` when the payload has no ``views`` and ``view_index == 0``
    (caller uses the default front RGB/depth). Raises ``ValueError`` when the
    requested view is unavailable.
    """
    idx = int(view_index)
    views = payload.get("views")
    if not views:
        if idx == 0:
            return None
        raise ValueError(
            f"panoramic views are not available in observation (view_index={idx})"
        )
    entries = [v for v in views if isinstance(v, dict)]
    match = next((v for v in entries if int(v.get("view_index", -1)) == idx), None)
    if match is None:
        valid = sorted(int(v.get("view_index", -1)) for v in entries)
        raise ValueError(
            f"view_index={idx} not found in panoramic views; valid indices: {valid}"
        )
    width = int(match.get("width") or payload.get("width") or 0)
    height = int(match.get("height") or payload.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError(
            f"panoramic view {idx} missing width/height in observation"
        )
    rgb_raw = match.get("rgb_base64")
    if not rgb_raw:
        raise ValueError(f"panoramic view {idx} missing rgb_base64")
    rgb_jpeg = base64.b64decode(rgb_raw)
    depth = decode_depth_float32({**match, "width": width, "height": height})
    yaw_offset = float(
        match.get("yaw_offset_deg", _PANO_DEFAULT_YAW_OFFSET_DEG.get(idx, 0.0))
    )
    return {
        "view_index": idx,
        "name": match.get("name"),
        "yaw_offset_deg": yaw_offset,
        "rgb_jpeg": rgb_jpeg,
        "depth": depth,
        "width": width,
        "height": height,
    }


def _truncate_waypoints_by_distance(
    start_x: float,
    start_z: float,
    waypoints: list[dict[str, Any]],
    max_distance_m: float,
) -> list[dict[str, Any]]:
    """Keep the prefix of a polyline within max_distance_m of the start."""
    limit = float(max_distance_m)
    if limit <= 0 or not waypoints:
        return waypoints
    out: list[dict[str, Any]] = []
    prev_x, prev_z = float(start_x), float(start_z)
    traveled = 0.0
    for wp in waypoints:
        wx, wz = float(wp["x"]), float(wp["z"])
        seg = math.hypot(wx - prev_x, wz - prev_z)
        if traveled + seg <= limit:
            out.append(wp)
            traveled += seg
            prev_x, prev_z = wx, wz
            continue
        remaining = limit - traveled
        if seg > 0.0:
            t = max(0.0, min(1.0, remaining / seg))
            point = dict(wp)
            point["x"] = prev_x + (wx - prev_x) * t
            point["z"] = prev_z + (wz - prev_z) * t
            out.append(point)
        break
    if not out:
        out.append(dict(waypoints[0]))
    return out


def instruction_turn_delta_deg(
    *,
    turn: str | None = None,
    degrees: float | None = None,
    relative_deg: float | None = None,
) -> float | None:
    """Signed turn for instruction left/right.

    Positive delta increases yaw and matches TURN_LEFT / instruction left.
    Negative delta decreases yaw and matches TURN_RIGHT / instruction right.
    """
    if turn is not None and str(turn).strip():
        name = str(turn).strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "left": "left",
            "l": "left",
            "turn_left": "left",
            "左转": "left",
            "right": "right",
            "r": "right",
            "turn_right": "right",
            "右转": "right",
            "around": "around",
            "back": "around",
            "turn_around": "around",
            "掉头": "around",
        }
        kind = aliases.get(name)
        if kind is None:
            raise ValueError("turn must be left, right, or around")
        mag = 180.0 if kind == "around" and degrees is None else (
            90.0 if degrees is None else abs(float(degrees))
        )
        if kind == "left":
            return mag
        if kind == "right":
            return -mag
        return mag
    if relative_deg is not None:
        return float(relative_deg)
    return None


def turn_label_from_delta(delta_deg: float, *, min_deg: float = 20.0) -> str:
    """Classify a signed yaw change: left increases yaw, right decreases yaw."""
    delta = float(delta_deg)
    if abs(delta) < float(min_deg):
        return "straight"
    if abs(delta) >= 150.0:
        return "around"
    return "left" if delta > 0.0 else "right"


def normalize_expected_turn(expected_turn: str | None) -> str | None:
    if expected_turn is None or not str(expected_turn).strip():
        return None
    name = str(expected_turn).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "left": "left",
        "l": "left",
        "turn_left": "left",
        "左转": "left",
        "right": "right",
        "r": "right",
        "turn_right": "right",
        "右转": "right",
        "around": "around",
        "back": "around",
        "turn_around": "around",
        "掉头": "around",
        "straight": "straight",
        "forward": "straight",
        "直行": "straight",
    }
    kind = aliases.get(name)
    if kind is None:
        raise ValueError("expected_turn must be left, right, around, or straight")
    return kind


def analyze_pose_trail_turns(
    pts: list[tuple[float, float, float]],
) -> dict[str, Any]:
    """Summarize left/right turns from a map-frame pose trail."""
    n = len(pts)
    events: list[dict[str, Any]] = []
    if n >= 2:
        i = 1
        while i < n:
            step = yaw_delta_deg(pts[i][2], pts[i - 1][2])
            if abs(step) < 8.0:
                i += 1
                continue
            start = i - 1
            acc = 0.0
            j = i
            while j < n:
                dj = yaw_delta_deg(pts[j][2], pts[j - 1][2])
                if abs(dj) < 8.0 and abs(acc) >= 20.0:
                    break
                if acc != 0.0 and dj * acc < 0.0 and abs(dj) >= 8.0:
                    break
                acc += dj
                j += 1
            if abs(acc) >= 20.0:
                end = min(j, n) - 1
                events.append(
                    {
                        "turn": turn_label_from_delta(acc),
                        "delta_deg": round(acc, 1),
                        "from_yaw_deg": round(pts[start][2], 1),
                        "to_yaw_deg": round(pts[end][2], 1),
                        "from_i": start,
                        "to_i": end,
                        "x": round(pts[end][0], 3),
                        "z": round(pts[end][1], 3),
                    }
                )
            i = max(j, i + 1)

    path_turns: list[dict[str, Any]] = []
    move_idx = [0]
    for i in range(1, n):
        dx = pts[i][0] - pts[move_idx[-1]][0]
        dz = pts[i][1] - pts[move_idx[-1]][1]
        if dx * dx + dz * dz >= 0.18 ** 2:
            move_idx.append(i)
    for k in range(2, len(move_idx)):
        i0, i1, i2 = move_idx[k - 2], move_idx[k - 1], move_idx[k]
        ax, az = pts[i1][0] - pts[i0][0], pts[i1][1] - pts[i0][1]
        bx, bz = pts[i2][0] - pts[i1][0], pts[i2][1] - pts[i1][1]
        na = (ax * ax + az * az) ** 0.5
        nb = (bx * bx + bz * bz) ** 0.5
        if na < 1e-6 or nb < 1e-6:
            continue
        # cross < 0 → left in this frame; cross > 0 → right.
        cross = (ax * bz - az * bx) / (na * nb)
        if abs(cross) < 0.25:
            continue
        path_turns.append(
            {
                "turn": "left" if cross < 0.0 else "right",
                "cross": round(cross, 3),
                "at_i": i1,
                "x": round(pts[i1][0], 3),
                "z": round(pts[i1][1], 3),
            }
        )

    recent_delta = 0.0
    if n >= 2:
        lookback = pts[max(0, n - 12)][2]
        recent_delta = yaw_delta_deg(pts[-1][2], lookback)
    last_turn = events[-1] if events else None
    last_path_turn = path_turns[-1] if path_turns else None
    recent_turn = (
        last_turn["turn"]
        if last_turn is not None
        else turn_label_from_delta(recent_delta)
    )
    return {
        "left_right_rule": (
            "instruction left / TURN_LEFT increases yaw_deg; "
            "instruction right / TURN_RIGHT decreases yaw_deg"
        ),
        "recent_yaw_delta_deg": round(recent_delta, 1),
        "recent_turn": recent_turn,
        "last_turn": last_turn,
        "turn_events": events[-12:],
        "last_path_turn": last_path_turn,
        "path_turns": path_turns[-12:],
        "heading_now_deg": None if n == 0 else round(pts[-1][2], 1),
        "heading_start_deg": None if n == 0 else round(pts[0][2], 1),
    }


def match_expected_turn(
    analysis: dict[str, Any],
    expected_turn: str | None,
) -> dict[str, Any] | None:
    expected = normalize_expected_turn(expected_turn)
    if expected is None:
        return None
    observed = str(analysis.get("recent_turn") or "straight")
    last = analysis.get("last_turn") or {}
    if expected == "around":
        matches = observed == "around" or abs(float(last.get("delta_deg") or 0.0)) >= 150.0
    elif expected == "straight":
        matches = observed in {"straight", "none"}
    else:
        matches = observed == expected
    return {
        "expected": expected,
        "observed": observed,
        "matches": bool(matches),
        "reason": (
            f"latest turn is {observed}; instruction expected {expected}. "
            "left means yaw increased, right means yaw decreased."
        ),
    }


def scan_view_side(delta_from_start_deg: float) -> str:
    """Label a scan heading relative to the heading when the scan began.

    Scan turns left, so a positive delta is further left of that start heading.
    """
    delta = float(delta_from_start_deg)
    if abs(delta) <= 20.0:
        return "ahead"
    if abs(delta) >= 150.0:
        return "behind"
    return "left" if delta > 0.0 else "right"


def scan_turns_between_views(views: int, *, turn_deg: float = 15.0) -> int:
    """Discrete turns between scan headings so ``views`` cover about 360°."""
    n = max(1, int(views))
    step = max(1.0, float(turn_deg))
    return max(1, int(round((360.0 / n) / step)))


def frontier_near_skipped(
    x: float,
    z: float,
    skipped_xy: list[tuple[float, float]],
    *,
    radius_m: float = 0.75,
) -> bool:
    """True if ``(x, z)`` is within ``radius_m`` of a previously skipped frontier."""
    r2 = float(radius_m) ** 2
    for sx, sz in skipped_xy:
        dx = float(x) - float(sx)
        dz = float(z) - float(sz)
        if dx * dx + dz * dz <= r2:
            return True
    return False


def _build_ground_diagnosis(
    u_in: float,
    v_in: float,
    u_px: float,
    v_px: float,
    depth_m: float | None,
    ground: dict[str, Any],
) -> dict[str, Any]:
    """Explain what a failed navigate_to_image_point ground check hit."""
    point_y = (
        round(float(ground.get("point_y")), 3)
        if ground.get("point_y") is not None
        else None
    )
    rel_y = (
        round(float(ground.get("rel_y")), 3)
        if ground.get("rel_y") is not None
        else None
    )
    y_for_checks = rel_y if rel_y is not None else point_y
    occ_label = ground.get("occ_label")
    depth_val = round(float(depth_m), 3) if depth_m is not None else None
    norm_uv = [round(float(u_in), 1), round(float(v_in), 1)]
    pixel_uv = [round(float(u_px), 1), round(float(v_px), 1)]
    v_ratio = float(v_in) / 1000.0

    issues: list[str] = []
    if y_for_checks is not None and y_for_checks > 0.35:
        issues.append("hit_vertical_surface")
    if y_for_checks is not None and y_for_checks < -1.50:
        issues.append("below_floor")
    if occ_label == "occupied":
        issues.append("hit_occupied_cell")
    if v_ratio < 0.28:
        issues.append("too_high_in_image")

    looks_like_default_guess = (
        round(float(u_in)) % 50 == 0 and round(float(v_in)) % 50 == 0
    )

    hit_parts: list[str] = []
    if "hit_vertical_surface" in issues:
        hit_parts.append("a vertical surface (wall/furniture) instead of floor")
    if "below_floor" in issues:
        hit_parts.append("a surface below the floor plane")
    if "hit_occupied_cell" in issues:
        hit_parts.append("an occupied map cell (wall/obstacle)")
    if "too_high_in_image" in issues:
        hit_parts.append("a pixel too high in the image for floor")
    hit_txt = " and ".join(hit_parts) if hit_parts else "a non-traversable point"

    hint = (
        f"The failed click at norm_uv={norm_uv} hit {hit_txt} "
        f"(point_y={point_y}, rel_y={rel_y}, occ_label={occ_label}, "
        f"depth_m={depth_val})."
    )
    if looks_like_default_guess:
        hint += (
            " This looks like a rounded multiple-of-50 default guess near center — "
            "do not guess rounded multiples of 50; visually inspect the image and "
            "pick a different open-floor (u,v) clearly away from the failed pixel."
        )
    else:
        hint += (
            " Visually inspect the image and pick a different open-floor (u,v) "
            "clearly away from the failed pixel."
        )
    if "hit_vertical_surface" in issues or "hit_occupied_cell" in issues:
        hint += (
            " If near stairs, railings, newel posts, or a tight doorway threshold, "
            "prefer short discrete TURN_LEFT/TURN_RIGHT + MOVE_FORWARD (2-3 steps) "
            "to clear it instead of repeatedly clicking nearby pixels."
        )

    return {
        "norm_uv": norm_uv,
        "pixel_uv": pixel_uv,
        "depth_m": depth_val,
        "point_y": point_y,
        "rel_y": rel_y,
        "occ_label": occ_label,
        "issues": issues,
        "looks_like_default_guess": looks_like_default_guess,
        "hint": hint,
    }


def _env_vlm_overrides() -> dict[str, str]:
    """Optional process env defaults for mapping VLM (overridden by configure_vlm)."""
    out: dict[str, str] = {}
    host = (
        os.environ.get("NAV_ROBOT_VLM_HOST")
        or os.environ.get("NAV_ROBOT_PROVIDER_URL")
        or ""
    ).strip()
    model = (
        os.environ.get("NAV_ROBOT_VLM_MODEL")
        or os.environ.get("NAV_ROBOT_MODEL")
        or ""
    ).strip()
    api_key = (
        os.environ.get("NAV_ROBOT_VLM_API_KEY")
        or os.environ.get("NAV_ROBOT_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    if host:
        out["vlm_host"] = host
    if model:
        out["vlm_model"] = model
    if api_key:
        out["vlm_api_key"] = api_key
    return out


_FOLLOW_FAILURE_STOPS = frozenset(
    {"forward_blocked", "no_progress", "turn_stuck", "max_actions", "no_pose"}
)

_FOLLOW_STOP_FALLBACKS = {
    "forward_blocked": (
        "Path blocked ahead — re-ground on a nearer/different open-floor point "
        "or use short discrete MOVE_FORWARD / TURN_* moves."
    ),
    "no_progress": (
        "Follower made no progress — re-ground on a nearer open-floor waypoint "
        "or use short discrete MOVE_FORWARD / TURN_* moves."
    ),
    "turn_stuck": (
        "Follower got stuck turning in place — re-ground on open floor straight "
        "ahead or adjust heading with TURN_*."
    ),
    "max_actions": (
        "Action budget hit before arrival — re-ground on a nearer open-floor point "
        "or use short discrete MOVE_FORWARD / TURN_* moves."
    ),
    "no_pose": (
        "Lost robot pose while following — re-ground or use short discrete "
        "MOVE_FORWARD / TURN_* moves."
    ),
}


def _follow_close_arrival(
    follow_out: dict[str, Any],
    stopped: str,
    close_arrival_m: float = 0.55,
) -> bool:
    """True when a follower stop is within close-arrival tolerance of the goal."""
    if stopped not in {"no_progress", "forward_blocked"}:
        return False
    dist = follow_out.get("dist_to_goal_m")
    if isinstance(dist, bool) or not isinstance(dist, (int, float)):
        return False
    return math.isfinite(dist) and dist <= close_arrival_m


def _follow_stopped_failure(
    follow_out: dict[str, Any],
    stopped: str | None = None,
    *,
    close_arrival_m: float = 0.55,
) -> tuple[str, str] | None:
    """Return ``(error, fallback)`` when path following did not reach the goal."""
    if stopped is None:
        stopped = str(follow_out.get("stopped_reason") or "")
    if _follow_close_arrival(follow_out, stopped, close_arrival_m):
        return None
    if stopped not in _FOLLOW_FAILURE_STOPS and follow_out.get("success"):
        return None
    error = stopped or str(follow_out.get("error") or "follow_failed")
    fallback = _FOLLOW_STOP_FALLBACKS.get(
        stopped,
        f"Follow failed ({error}) — re-ground on a nearer open-floor point or "
        "use short discrete MOVE_FORWARD / TURN_* moves.",
    )
    return error, fallback


class MappingSession:
    """Process-local mapper / map service / path follower state."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.mapper: ExploreMapper | None = None
        self.map_service: MapService | None = None
        self.follower: PathFollower | None = None
        self.scene_id: str | None = None
        self.map_root: Path = default_map_root()
        self.following = False
        self._origin: StartFrame | None = None
        self.debug: MapDebugServer | None = None
        self.explore_job = ExploreJobRunner()
        # World xz of frontiers skipped during stepwise object-search exploration.
        self._frontier_skip_xy: list[tuple[float, float]] = []
        # Last nav overlay for map debug (pose / goal / planned path).
        self._debug_pose: PoseXZYaw | None = None
        self._debug_goal: tuple[float, float] | None = None
        self._debug_path: list[tuple[float, float]] | None = None
        self._debug_target: Frontier | None = None
        # Episode pose trail in map/start_baselink: (x, z, yaw_deg).
        self._pose_trail: list[tuple[float, float, float]] = []
        # Suppress pose-trail writes during 360° scan rotation sweeps.
        self._suppress_pose_trail: bool = False
        self._trail_episode_id: str | None = None
        self._trail_scene_key: str | None = None
        self._trail_steps: int | None = None
        # Mapping VLM endpoint overrides (agent-server / MCP / env).
        self._vlm_overrides: dict[str, str] = _env_vlm_overrides()
        # Server-level switch: False hard-disables VLM keyframe enrichment.
        self._vlm_memory_allowed: bool = True
        # VLN planning failures: after consecutive misses, enter local escape mode.
        self.consecutive_plan_failures = 0
        self.local_mode = False

    def configure_root(self, map_root: str | Path | None = None) -> Path:
        root = default_map_root() if map_root is None else Path(map_root).expanduser()
        self.map_root = root
        return self.map_root

    def configure_vlm(
        self,
        *,
        model: str | None = None,
        host: str | None = None,
        api_key: str | None = None,
        provider_url: str | None = None,
    ) -> dict[str, Any]:
        """Override ExploreMapper VLM endpoint for subsequent start_mapping calls."""
        with self._lock:
            resolved_host = (host or provider_url or "").strip()
            resolved_model = (model or "").strip()
            resolved_key = (api_key or "").strip()
            if resolved_host:
                self._vlm_overrides["vlm_host"] = resolved_host
            if resolved_model:
                self._vlm_overrides["vlm_model"] = resolved_model
            if resolved_key:
                self._vlm_overrides["vlm_api_key"] = resolved_key
            return self.vlm_config()

    def configure_vlm_memory_allowed(self, allowed: bool) -> dict[str, Any]:
        """Server-level allow/deny for async VLM keyframe enrichment."""
        with self._lock:
            self._vlm_memory_allowed = bool(allowed)
            return {
                "success": True,
                "vlm_memory_allowed": self._vlm_memory_allowed,
                "hint": (
                    "VLM keyframe enrichment enabled"
                    if self._vlm_memory_allowed
                    else "VLM keyframe enrichment hard-disabled for this MCP process"
                ),
            }

    def vlm_config(self) -> dict[str, Any]:
        """Effective mapping-VLM settings (defaults + overrides; key redacted)."""
        cfg = self._build_mapper_config()
        key = (cfg.vlm_api_key or "").strip()
        return {
            "success": True,
            "vlm_host": cfg.vlm_host,
            "vlm_model": cfg.vlm_model,
            "vlm_provider": cfg.vlm_provider,
            "vlm_memory_allowed": bool(self._vlm_memory_allowed),
            "enable_vlm_memory": bool(cfg.enable_vlm_memory),
            "vlm_api_key_set": bool(key),
            "vlm_api_key_tail": key[-4:] if len(key) >= 4 else ("****" if key else ""),
            "overrides": {
                k: ("***" if k == "vlm_api_key" else v)
                for k, v in self._vlm_overrides.items()
            },
        }

    def _build_mapper_config(
        self, *, enable_vlm_memory: bool | None = None
    ) -> MapperConfig:
        config = MapperConfig()
        if not self._vlm_memory_allowed:
            config.enable_vlm_memory = False
        elif enable_vlm_memory is not None:
            config.enable_vlm_memory = bool(enable_vlm_memory)
        for key, value in self._vlm_overrides.items():
            if value and hasattr(config, key):
                setattr(config, key, value)
        # Re-apply hard disable after overrides (overrides must not re-enable).
        if not self._vlm_memory_allowed:
            config.enable_vlm_memory = False
        return config

    def start_debug(self, *, host: str = "127.0.0.1", port: int = 8768) -> str | None:
        if port <= 0:
            return None
        if self.debug is None:
            self.debug = MapDebugServer(
                host=host,
                port=port,
                on_configure_vlm=self.configure_vlm,
                get_vlm_config=self.vlm_config,
            )
            self.debug.start()
        return self.debug.url

    def stop_debug(self) -> None:
        if self.debug is not None:
            self.debug.close()
            self.debug = None

    def clear_pose_trail(self) -> None:
        """Drop the map history trail and stale navigation overlays."""
        self._pose_trail = []
        self.set_nav_overlay(clear=True)

    def sync_pose_trail_episode(self, payload: dict[str, Any] | None) -> bool:
        """Clear the history trail when the simulator starts a new episode.

        A new episode_id, a different scene, or a step counter that moved
        backwards (same episode reset) all start a fresh trail.
        """
        if not isinstance(payload, dict):
            return False
        episode_id = str(payload.get("episode_id") or "")
        scene = str(payload.get("map_scene_id") or payload.get("scene_id") or "")
        try:
            steps = int(payload.get("steps", 0) or 0)
        except (TypeError, ValueError):
            steps = 0

        changed = False
        if (
            self._trail_episode_id is not None
            and episode_id
            and episode_id != self._trail_episode_id
        ):
            changed = True
        if (
            self._trail_scene_key is not None
            and scene
            and scene != self._trail_scene_key
        ):
            changed = True
        if self._trail_steps is not None and steps < self._trail_steps:
            changed = True
        if changed:
            self.clear_pose_trail()

        if episode_id:
            self._trail_episode_id = episode_id
        if scene:
            self._trail_scene_key = scene
        self._trail_steps = steps
        return changed

    def record_pose_trail(self, pose: PoseXZYaw | None) -> None:
        """Append a map-frame pose when the robot moved or turned enough."""
        if getattr(self, "_suppress_pose_trail", False):
            return
        if pose is None:
            return
        x, z, yaw = float(pose.x), float(pose.z), float(pose.yaw_deg)
        if self._pose_trail:
            lx, lz, lyaw = self._pose_trail[-1]
            moved = (x - lx) ** 2 + (z - lz) ** 2 >= 0.05 ** 2
            turned = abs(yaw_delta_deg(yaw, lyaw)) >= 8.0
            if not moved and not turned:
                self._pose_trail[-1] = (x, z, yaw)
                return
        self._pose_trail.append((x, z, yaw))
        if len(self._pose_trail) > 5000:
            self._pose_trail = self._pose_trail[-4000:]

    def pose_trail_xy(self) -> list[tuple[float, float]]:
        return [(x, z) for x, z, _ in self._pose_trail]

    def pose_trail_summary(
        self,
        *,
        recent: int = 12,
        sample: int = 24,
    ) -> dict[str, Any]:
        """Compact history for the agent: length, samples, loop hint."""
        pts = list(self._pose_trail)
        n = len(pts)
        length_m = 0.0
        for i in range(1, n):
            dx = pts[i][0] - pts[i - 1][0]
            dz = pts[i][1] - pts[i - 1][1]
            length_m += (dx * dx + dz * dz) ** 0.5

        def _pt(i: int) -> dict[str, float | int]:
            x, z, yaw = pts[i]
            return {
                "i": i,
                "x": round(x, 3),
                "z": round(z, 3),
                "yaw_deg": round(yaw, 1),
            }

        sampled: list[dict[str, float | int]] = []
        if n:
            k = max(1, min(int(sample), n))
            if k == 1:
                sampled = [_pt(0)]
            else:
                idxs = sorted({int(round(j * (n - 1) / (k - 1))) for j in range(k)})
                sampled = [_pt(i) for i in idxs]

        recent_n = max(0, int(recent))
        recent_pts = [_pt(i) for i in range(max(0, n - recent_n), n)]

        near_previous = False
        revisit_index = None
        if n > 8:
            cx, cz, _ = pts[-1]
            for i, (x, z, _) in enumerate(pts[:-8]):
                if (x - cx) ** 2 + (z - cz) ** 2 <= 0.45 ** 2:
                    near_previous = True
                    revisit_index = i
                    break

        turns = analyze_pose_trail_turns(pts)
        return {
            "count": n,
            "length_m": round(length_m, 2),
            "start": None if not pts else _pt(0),
            "current": None if not pts else _pt(n - 1),
            "recent": recent_pts,
            "sampled": sampled,
            "near_previous_visit": near_previous,
            "revisit_index": revisit_index,
            **turns,
            "hint": (
                "Use this trajectory to judge left vs right. "
                "left / TURN_LEFT increases yaw_deg; right / TURN_RIGHT decreases yaw_deg. "
                "Call get_pose_history(expected_turn='left'|'right') and check "
                "instruction_match.matches before treating a turn subgoal as done."
            ),
        }

    def observation_motion_check(self) -> dict[str, Any]:
        """Facts + prompt so the observing VLM can judge the latest movement."""
        summary = self.pose_trail_summary(recent=8, sample=8)
        pts = list(self._pose_trail)
        travel = 0.0
        if len(pts) >= 2:
            window = pts[max(0, len(pts) - 8) :]
            for i in range(1, len(window)):
                dx = window[i][0] - window[i - 1][0]
                dz = window[i][1] - window[i - 1][1]
                travel += (dx * dx + dz * dz) ** 0.5
        return {
            "required": True,
            "prompt": (
                "Before the next action, analyze whether the latest movement is "
                "correct for the current instruction subgoal. Use the RGB image "
                "and the occupancy map history trail: blue is earlier, red is later. "
                "State motion=correct|wrong|blocked|unclear with short evidence. "
                "Wrong means the trail went opposite the instructed left/right, "
                "looped back, entered the wrong room, or left the current subgoal "
                "path. Correct the motion before continuing when it is wrong or blocked."
            ),
            "recent_travel_m": round(travel, 2),
            "recent_turn": summary.get("recent_turn"),
            "recent_yaw_delta_deg": summary.get("recent_yaw_delta_deg"),
            "last_turn": summary.get("last_turn"),
            "near_previous_visit": summary.get("near_previous_visit"),
            "length_m": summary.get("length_m"),
            "count": summary.get("count"),
            "heading_now_deg": summary.get("heading_now_deg"),
            "left_right_rule": summary.get("left_right_rule"),
            "trail_legend": "blue=earlier, red=later",
        }

    def get_pose_history(
        self,
        *,
        recent: int = 20,
        sample: int = 80,
        expected_turn: str | None = None,
    ) -> dict[str, Any]:
        summary = self.pose_trail_summary(recent=recent, sample=sample)
        try:
            match = match_expected_turn(summary, expected_turn)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        out = {
            "success": True,
            "scene_id": self.scene_id,
            "frame": "start_baselink",
            **summary,
        }
        if match is not None:
            out["instruction_match"] = match
        return out

    def set_nav_overlay(
        self,
        *,
        pose: PoseXZYaw | None = None,
        goal: tuple[float, float] | None = None,
        path: list[tuple[float, float]] | None = None,
        target: Frontier | None = None,
        clear: bool = False,
    ) -> None:
        """Update cached nav overlays drawn on the map debug image."""
        if clear:
            self._debug_pose = None
            self._debug_goal = None
            self._debug_path = None
            self._debug_target = None
            return
        if pose is not None:
            self._debug_pose = pose
        if goal is not None:
            self._debug_goal = (float(goal[0]), float(goal[1]))
        if path is not None:
            self._debug_path = [(float(x), float(z)) for x, z in path]
        if target is not None:
            self._debug_target = target

    def _debug_draw_state(
        self,
        *,
        pose: PoseXZYaw | None = None,
        goal: tuple[float, float] | None = None,
        path: list[tuple[float, float]] | None = None,
        target: Frontier | None = None,
    ) -> tuple[
        PoseXZYaw | None,
        tuple[float, float] | None,
        list[tuple[float, float]] | None,
        Frontier | None,
    ]:
        """Resolve pose / nav overlays used by the occupancy debug image."""
        if pose is not None or goal is not None or path is not None or target is not None:
            self.set_nav_overlay(pose=pose, goal=goal, path=path, target=target)
        # Live mapper pose is source of truth for the robot marker.
        # Stale `_debug_pose` from an earlier follow must not freeze the icon
        # after later discrete execute_action / execute_actions steps.
        if pose is not None:
            draw_pose = pose
        elif self.mapper is not None and self.mapper._last_pose is not None:  # noqa: SLF001
            draw_pose = self.mapper._last_pose  # noqa: SLF001
            self._debug_pose = draw_pose
        else:
            draw_pose = self._debug_pose
        self.record_pose_trail(draw_pose)
        return draw_pose, self._debug_goal, self._debug_path, self._debug_target

    def render_debug_occ_png(
        self,
        *,
        title: str | None = None,
        pose: PoseXZYaw | None = None,
        goal: tuple[float, float] | None = None,
        path: list[tuple[float, float]] | None = None,
        target: Frontier | None = None,
        scale: int | None = None,
    ) -> bytes | None:
        """Render the same occupancy debug PNG shown on MapDebugServer ``/occ.png``."""
        import io

        from tools.map.io import render_grid_debug

        draw_pose, draw_goal, draw_path, draw_target = self._debug_draw_state(
            pose=pose, goal=goal, path=path, target=target
        )
        viz_scale = (
            int(scale)
            if scale is not None
            else (int(self.debug.viz_scale) if self.debug is not None else 4)
        )
        try:
            if self.mapper is not None and self.mapper.occ is not None:
                img = render_grid_debug(
                    self.mapper.occ,
                    gvd_mask=self.mapper._gvd_mask,  # noqa: SLF001
                    gvd_nodes=self.mapper._gvd_nodes,  # noqa: SLF001
                    frontiers=self.mapper.get_frontiers(),
                    pose=draw_pose,
                    goal=draw_goal,
                    path=draw_path,
                    history=self.pose_trail_xy(),
                    target=draw_target,
                    scale=viz_scale,
                    title=title or f"online scene={self.scene_id}",
                )
            elif self.map_service is not None:
                img = render_grid_debug(
                    self.map_service.occ,
                    gvd_mask=self.map_service.gvd_mask,
                    gvd_nodes=self.map_service.gvd_nodes,
                    pose=draw_pose,
                    goal=draw_goal,
                    path=draw_path,
                    history=self.pose_trail_xy(),
                    target=draw_target,
                    scale=viz_scale,
                    title=title or f"loaded scene={self.scene_id}",
                )
            else:
                return None
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception:  # noqa: BLE001
            logger.exception("render_debug_occ_png failed")
            return None

    def publish_debug(
        self,
        *,
        rgb_jpeg: bytes | None = None,
        title: str | None = None,
        pose: PoseXZYaw | None = None,
        goal: tuple[float, float] | None = None,
        path: list[tuple[float, float]] | None = None,
        target: Frontier | None = None,
    ) -> None:
        """Push current map (+ optional RGB / nav overlays) to the debug UI."""
        pose_for_trail = pose
        if pose_for_trail is None and self.mapper is not None:
            pose_for_trail = self.mapper._last_pose  # noqa: SLF001
        if pose_for_trail is None:
            pose_for_trail = self._debug_pose
        self.record_pose_trail(pose_for_trail)
        if self.debug is None:
            return
        try:
            draw_pose, draw_goal, draw_path, draw_target = self._debug_draw_state(
                pose=pose, goal=goal, path=path, target=target
            )
            if self.mapper is not None and self.mapper.occ is not None:
                self.debug.publish(
                    rgb_jpeg=rgb_jpeg,
                    occ=self.mapper.occ,
                    gvd_mask=self.mapper._gvd_mask,  # noqa: SLF001
                    gvd_nodes=self.mapper._gvd_nodes,  # noqa: SLF001
                    frontiers=self.mapper.get_frontiers(),
                    pose=draw_pose,
                    goal=draw_goal,
                    path=draw_path,
                    history=self.pose_trail_xy(),
                    target=draw_target,
                    title=title or f"online scene={self.scene_id}",
                )
                return
            if self.map_service is not None:
                self.debug.publish(
                    rgb_jpeg=rgb_jpeg,
                    occ=self.map_service.occ,
                    gvd_mask=self.map_service.gvd_mask,
                    gvd_nodes=self.map_service.gvd_nodes,
                    pose=draw_pose,
                    goal=draw_goal,
                    path=draw_path,
                    history=self.pose_trail_xy(),
                    target=draw_target,
                    title=title or f"loaded scene={self.scene_id}",
                )
        except Exception:  # noqa: BLE001
            logger.exception("publish_debug failed")

    def publish_nav_pick(
        self,
        rgb_jpeg: bytes,
        u: float,
        v: float,
        *,
        ok: bool = True,
        label: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Publish RGB with the grounded navigation pixel for the lab UI."""
        if self.debug is None:
            return
        try:
            annotated = annotate_nav_pick_jpeg(
                rgb_jpeg, float(u), float(v), ok=ok, label=label
            )
            payload = {
                "u": float(u),
                "v": float(v),
                "ok": bool(ok),
                "label": label,
            }
            if meta:
                payload.update(meta)
            self.debug.publish_nav_pick(annotated, meta=payload)
        except Exception:  # noqa: BLE001
            logger.exception("publish_nav_pick failed")

    def reset(self) -> None:
        if self.explore_job.busy:
            self.explore_job.request_cancel()
        with self._lock:
            if self.mapper is not None:
                try:
                    self.mapper.close()
                except Exception:  # noqa: BLE001
                    logger.exception("mapper.close failed during reset")
            self.mapper = None
            self.map_service = None
            self.follower = None
            self.scene_id = None
            self.following = False
            self._origin = None
            self._frontier_skip_xy = []
            self._pose_trail = []
            self._trail_episode_id = None
            self._trail_scene_key = None
            self._trail_steps = None
            self.consecutive_plan_failures = 0
            self.local_mode = False
            self.set_nav_overlay(clear=True)

    def _require_not_following(self) -> None:
        """Block concurrent /step owners (path follow). Explore job may call mapper APIs."""
        if self.following:
            raise RuntimeError("path follow in progress; wait for follow_path to finish")

    def _require_agent_idle(self) -> None:
        """Block agent-facing tools while the background explore job owns the robot."""
        if self.explore_job.busy:
            raise RuntimeError(
                "autonomous mapping job running; poll get_autonomous_mapping_status"
            )
        self._require_not_following()

    def _sync_origin_from_payload(self, payload: dict[str, Any]) -> StartFrame:
        episode_id = str(payload.get("episode_id", ""))
        self.sync_pose_trail_episode(payload)
        if self._origin is None:
            self._origin = StartFrame.from_world(payload["position"], payload["rotation"])
            return self._origin
        # Episode change: drop mapping state tied to previous start frame.
        if self.mapper is not None and self.mapper.episode_id not in (None, episode_id):
            self.reset()
            self.sync_pose_trail_episode(payload)
            self._origin = StartFrame.from_world(payload["position"], payload["rotation"])
        return self._origin

    def pose_from_payload(self, payload: dict[str, Any]) -> PoseXZYaw:
        origin = self._sync_origin_from_payload(payload)
        return origin.relative(payload["position"], payload["rotation"])

    def current_pose(self, client: VlnceClient) -> PoseXZYaw:
        if self.mapper is not None and self.mapper._last_pose is not None:  # noqa: SLF001
            return self.mapper._last_pose  # noqa: SLF001
        payload = client.observation()
        return self.pose_from_payload(payload)

    def map_status(self, scene_id: str | None = None) -> dict[str, Any]:
        raw = (scene_id or self.scene_id or "").strip()
        if not raw:
            return {
                "success": True,
                "scene_id": None,
                "map_root": str(self.map_root),
                "db_path": None,
                "exists": False,
                "loaded_scene_id": self.scene_id,
                "mapping_active": self.mapper is not None,
                "summary": None,
                "hint": "pass scene_id to check a specific scene map",
            }
        sid = sanitize_scene_id(raw)
        db = MapService.scene_db_path(self.map_root, sid)
        exists = MapService.exists(self.map_root, sid)
        summary = None
        if exists:
            try:
                svc = MapService.open_scene(sid, map_root=self.map_root)
                summary = svc.summary()
            except Exception as exc:  # noqa: BLE001
                summary = {"success": False, "error": str(exc)}
        return {
            "success": True,
            "scene_id": sid,
            "map_root": str(self.map_root),
            "db_path": str(db),
            "exists": exists,
            "loaded_scene_id": self.scene_id,
            "mapping_active": self.mapper is not None,
            "summary": summary,
        }

    def load_map(self, scene_id: str) -> dict[str, Any]:
        with self._lock:
            sid = sanitize_scene_id(scene_id)
            if not MapService.exists(self.map_root, sid):
                return {
                    "success": False,
                    "error": f"no map for scene_id={sid}",
                    "db_path": str(MapService.scene_db_path(self.map_root, sid)),
                }
            self.map_service = MapService.open_scene(sid, map_root=self.map_root)
            self.scene_id = sid
            self.clear_pose_trail()
            summary = self.map_service.summary()
            self.publish_debug(title=f"loaded scene={sid}")
            return summary

    def start_mapping(
        self,
        client: VlnceClient,
        scene_id: str,
        *,
        clear_memory: bool = True,
        enable_vlm_memory: bool | None = None,
        resume: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_not_following()
            sid = sanitize_scene_id(scene_id)
            map_dir = MapService.scene_dir(self.map_root, sid)
            map_dir.mkdir(parents=True, exist_ok=True)
            if self.mapper is not None:
                self.mapper.close()
            # A new mapping session starts a new map frame; keep the previous
            # episode trail from being drawn onto it.
            self.clear_pose_trail()
            config = self._build_mapper_config(enable_vlm_memory=enable_vlm_memory)
            self.mapper = ExploreMapper(client=client, map_dir=map_dir, config=config)
            self.scene_id = sid
            self.map_service = None
            self._frontier_skip_xy = []
            summary = self.mapper.start_mapping(
                clear_memory=clear_memory and not resume,
                resume=bool(resume),
            )
            # Session pose origin follows the **map** StartFrame (not episode spawn).
            if self.mapper.start_frame is not None:
                self._origin = self.mapper.start_frame
            else:
                payload = client.observation()
                self._origin = StartFrame.from_world(
                    payload["position"], payload["rotation"]
                )
            try:
                rgb = decode_rgb_jpeg(client.observation())
            except Exception:  # noqa: BLE001
                rgb = None
            mode = "resume" if summary.get("resumed") else "new"
            self.publish_debug(rgb_jpeg=rgb, title=f"mapping {mode} scene={sid}")
            return {
                "success": True,
                "scene_id": sid,
                "map_dir": str(map_dir),
                "db_path": str(map_dir / "map_memory.db"),
                **summary,
            }

    def ensure_mapping(
        self,
        client: VlnceClient,
        scene_id: str,
        *,
        force_new: bool = False,
        enable_vlm_memory: bool | None = None,
    ) -> dict[str, Any]:
        """Open online mapper: resume existing scene map, else create.

        Map frame stays fixed via persisted ``start_frame``. Subsequent
        ``execute_action`` / ``follow_path`` / ``navigate_to_image_point``
        keep fusing observations into the same grid.
        """
        sid = sanitize_scene_id(str(scene_id))
        exists = MapService.exists(self.map_root, sid)
        if exists and not force_new:
            out = self.start_mapping(
                client,
                sid,
                clear_memory=False,
                enable_vlm_memory=enable_vlm_memory,
                resume=True,
            )
            out["status"] = "resumed" if out.get("resumed") else "created"
            if not out.get("resumed"):
                # Old maps without start_frame meta: started a new frame in same DB.
                out["warning"] = (
                    "existing map lacked start_frame; created a fresh map frame "
                    "(re-run explore to rebuild a resumable map)"
                )
            return out
        out = self.start_mapping(
            client,
            sid,
            clear_memory=True,
            enable_vlm_memory=enable_vlm_memory,
            resume=False,
        )
        out["status"] = "created"
        return out

    def maybe_update_online_map(self, *, refresh_topology: bool = False) -> None:
        """Best-effort fuse current RGB-D while an online mapper is active."""
        if self.mapper is None or self.explore_job.busy or self.following:
            return
        try:
            self.mapper.update_from_observation(
                integrate=True,
                refresh_topology=refresh_topology,
                save_keyframe=None,
                update_control_pose=True,
            )
            self.publish_debug(
                pose=self.mapper._last_pose,  # noqa: SLF001
                title=f"live update scene={self.scene_id}",
            )
        except Exception:  # noqa: BLE001
            logger.exception("maybe_update_online_map failed")

    def local_mode_status(self) -> dict[str, Any]:
        return {
            "local_mode": bool(self.local_mode),
            "consecutive_plan_failures": int(self.consecutive_plan_failures),
        }

    def note_discrete_motion(self) -> None:
        """Discrete actions are the local-mode escape; planning may resume after them."""
        if self.local_mode:
            self.local_mode = False
            self.consecutive_plan_failures = 0

    def _record_plan_success(self) -> None:
        self.consecutive_plan_failures = 0
        self.local_mode = False

    def _local_recovery_fields(self, client: VlnceClient | None) -> dict[str, Any]:
        from mcp_vlnce import local_waypoints
        from tools.map.observation import parse_full_observation

        choices: list[dict[str, Any]] = []
        actions = list(local_waypoints.escape_actions([]))
        if client is not None:
            try:
                payload = client.full_observation()
                start = None if self.mapper is None else self.mapper.start_frame
                obs = parse_full_observation(payload, start_frame=start)
                choices = [] if obs.done else local_waypoints.propose(obs)
                actions = (
                    local_waypoints.escape_actions(choices)
                    if choices
                    else local_waypoints.depth_open_side_actions(obs.depth)
                )
            except Exception:  # noqa: BLE001
                logger.exception("local recovery observation failed")
        return {
            "local_mode": True,
            "consecutive_plan_failures": int(self.consecutive_plan_failures),
            "candidates": choices,
            "suggested_actions": actions,
            "fallback": (
                "Planning failed consecutively. Enter local mode and escape with discrete actions: "
                "call execute_actions with suggested_actions, or TURN toward open floor then MOVE_FORWARD. "
                "Do not retry navigate_to_image_point / plan_to_pose / follow_path until that motion finishes."
            ),
        }

    def _record_plan_failure(
        self,
        client: VlnceClient | None,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        from mcp_vlnce.local_waypoints import LOCAL_MODE_AFTER_FAILURES

        self.consecutive_plan_failures += 1
        result["consecutive_plan_failures"] = int(self.consecutive_plan_failures)
        result["local_mode"] = False
        if self.consecutive_plan_failures >= LOCAL_MODE_AFTER_FAILURES:
            self.local_mode = True
            result.update(self._local_recovery_fields(client))
        return result

    def local_mode_block(self, client: VlnceClient | None, *, tool: str) -> dict[str, Any] | None:
        """Refuse another global plan while local escape mode is active."""
        if not self.local_mode:
            return None
        out = {
            "success": False,
            "error": "local_mode",
            "blocked_tool": tool,
            "reachable": False,
        }
        out.update(self._local_recovery_fields(client))
        return out

    def observe_local_waypoints(self, client: VlnceClient) -> dict[str, Any]:
        """Numbered nearby floor patches plus discrete escape actions. Does not move."""
        from mcp_vlnce import local_waypoints
        from tools.map.observation import parse_full_observation

        payload = client.full_observation()
        start = None if self.mapper is None else self.mapper.start_frame
        obs = parse_full_observation(payload, start_frame=start)
        choices = [] if obs.done else local_waypoints.propose(obs)
        actions = (
            local_waypoints.escape_actions(choices)
            if choices
            else local_waypoints.depth_open_side_actions(obs.depth)
        )
        return {
            "success": True,
            "frame_id": local_waypoints.frame_id(payload),
            "candidates": choices,
            "suggested_actions": actions,
            "annotated_jpeg": local_waypoints.annotate(obs.rgb_jpeg, choices),
            **self.local_mode_status(),
            "hint": (
                "Local floor patches are geometric options, not semantic labels. "
                "In local_mode, execute suggested_actions (or TURN toward open floor "
                "then MOVE_FORWARD) instead of planning again."
            ),
        }

    def navigate_to_image_point(
        self,
        client: VlnceClient,
        u: float,
        v: float,
        *,
        follow: bool = True,
        update_map: bool = True,
        max_actions: int = 500,
        max_distance_m: float | None = None,
        view_index: int = 0,
    ) -> dict[str, Any]:
        """Depth-unproject a current RGB pixel → soft A* plan → optional follow.

        Soft A* may traverse unknown/occupied at higher cost. If planning still
        fails, the agent should use discrete MOVE_FORWARD / TURN_*.
        """
        self._require_agent_idle()
        blocked = self.local_mode_block(client, tool="navigate_to_image_point")
        if blocked is not None:
            return blocked
        if self.mapper is None:
            return self._record_plan_failure(
                client,
                {
                    "success": False,
                    "error": "no online mapper; call ensure_mapping(scene_id) first",
                    "fallback": "execute_action MOVE_FORWARD / TURN_LEFT / TURN_RIGHT",
                },
            )

        # Always refresh occupancy + GVD before planning. Discrete steps often fuse
        # depth with refresh_topology=False, so the skeleton can be stale.
        topo: dict[str, Any] = {}
        try:
            if update_map:
                self.mapper.update_from_observation(
                    integrate=True,
                    refresh_topology=False,
                    save_keyframe=None,
                    update_control_pose=True,
                )
            topo = self.mapper.refresh_topology()
        except Exception as exc:  # noqa: BLE001
            logger.exception("pre-nav map/GVD refresh failed")
            return self._record_plan_failure(
                client,
                {
                    "success": False,
                    "error": f"pre-nav GVD refresh failed: {exc}",
                    "fallback": "use execute_action / execute_actions",
                },
            )

        payload = client.full_observation()
        from tools.map.observation import parse_full_observation
        from tools.map.geometry import (
            point3d_from_observation,
            resolve_image_uv,
            validate_ground_nav_point,
        )

        assert self.mapper.start_frame is not None
        obs = parse_full_observation(payload, start_frame=self.mapper.start_frame)
        if obs.pose_start is None:
            return self._record_plan_failure(
                client,
                {"success": False, "error": "failed to resolve pose in map frame"},
            )
        self.mapper._last_pose = obs.pose_start  # noqa: SLF001
        self.mapper._last_obs = obs  # noqa: SLF001

        try:
            view = _select_panoramic_view(payload, int(view_index))
        except ValueError as exc:
            return self._record_plan_failure(
                client,
                {
                    "success": False,
                    "error": str(exc),
                    "view_index": int(view_index),
                    "topology": topo,
                    "fallback": (
                        "use view_index=0 (front view) or call scan_in_place / "
                        "get_observation to refresh views"
                    ),
                },
            )
        if view is not None:
            rgb_jpeg = view["rgb_jpeg"]
            depth = view["depth"]
            img_w = int(view["width"])
            img_h = int(view["height"])
            view_pose = PoseXZYaw(
                x=obs.pose_start.x,
                y=obs.pose_start.y,
                z=obs.pose_start.z,
                yaw_deg=obs.pose_start.yaw_deg + float(view["yaw_offset_deg"]),
            )
            view_fields = {
                "view_index": view["view_index"],
                "view_name": view["name"],
                "view_yaw_offset_deg": float(view["yaw_offset_deg"]),
            }
            label_prefix = f"pick v{view['view_index']} "
        else:
            rgb_jpeg = obs.rgb_jpeg
            depth = obs.depth
            img_w = int(obs.intrinsics.width or obs.depth.shape[1])
            img_h = int(obs.intrinsics.height or obs.depth.shape[0])
            view_pose = obs.pose_start
            view_fields = {
                "view_index": 0,
                "view_name": None,
                "view_yaw_offset_deg": 0.0,
            }
            label_prefix = "pick "

        uv = resolve_image_uv(float(u), float(v), width=img_w, height=img_h)
        if not uv.get("success"):
            self.publish_nav_pick(
                rgb_jpeg,
                min(max(float(u) / 1000.0 * max(img_w - 1, 0), 0.0), float(img_w - 1)),
                min(max(float(v) / 1000.0 * max(img_h - 1, 0), 0.0), float(img_h - 1)),
                ok=False,
                label=f"{label_prefix}norm ({u},{v}) bad coords",
                meta={"stage": "uv", "error": uv.get("error")},
            )
            return self._record_plan_failure(
                client,
                {
                    **uv,
                    **view_fields,
                    "topology": topo,
                    "fallback": (
                        "pass VLM grounding (u,v) in [0,1000] only (not raw pixels); "
                        "click open floor on the subgoal path"
                    ),
                },
            )
        pu = float(uv["u"])
        pv = float(uv["v"])
        u_in = float(uv.get("u_in", u))
        v_in = float(uv.get("v_in", v))

        unproj = point3d_from_observation(
            depth=depth,
            intrinsics=obs.intrinsics,
            pose=view_pose,
            u=pu,
            v=pv,
        )
        unproj["coord_space"] = "norm1000"
        unproj["u_in"] = u_in
        unproj["v_in"] = v_in
        unproj["u_px"] = pu
        unproj["v_px"] = pv
        unproj["image_size"] = {"width": img_w, "height": img_h}
        unproj.update(view_fields)
        if not unproj.get("success"):
            self.publish_nav_pick(
                rgb_jpeg,
                pu,
                pv,
                ok=False,
                label=(
                    f"{label_prefix}norm({int(round(u_in))},{int(round(v_in))}) "
                    f"→ px({int(round(pu))},{int(round(pv))}) unproject fail"
                ),
                meta={"stage": "unproject", "error": unproj.get("error"), **uv},
            )
            return self._record_plan_failure(
                client,
                {
                    **unproj,
                    **view_fields,
                    "topology": topo,
                    "fallback": (
                        "pick another open-floor point in [0,1000] (not wall/furniture) "
                        "or use discrete MOVE_FORWARD / TURN_*"
                    ),
                },
            )

        point = unproj.get("point") or {}
        goal = unproj["nav_goal"]
        # Far clicks can land outside the current map canvas (OOB ≠ UNKNOWN).
        # Grow the grid first so soft A* can treat new cells as UNKNOWN.
        expand_info: dict[str, Any] = {}
        try:
            expand_info = self.mapper.ensure_covers_world(
                float(goal["x"]), float(goal["z"])
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("ensure_covers_world before nav ground-check failed")
            expand_info = {"expanded": False, "error": str(exc)}
        unproj["map_expand"] = expand_info
        ground = validate_ground_nav_point(
            point_y=float(point.get("y", 99.0)),
            goal_x=float(goal["x"]),
            goal_z=float(goal["z"]),
            occ=self.mapper.occ,
            image_v=pv,
            image_height=img_h,
            agent_y=float(obs.pose_start.y),
        )
        unproj["ground_check"] = ground
        if not ground.get("success"):
            self.publish_nav_pick(
                rgb_jpeg,
                pu,
                pv,
                ok=False,
                label=(
                    f"{label_prefix}norm({int(round(u_in))},{int(round(v_in))}) "
                    f"→ px({int(round(pu))},{int(round(pv))}) not floor"
                ),
                meta={
                    "stage": "ground",
                    "error": ground.get("error"),
                    "ground_check": ground,
                    "u_in": u_in,
                    "v_in": v_in,
                },
            )
            diag = _build_ground_diagnosis(
                u_in, v_in, pu, pv, unproj.get("depth_m"), ground
            )
            return self._record_plan_failure(
                client,
                {
                    "success": False,
                    "error": "pick_not_on_traversable_floor",
                    "message": ground.get("error"),
                    **view_fields,
                    "unprojection": unproj,
                    "ground_check": ground,
                    "ground_diagnosis": diag,
                    "topology": topo,
                    "reachable": False,
                    "fallback": diag["hint"],
                },
            )

        plan = self.plan_to_pose(
            float(goal["x"]),
            float(goal["z"]),
            client=client,
            start_x=float(obs.pose_start.x),
            start_z=float(obs.pose_start.z),
            start_yaw_deg=float(obs.pose_start.yaw_deg),
            record_outcome=False,
        )
        result: dict[str, Any] = {
            "success": bool(plan.get("success")),
            **view_fields,
            "unprojection": unproj,
            "plan": plan,
            "topology": topo,
            "scene_id": self.scene_id,
        }
        depth_m = unproj.get("depth_m")
        depth_txt = f"{float(depth_m):.2f}m" if depth_m is not None else "?"
        if not plan.get("success"):
            result["error"] = str(plan.get("error") or "plan_failed")
            result["reachable"] = False
            result["fallback"] = (
                "GVD plan failed (stairs / unknown / disconnected). "
                "Use execute_action / execute_actions (MOVE_FORWARD, TURN_*) instead."
            )
            self._record_plan_failure(client, result)
            self.publish_nav_pick(
                rgb_jpeg,
                pu,
                pv,
                ok=False,
                label=(
                    f"{label_prefix}norm({int(round(u_in))},{int(round(v_in))}) "
                    f"→ px({int(round(pu))},{int(round(pv))}) "
                    f"depth={depth_txt} unreachable"
                ),
                meta={
                    "stage": "plan",
                    "depth_m": depth_m,
                    "nav_goal": goal,
                    "error": plan.get("error"),
                    "ground_check": ground,
                    "u_in": u_in,
                    "v_in": v_in,
                },
            )
            return result

        result["reachable"] = True
        self.publish_nav_pick(
            rgb_jpeg,
            pu,
            pv,
            ok=True,
            label=(
                f"{label_prefix}norm({int(round(u_in))},{int(round(v_in))}) "
                f"→ px({int(round(pu))},{int(round(pv))}) "
                f"depth={depth_txt} → "
                f"({float(goal['x']):.2f},{float(goal['z']):.2f})"
            ),
            meta={
                "stage": "follow" if follow else "plan",
                "depth_m": depth_m,
                "nav_goal": goal,
                "waypoint_count": plan.get("count"),
                "ground_check": ground,
                "coord_space": "norm1000",
                "u_in": u_in,
                "v_in": v_in,
            },
        )
        if not follow:
            result["hint"] = "pass follow=true or call follow_path with plan.waypoints"
            self._record_plan_success()
            return result

        # Image-nav hops should travel, not spin: ignore tiny model budgets and
        # skip final in-place yaw align (path heading is enough mid-route).
        follow_budget = max(int(max_actions), 120)
        if follow_budget != int(max_actions):
            logger.info(
                "navigate_to_image_point: bump max_actions %s → %s",
                max_actions,
                follow_budget,
            )
        waypoints_to_follow = plan.get("waypoints") or []
        if max_distance_m is not None and float(max_distance_m) > 0 and plan.get("waypoints"):
            waypoints_to_follow = _truncate_waypoints_by_distance(
                float(obs.pose_start.x),
                float(obs.pose_start.z),
                plan.get("waypoints") or [],
                float(max_distance_m),
            )
            result["max_distance_m"] = float(max_distance_m)
            result["truncated_waypoints"] = len(waypoints_to_follow)
        follow_out = self.follow_path(
            client,
            waypoints_to_follow,
            goal_yaw_deg=None,
            update_map=update_map,
            max_actions=follow_budget,
            record_outcome=False,
        )
        result["follow"] = follow_out
        stopped = str(follow_out.get("stopped_reason") or "")
        failure = _follow_stopped_failure(follow_out, stopped)
        if failure is not None:
            result["success"] = False
            result["reachable"] = False
            result["error"], result["fallback"] = failure
            self._record_plan_failure(client, result)
        elif _follow_close_arrival(follow_out, stopped):
            result["success"] = True
            result["arrived_close"] = True
            result["reachable"] = True
            self._record_plan_success()
            result["consecutive_plan_failures"] = 0
            result["local_mode"] = False
        else:
            result["success"] = bool(follow_out.get("success"))
            self._record_plan_success()
            result["consecutive_plan_failures"] = 0
            result["local_mode"] = False
        return result

    def navigate_to_keyframe_point(
        self,
        client: VlnceClient,
        kf_id: int,
        u: float,
        v: float,
        *,
        follow: bool = True,
        update_map: bool = False,
        max_actions: int = 500,
    ) -> dict[str, Any]:
        """Unproject a norm1000 point on a saved keyframe → plan → optional follow."""
        self._require_agent_idle()
        blocked = self.local_mode_block(client, tool="navigate_to_keyframe_point")
        if blocked is not None:
            return blocked
        unproj = self.get_point3d_from_kf(int(kf_id), float(u), float(v))
        if not unproj.get("success"):
            return self._record_plan_failure(
                client,
                {
                    "success": False,
                    "error": str(unproj.get("error") or "keyframe_unproject_failed"),
                    "kf_id": int(kf_id),
                    "unprojection": unproj,
                    "reachable": False,
                    "fallback": "try another matching keyframe or adjust (u,v) in [0,1000]",
                },
            )
        goal = unproj["nav_goal"]
        plan = self.plan_to_pose(
            float(goal["x"]),
            float(goal["z"]),
            client=client,
            record_outcome=False,
        )
        result: dict[str, Any] = {
            "success": bool(plan.get("success")),
            "kf_id": int(kf_id),
            "unprojection": unproj,
            "plan": plan,
            "scene_id": self.scene_id,
        }
        if not plan.get("success"):
            result["error"] = str(plan.get("error") or "plan_failed")
            result["reachable"] = False
            result["fallback"] = (
                "keyframe plan failed (stairs / unknown / disconnected). "
                "Try another matching keyframe or use execute_action / execute_actions."
            )
            self._record_plan_failure(client, result)
            return result
        result["reachable"] = True
        if not follow:
            self._record_plan_success()
            return result
        follow_budget = max(int(max_actions), 120)
        follow_out = self.follow_path(
            client,
            plan.get("waypoints") or [],
            goal_yaw_deg=goal.get("yaw_deg"),
            update_map=bool(update_map),
            max_actions=follow_budget,
            record_outcome=False,
        )
        result["follow"] = follow_out
        stopped = str(follow_out.get("stopped_reason") or "")
        failure = _follow_stopped_failure(follow_out, stopped)
        if failure is not None:
            result["success"] = False
            result["reachable"] = False
            result["error"], result["fallback"] = failure
            self._record_plan_failure(client, result)
        elif _follow_close_arrival(follow_out, stopped):
            result["success"] = True
            result["arrived_close"] = True
            result["reachable"] = True
            self._record_plan_success()
            result["consecutive_plan_failures"] = 0
            result["local_mode"] = False
        else:
            result["success"] = bool(follow_out.get("success"))
            self._record_plan_success()
            result["consecutive_plan_failures"] = 0
            result["local_mode"] = False
        return result

    def update_map(
        self,
        *,
        integrate: bool = True,
        refresh_topology: bool = False,
        save_keyframe: bool | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            if self.mapper is None:
                raise RuntimeError("call start_mapping first")
            summary = self.mapper.update_from_observation(
                integrate=integrate,
                refresh_topology=refresh_topology,
                save_keyframe=save_keyframe,
                note=note,
            )
            self.publish_debug(title=f"update scene={self.scene_id}")
            return {"success": True, **summary}

    def get_frontiers(self, *, select_best: bool = False) -> dict[str, Any]:
        with self._lock:
            if self.mapper is None:
                raise RuntimeError("call start_mapping first")
            frontiers = [f.as_dict() for f in self.mapper.get_frontiers()]
            best = None
            if select_best:
                picked = self.mapper.select_frontier()
                best = None if picked is None else picked.as_dict()
            return {
                "success": True,
                "count": len(frontiers),
                "frontiers": frontiers,
                "best": best,
            }

    def plan_to_frontier(
        self,
        *,
        gx: int | None = None,
        gz: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.mapper is None:
                raise RuntimeError("call start_mapping first")
            target: Frontier | None = None
            if gx is not None and gz is not None:
                for fr in self.mapper.get_frontiers():
                    if int(fr.gx) == int(gx) and int(fr.gz) == int(gz):
                        target = fr
                        break
                if target is None:
                    return {
                        "success": False,
                        "error": f"frontier gx={gx} gz={gz} not found",
                        "waypoints": [],
                    }
            waypoints = self.mapper.plan_to_frontier(target)
            picked = target if target is not None else self.mapper.select_frontier()
            if not waypoints:
                return {
                    "success": False,
                    "reachable": False,
                    "error": "unreachable_on_gvd",
                    "message": (
                        "no GVD path to frontier "
                        "(disconnected component or empty skeleton)"
                    ),
                    "frontier": None if picked is None else picked.as_dict(),
                    "waypoints": [],
                    "count": 0,
                }
            pose = self.mapper._last_pose  # noqa: SLF001
            goal_xz = (
                None
                if picked is None
                else (float(picked.x), float(picked.z))
            )
            self.publish_debug(
                pose=pose,
                goal=goal_xz,
                path=list(waypoints),
                target=picked,
                title=f"plan frontier scene={self.scene_id}",
            )
            return {
                "success": True,
                "reachable": True,
                "frontier": None if picked is None else picked.as_dict(),
                "waypoints": [{"x": x, "z": z} for x, z in waypoints],
                "count": len(waypoints),
            }

    def plan_to_pose(
        self,
        goal_x: float,
        goal_z: float,
        *,
        start_x: float | None = None,
        start_y: float | None = None,
        start_z: float | None = None,
        start_yaw_deg: float | None = None,
        simplify: bool = True,
        client: VlnceClient | None = None,
        record_outcome: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if record_outcome:
                blocked = self.local_mode_block(client, tool="plan_to_pose")
                if blocked is not None:
                    return blocked
            start = None
            if None not in (start_x, start_z, start_yaw_deg):
                start = PoseXZYaw(
                    x=float(start_x),
                    y=float(0.0 if start_y is None else start_y),
                    z=float(start_z),
                    yaw_deg=float(start_yaw_deg),
                )
            elif client is not None:
                start = self.current_pose(client)

            if self.mapper is not None:
                if start is None:
                    start = self.mapper._last_pose  # noqa: SLF001
                waypoints = self.mapper.plan_to_pose(
                    float(goal_x), float(goal_z), start=start, simplify=simplify
                )
                source = "online_mapper"
            elif self.map_service is not None:
                if start is None:
                    raise RuntimeError("start pose required when using loaded map")
                waypoints = self.map_service.plan(
                    start, float(goal_x), float(goal_z), simplify=simplify
                )
                source = "map_service"
            else:
                raise RuntimeError("load_map or start_mapping first")
            if not waypoints:
                failed = {
                    "success": False,
                    "reachable": False,
                    "error": "unreachable",
                    "message": (
                        "no A* soft-cost path to goal "
                        "(start/goal out of map bounds or empty grid)"
                    ),
                    "source": source,
                    "goal": {"x": float(goal_x), "z": float(goal_z)},
                    "start": None if start is None else start.as_dict(),
                    "waypoints": [],
                    "count": 0,
                }
                if record_outcome:
                    return self._record_plan_failure(client, failed)
                return failed
            self.publish_debug(
                pose=start,
                goal=(float(goal_x), float(goal_z)),
                path=list(waypoints),
                title=f"plan path scene={self.scene_id} wp={len(waypoints)}",
            )
            if record_outcome:
                self._record_plan_success()
            return {
                "success": True,
                "reachable": True,
                "source": source,
                "goal": {"x": float(goal_x), "z": float(goal_z)},
                "start": None if start is None else start.as_dict(),
                "waypoints": [{"x": x, "z": z} for x, z in waypoints],
                "count": len(waypoints),
                "consecutive_plan_failures": 0 if record_outcome else int(self.consecutive_plan_failures),
                "local_mode": False if record_outcome else bool(self.local_mode),
            }

    def save_map(self) -> dict[str, Any]:
        with self._lock:
            if self.mapper is None:
                raise RuntimeError("call start_mapping first")
            out = self.mapper.save_map()
            db = out / "map_memory.db"
            # Keep a read-only service handle for POI queries after save.
            if db.is_file():
                self.map_service = MapService.open(db)
                self.map_service.scene_id = self.scene_id
            self.publish_debug(title=f"saved scene={self.scene_id}")
            return {
                "success": True,
                "out_dir": str(out),
                "db_path": str(db),
                "scene_id": self.scene_id,
                "keyframe_count": 0 if self.map_service is None else self.map_service.store.count(),
            }

    def close_mapping(self) -> dict[str, Any]:
        with self._lock:
            if self.mapper is not None:
                self.mapper.close()
            self.mapper = None
            return {"success": True, "scene_id": self.scene_id, "mapping_active": False}

    def _memory_store(self):
        if self.mapper is not None and self.mapper.store is not None:
            return self.mapper.store
        if self.map_service is not None:
            return self.map_service.store
        raise RuntimeError("load_map or start_mapping first")

    def list_all_kf_poi(
        self,
        *,
        query: str | None = None,
        only_vlm_done: bool = True,
        compact: bool = True,
        limit: int | None = 200,
    ) -> dict[str, Any]:
        store = self._memory_store()
        records = store.list_poi_index(
            query=query,
            only_vlm_done=only_vlm_done,
            compact=compact,
            limit=limit,
        )
        return {
            "success": True,
            "scene_id": self.scene_id,
            "query": query,
            "only_vlm_done": bool(only_vlm_done),
            "count": len(records),
            "records": records,
        }

    def search_kf_poi(
        self,
        query: str,
        *,
        only_vlm_done: bool = True,
        limit: int = 80,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Return the POI index for the agent to match. No substring filter."""
        q = (query or "").strip()
        if not q:
            return {
                "success": False,
                "error": "query is required (e.g. 电视 / tv)",
                "records": [],
                "count": 0,
                "total": 0,
            }
        store = self._memory_store()
        records = store.list_poi_index(
            query=None,
            only_vlm_done=only_vlm_done,
            compact=True,
            limit=None,
        )
        total = len(records)
        start = max(0, int(offset))
        page_size = max(1, min(int(limit), 200))
        page = records[start : start + page_size]
        slim = [
            {"id": int(row["id"]), "key_pois": list(row.get("key_pois") or [])}
            for row in page
        ]
        return {
            "success": True,
            "scene_id": self.scene_id,
            "query": q,
            "match_mode": "agent",
            "total": total,
            "offset": start,
            "count": len(slim),
            "has_more": start + len(slim) < total,
            "records": slim,
            "hint": (
                "records are the keyframe object index, not pre-matched hits. "
                "Choose kf ids whose key_pois mean the query, including synonyms. "
                "If has_more is true and nothing on this page matches, call again "
                "with a larger offset. Then get_kf_content for the chosen ids."
            ),
        }

    def get_kf_content(self, kf_ids: list[int]) -> dict[str, Any]:
        store = self._memory_store()
        records = store.get_contents(kf_ids)
        return {
            "success": True,
            "requested": [int(i) for i in kf_ids],
            "returned": len(records),
            "records": records,
        }

    def get_nearest_map_keyframes(
        self,
        client: VlnceClient,
        *,
        k: int = 4,
        include_rgb: bool = True,
    ) -> dict[str, Any]:
        """Nearest map keyframes to the current robot pose (for VLN recovery)."""
        store = self._memory_store()
        pose = self.current_pose(client)
        limit = max(1, min(int(k), 8))
        records = store.nearest_by_xz(
            float(pose.x),
            float(pose.z),
            k=limit,
            yaw_deg=float(pose.yaw_deg),
        )
        rgbs: list[bytes] = []
        if include_rgb:
            for item in records:
                try:
                    rgbs.append(self.get_kf_rgb_bytes(int(item["id"])))
                except Exception:  # noqa: BLE001
                    rgbs.append(b"")
                item["has_rgb"] = bool(rgbs[-1])
        return {
            "success": True,
            "scene_id": self.scene_id,
            "query_pose": pose.as_dict(),
            "k": limit,
            "count": len(records),
            "include_rgb": bool(include_rgb),
            "records": records,
            "image_order": [int(r["id"]) for r in records] if include_rgb else [],
            "hint": (
                "Use these nearby stored views when lost / cannot find the next "
                "landmark. Prefer plan_to_pose / navigate_to_image_point after "
                "inspecting RGB; do not treat VLM abstracts as ground truth."
            ),
            "_rgbs": rgbs,
        }

    def get_kf_rgb_bytes(self, kf_id: int) -> bytes:
        store = self._memory_store()
        rec = store.get_by_id(int(kf_id))
        if rec is None or not rec.image:
            raise KeyError(f"keyframe {kf_id} rgb not found")
        return bytes(rec.image)

    def get_point3d_from_kf(self, kf_id: int, u: float, v: float) -> dict[str, Any]:
        from tools.map.geometry import point3d_from_kf, resolve_image_uv

        store = self._memory_store()
        rec = None
        if self.map_service is not None:
            rec = self.map_service.get_keyframe(int(kf_id))
        if rec is None:
            rec = store.get_by_id(int(kf_id))
        if rec is None:
            return {
                "success": False,
                "error": f"keyframe {kf_id} not found",
                "kf_id": int(kf_id),
                "u_in": float(u),
                "v_in": float(v),
            }
        img_w = int(rec.width or 0)
        img_h = int(rec.height or 0)
        if img_w <= 0 or img_h <= 0:
            return {
                "success": False,
                "error": f"keyframe {kf_id} missing image size for norm1000→pixel",
                "kf_id": int(kf_id),
                "u_in": float(u),
                "v_in": float(v),
            }
        uv = resolve_image_uv(float(u), float(v), width=img_w, height=img_h)
        if not uv.get("success"):
            return {
                **uv,
                "success": False,
                "kf_id": int(kf_id),
                "fallback": "pass (u,v) in [0,1000] VLM grounding coords, not raw pixels",
            }
        out = point3d_from_kf(rec, float(uv["u"]), float(uv["v"]))
        out["coord_space"] = "norm1000"
        out["u_in"] = float(uv.get("u_in", u))
        out["v_in"] = float(uv.get("v_in", v))
        out["u_px"] = float(uv["u"])
        out["v_px"] = float(uv["v"])
        out["image_size"] = {"width": img_w, "height": img_h}
        return out

    def follow_path(
        self,
        client: VlnceClient,
        waypoints: list[dict[str, float]] | list[list[float]],
        *,
        goal_yaw_deg: float | None = None,
        stop_on_block: bool = True,
        update_map: bool = True,
        max_actions: int = 500,
        record_outcome: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_agent_idle()
            if record_outcome:
                blocked = self.local_mode_block(client, tool="follow_path")
                if blocked is not None:
                    return blocked
            cleaned: list[tuple[float, float]] = []
            for wp in waypoints:
                if isinstance(wp, dict):
                    cleaned.append((float(wp["x"]), float(wp["z"])))
                else:
                    cleaned.append((float(wp[0]), float(wp[1])))
            if not cleaned:
                return {"success": False, "error": "waypoints empty"}

            # VLN / navigate_to_image_point uses A* paths → enable lookahead.
            self.follower = PathFollower(
                client=client, config=PathFollowConfig.for_vln()
            )
            self.following = True
            goal_xz = cleaned[-1]
            self.set_nav_overlay(goal=goal_xz, path=list(cleaned))
            try:
                start_pose = (
                    self.mapper._last_pose  # noqa: SLF001
                    if self.mapper is not None and self.mapper._last_pose is not None  # noqa: SLF001
                    else self.pose_from_payload(client.observation())
                )
            except Exception:  # noqa: BLE001
                start_pose = None
            self.publish_debug(
                pose=start_pose,
                goal=goal_xz,
                path=list(cleaned),
                title=f"follow start scene={self.scene_id} wp={len(cleaned)}",
            )

            def get_pose() -> PoseXZYaw:
                if self.mapper is not None and self.mapper._last_pose is not None:  # noqa: SLF001
                    return self.mapper._last_pose  # noqa: SLF001
                return self.pose_from_payload(client.observation())

            def on_step(evt: dict[str, Any]) -> None:
                payload = evt.get("payload") or {}
                if self.mapper is not None:
                    self.mapper.sync_pose_from_step(payload)
                    if update_map:
                        self.mapper.update_from_observation(
                            integrate=True,
                            refresh_topology=False,
                            save_keyframe=None,
                            update_control_pose=True,
                        )
                    cur = self.mapper._last_pose  # noqa: SLF001
                else:
                    cur = self.pose_from_payload(payload)
                rem = []
                st = evt.get("state")
                if st is not None and hasattr(st, "remaining"):
                    rem = list(st.remaining())
                try:
                    rgb = decode_rgb_jpeg(payload)
                except Exception:  # noqa: BLE001
                    rgb = None
                self.publish_debug(
                    rgb_jpeg=rgb,
                    pose=cur,
                    goal=goal_xz,
                    path=rem if rem else list(cleaned),
                    title=f"follow scene={self.scene_id} rem={len(rem) if rem else len(cleaned)}",
                )

            try:
                result = self.follower.follow(
                    get_pose=get_pose,
                    waypoints=cleaned,
                    goal_yaw_deg=goal_yaw_deg,
                    on_step=on_step,
                    stop_on_block=stop_on_block,
                    max_actions=max_actions,
                )
            finally:
                self.following = False

            # Compact history for MCP responses.
            compact = dict(result)
            hist = compact.get("history") or []
            if len(hist) > 40:
                compact["history"] = hist[:10] + hist[-10:]
                compact["history_truncated"] = True
            rem = compact.get("remaining_waypoints") or []
            compact["remaining_waypoints"] = [{"x": x, "z": z} for x, z in rem]
            compact["success"] = True
            compact["scene_id"] = self.scene_id
            if record_outcome:
                stopped = str(compact.get("stopped_reason") or "")
                if stopped in {"forward_blocked", "no_progress", "turn_stuck"}:
                    compact["success"] = False
                    self._record_plan_failure(client, compact)
                else:
                    self._record_plan_success()
                    compact["consecutive_plan_failures"] = 0
                    compact["local_mode"] = False
            return compact

    def _step_turn(self, client: VlnceClient, action: str) -> dict[str, Any]:
        payload = client.step(actions=[action])
        if self.mapper is not None:
            self.mapper.sync_pose_from_step(payload)
            self.mapper.update_from_observation(
                integrate=True,
                refresh_topology=False,
                save_keyframe=None,
                update_control_pose=True,
            )
            try:
                rgb = decode_rgb_jpeg(payload)
            except Exception:  # noqa: BLE001
                rgb = None
            self.publish_debug(
                rgb_jpeg=rgb,
                pose=self.mapper._last_pose,  # noqa: SLF001
                title=f"turn scene={self.scene_id} {action}",
            )
        return payload

    def _capture_rgb_view(self, client: VlnceClient, *, note: str) -> dict[str, Any]:
        payload = client.observation()
        jpeg = decode_rgb_jpeg(payload)
        pose = None
        if self.mapper is not None:
            try:
                pose = self.mapper.sync_pose_from_step(payload)
            except Exception:  # noqa: BLE001
                pose = self.mapper._last_pose  # noqa: SLF001
            self.mapper.update_from_observation(
                integrate=True,
                refresh_topology=False,
                save_keyframe=None,
                note=note,
                update_control_pose=True,
            )
            pose = self.mapper._last_pose or pose  # noqa: SLF001
        else:
            pose = self.pose_from_payload(payload)
        self.publish_debug(rgb_jpeg=jpeg, pose=pose, title=note)
        return {
            "jpeg": jpeg,
            "pose": None if pose is None else pose.as_dict(),
            "yaw_deg": None if pose is None else float(pose.yaw_deg),
            "steps": payload.get("steps"),
            "done": bool(payload.get("done")),
        }

    def face_yaw(
        self,
        client: VlnceClient,
        yaw_deg: float | None = None,
        *,
        relative_deg: float | None = None,
        turn: str | None = None,
        degrees: float | None = None,
        max_turns: int = 24,
        yaw_tolerance_deg: float = 12.0,
    ) -> dict[str, Any]:
        """Turn in place to a map-frame yaw and return the resulting RGB view.

        Absolute ``yaw_deg`` is map-frame heading, the same frame as scan views
        and ``map_pose``. Instruction turns should use ``turn`` / ``relative_deg``
        so left increases yaw and right decreases yaw.
        """
        with self._lock:
            self._require_agent_idle()
            self.following = True
            try:
                start_pose = self.current_pose(client)
                yaw_before = float(start_pose.yaw_deg)
                relative = instruction_turn_delta_deg(
                    turn=turn, degrees=degrees, relative_deg=relative_deg
                )
                if relative is not None:
                    target_yaw = wrap_yaw_deg(yaw_before + float(relative))
                    mode = "relative"
                elif yaw_deg is not None:
                    target_yaw = float(yaw_deg)
                    mode = "absolute"
                else:
                    return {
                        "success": False,
                        "error": (
                            "face_yaw needs yaw_deg (map-frame heading), or "
                            "turn=left/right with degrees, or relative_deg "
                            "(positive=left, negative=right)"
                        ),
                        "_images": [],
                    }
                turns = 0
                budget = max(1, min(int(max_turns), 24))
                last_payload: dict[str, Any] | None = None
                while turns < budget:
                    pose = self.current_pose(client)
                    delta = yaw_delta_deg(float(target_yaw), float(pose.yaw_deg))
                    if abs(delta) < float(yaw_tolerance_deg):
                        break
                    action = "TURN_LEFT" if delta > 0 else "TURN_RIGHT"
                    last_payload = self._step_turn(client, action)
                    turns += 1
                    if last_payload.get("done"):
                        break
                view = self._capture_rgb_view(
                    client, note=f"face_yaw {float(target_yaw):.1f}"
                )
                pose = view.get("pose") or {}
                err = None
                yaw_after = pose.get("yaw_deg")
                if yaw_after is not None:
                    err = abs(yaw_delta_deg(float(target_yaw), float(yaw_after)))
                turned_delta = (
                    None
                    if yaw_after is None
                    else yaw_delta_deg(float(yaw_after), yaw_before)
                )
                if turned_delta is None or abs(turned_delta) < 1.0:
                    turned = "none"
                elif turned_delta > 0.0:
                    turned = "left"
                else:
                    turned = "right"
                return {
                    "success": True,
                    "mode": mode,
                    "target_yaw_deg": float(target_yaw),
                    "yaw_before_deg": yaw_before,
                    "relative_deg": relative,
                    "turn": None if turn is None else str(turn),
                    "turns": turns,
                    "turned": turned,
                    "turned_delta_deg": turned_delta,
                    "yaw_error_deg": err,
                    "aligned": err is not None and err < float(yaw_tolerance_deg) + 1e-6,
                    "pose": pose,
                    "pose_frame": "map_start_baselink",
                    "done": bool(view.get("done")),
                    "scene_id": self.scene_id,
                    "_images": [view["jpeg"]] if view.get("jpeg") else [],
                    "image_order": ["rgb"],
                    "hint": (
                        "Returned RGB is the current view after turning. "
                        "turned=left means yaw increased (TURN_LEFT); "
                        "turned=right means yaw decreased (TURN_RIGHT). "
                        "Ground the target on this image before navigate_to_image_point."
                    ),
                }
            finally:
                self.following = False

    def scan_in_place(
        self,
        client: VlnceClient,
        *,
        views: int = 4,
        restore_yaw: bool = False,
    ) -> dict[str, Any]:
        """Rotate in place, fuse the online map, and return RGB views for inspection.

        Default ``restore_yaw=False`` saves turning steps; call ``face_yaw`` to
        face a chosen view's yaw.
        """
        with self._lock:
            self._require_agent_idle()
            if self.mapper is None:
                return {
                    "success": False,
                    "error": "no online mapper; call ensure_mapping(scene_id) first",
                    "_images": [],
                }
            n_views = max(1, min(int(views), 8))
            turns_between = scan_turns_between_views(n_views)
            self.following = True
            images: list[bytes] = []
            view_meta: list[dict[str, Any]] = []
            actions = 0
            episode_done = False
            prev_suppress = getattr(self, "_suppress_pose_trail", False)
            try:
                start_pose = self.current_pose(client)
                start_yaw = float(start_pose.yaw_deg)
                if not prev_suppress:
                    self.record_pose_trail(start_pose)
                self._suppress_pose_trail = True
                for i in range(n_views):
                    if i > 0:
                        for _ in range(turns_between):
                            payload = self._step_turn(client, "TURN_LEFT")
                            actions += 1
                            if payload.get("done"):
                                episode_done = True
                                break
                        if episode_done:
                            break
                    captured = self._capture_rgb_view(
                        client, note=f"scan view={i} scene={self.scene_id}"
                    )
                    images.append(captured["jpeg"])
                    view_yaw = captured.get("yaw_deg")
                    delta_from_start = (
                        None
                        if view_yaw is None
                        else yaw_delta_deg(float(view_yaw), start_yaw)
                    )
                    view_meta.append(
                        {
                            "index": i,
                            "yaw_deg": view_yaw,
                            "delta_from_scan_start_deg": delta_from_start,
                            "side_from_scan_start": (
                                None
                                if delta_from_start is None
                                else scan_view_side(delta_from_start)
                            ),
                            "pose": captured.get("pose"),
                            "steps": captured.get("steps"),
                        }
                    )
                    if captured.get("done"):
                        episode_done = True
                        break
                if restore_yaw and not episode_done:
                    for _ in range(24):
                        pose = self.current_pose(client)
                        delta = yaw_delta_deg(start_yaw, float(pose.yaw_deg))
                        if abs(delta) < 12.0:
                            break
                        action = "TURN_LEFT" if delta > 0 else "TURN_RIGHT"
                        payload = self._step_turn(client, action)
                        actions += 1
                        if payload.get("done"):
                            episode_done = True
                            break
                try:
                    topo = self.mapper.refresh_topology()
                except Exception as exc:  # noqa: BLE001
                    logger.exception("scan_in_place topology refresh failed")
                    topo = {"ok": False, "error": str(exc)}
                frontiers = [f.as_dict() for f in self.mapper.get_frontiers()]
                return {
                    "success": True,
                    "scene_id": self.scene_id,
                    "views": view_meta,
                    "view_count": len(view_meta),
                    "actions": actions,
                    "restored_yaw": bool(restore_yaw) and not episode_done,
                    "start_yaw_deg": start_yaw,
                    "yaw_frame": "map_start_baselink",
                    "yaw_sign": (
                        "yaw_deg is map-frame heading. Positive delta / left "
                        "increases yaw (TURN_LEFT); right decreases yaw (TURN_RIGHT). "
                        "face_yaw(yaw_deg) must use this view yaw_deg, not "
                        "get_observation pose.yaw_deg."
                    ),
                    "frontiers": len(frontiers),
                    "topology": {
                        "frontiers": topo.get("frontiers"),
                        "ok": topo.get("ok", True),
                    },
                    "done": episode_done,
                    "paused_for_vlm": True,
                    "image_order": [f"scan_{v['index']}" for v in view_meta],
                    "grounding_coords": "norm1000",
                    "hint": (
                        "Images are scan RGB views in index order. Inspect each view "
                        "for the target. If found, call face_yaw with that view's "
                        "yaw_deg, then approach. If not found, continue exploration."
                    ),
                    "_images": images,
                }
            finally:
                self._suppress_pose_trail = prev_suppress
                self.following = False

    def _skip_frontier_xy(self, x: float, z: float) -> None:
        self._frontier_skip_xy.append((float(x), float(z)))
        if len(self._frontier_skip_xy) > 200:
            self._frontier_skip_xy = self._frontier_skip_xy[-200:]

    def _pick_search_frontier(
        self,
        *,
        gx: int | None = None,
        gz: int | None = None,
    ) -> Frontier | None:
        assert self.mapper is not None
        frontiers = [
            fr
            for fr in self.mapper.get_frontiers()
            if not frontier_near_skipped(fr.x, fr.z, self._frontier_skip_xy)
        ]
        if gx is not None and gz is not None:
            for fr in frontiers:
                if int(fr.gx) == int(gx) and int(fr.gz) == int(gz):
                    return fr
            return None
        pose = self.mapper._last_pose  # noqa: SLF001
        if pose is None:
            return frontiers[0] if frontiers else None
        from tools.map.frontier import select_frontier as pick_frontier

        cfg = self.mapper.config
        picked = pick_frontier(
            frontiers,
            pose,
            min_dist_m=0.45,
            dist_power=cfg.frontier_dist_power,
            heading_weight=cfg.frontier_heading_weight,
            occ=self.mapper.occ,
            gvd_mask=self.mapper._gvd_mask,  # noqa: SLF001
            inflate_m=cfg.gvd_inflate_m,
        )
        if picked is not None:
            return picked
        return pick_frontier(
            frontiers,
            pose,
            min_dist_m=0.0,
            dist_power=cfg.frontier_dist_power,
            heading_weight=cfg.frontier_heading_weight,
            occ=self.mapper.occ,
            gvd_mask=self.mapper._gvd_mask,  # noqa: SLF001
            inflate_m=cfg.gvd_inflate_m,
        )

    def _follow_gvd_waypoints(
        self,
        client: VlnceClient,
        waypoints: list[tuple[float, float]],
        *,
        goal_yaw_deg: float | None,
        max_actions: int,
        update_map: bool = True,
    ) -> dict[str, Any]:
        cleaned = [(float(x), float(z)) for x, z in waypoints]
        if not cleaned:
            return {"success": False, "error": "waypoints empty"}
        self.follower = PathFollower(client=client, config=PathFollowConfig.for_gvd())
        self.following = True
        goal_xz = cleaned[-1]
        self.set_nav_overlay(goal=goal_xz, path=list(cleaned))
        try:
            start_pose = (
                self.mapper._last_pose  # noqa: SLF001
                if self.mapper is not None and self.mapper._last_pose is not None  # noqa: SLF001
                else self.pose_from_payload(client.observation())
            )
        except Exception:  # noqa: BLE001
            start_pose = None
        self.publish_debug(
            pose=start_pose,
            goal=goal_xz,
            path=list(cleaned),
            title=f"explore-leg start scene={self.scene_id} wp={len(cleaned)}",
        )

        def get_pose() -> PoseXZYaw:
            if self.mapper is not None and self.mapper._last_pose is not None:  # noqa: SLF001
                return self.mapper._last_pose  # noqa: SLF001
            return self.pose_from_payload(client.observation())

        def on_step(evt: dict[str, Any]) -> None:
            payload = evt.get("payload") or {}
            if self.mapper is not None:
                self.mapper.sync_pose_from_step(payload)
                if update_map:
                    self.mapper.update_from_observation(
                        integrate=True,
                        refresh_topology=False,
                        save_keyframe=None,
                        update_control_pose=True,
                    )
                cur = self.mapper._last_pose  # noqa: SLF001
            else:
                cur = self.pose_from_payload(payload)
            rem = []
            st = evt.get("state")
            if st is not None and hasattr(st, "remaining"):
                rem = list(st.remaining())
            try:
                rgb = decode_rgb_jpeg(payload)
            except Exception:  # noqa: BLE001
                rgb = None
            self.publish_debug(
                rgb_jpeg=rgb,
                pose=cur,
                goal=goal_xz,
                path=rem if rem else list(cleaned),
                title=f"explore-leg scene={self.scene_id}",
            )

        try:
            result = self.follower.follow(
                get_pose=get_pose,
                waypoints=cleaned,
                goal_yaw_deg=goal_yaw_deg,
                on_step=on_step,
                stop_on_block=True,
                max_actions=max(1, int(max_actions)),
            )
        finally:
            self.following = False
        compact = dict(result)
        hist = compact.get("history") or []
        if len(hist) > 40:
            compact["history"] = hist[:10] + hist[-10:]
            compact["history_truncated"] = True
        rem = compact.get("remaining_waypoints") or []
        compact["remaining_waypoints"] = [{"x": x, "z": z} for x, z in rem]
        compact["success"] = True
        compact["scene_id"] = self.scene_id
        return compact

    def explore_next_frontier(
        self,
        client: VlnceClient,
        *,
        scan: bool = True,
        max_actions: int = 200,
        gx: int | None = None,
        gz: int | None = None,
        scan_views: int = 4,
    ) -> dict[str, Any]:
        """Move to one frontier, stop, optionally scan, and return RGB views.

        Does not continue to later frontiers. The agent inspects returned images
        and decides whether to approach a visible target or explore again.
        """
        with self._lock:
            self._require_agent_idle()
            if self.mapper is None:
                return {
                    "success": False,
                    "error": "no online mapper; call ensure_mapping(scene_id) first",
                    "_images": [],
                }
            try:
                self.mapper.update_from_observation(
                    integrate=True,
                    refresh_topology=True,
                    save_keyframe=None,
                    update_control_pose=True,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("explore_next_frontier map refresh failed")
                return {
                    "success": False,
                    "error": f"map refresh failed: {exc}",
                    "_images": [],
                }

            remaining = self.mapper.get_frontiers()
            target = self._pick_search_frontier(gx=gx, gz=gz)
            if target is None:
                reason = "no_frontier" if not remaining else "unreachable_or_skipped"
                return {
                    "success": True,
                    "arrived": False,
                    "paused_for_vlm": True,
                    "stop_reason": reason,
                    "frontiers": len(remaining),
                    "skipped": len(self._frontier_skip_xy),
                    "scene_id": self.scene_id,
                    "hint": (
                        "No selectable frontier. Scan once if not yet scanned, "
                        "or report the object was not found."
                    ),
                    "_images": [],
                }

            path = self.mapper.plan_to_frontier(target)
            if not path:
                self._skip_frontier_xy(target.x, target.z)
                return {
                    "success": False,
                    "arrived": False,
                    "reachable": False,
                    "paused_for_vlm": False,
                    "stop_reason": "unreachable_on_gvd",
                    "frontier": target.as_dict(),
                    "frontiers": len(remaining),
                    "scene_id": self.scene_id,
                    "hint": "This frontier has no GVD path; call explore_next_frontier again.",
                    "_images": [],
                }

            follow = self._follow_gvd_waypoints(
                client,
                list(path),
                goal_yaw_deg=float(target.yaw_deg),
                max_actions=max(1, int(max_actions)),
                update_map=True,
            )
            reason = str(follow.get("stopped_reason") or "")
            arrived = reason in {"reached", "reached_oriented"}
            if not arrived:
                self._skip_frontier_xy(target.x, target.z)
            else:
                self._skip_frontier_xy(target.x, target.z)

            images: list[bytes] = []
            scan_info: dict[str, Any] | None = None
            if scan and reason != "episode_done":
                # scan_in_place takes the same RLock and sets following itself.
                # Release following first so the nested call can run.
                scan_info = self.scan_in_place(
                    client, views=int(scan_views), restore_yaw=True
                )
                images = list(scan_info.pop("_images", []) or [])
            else:
                try:
                    self.mapper.refresh_topology()
                except Exception:  # noqa: BLE001
                    logger.exception("post-frontier topology refresh failed")
                view = self._capture_rgb_view(
                    client, note=f"frontier arrive scene={self.scene_id}"
                )
                images = [view["jpeg"]] if view.get("jpeg") else []
                scan_info = {
                    "views": [
                        {
                            "index": 0,
                            "yaw_deg": view.get("yaw_deg"),
                            "pose": view.get("pose"),
                        }
                    ],
                    "view_count": 1 if images else 0,
                }

            try:
                frontiers_now = len(self.mapper.get_frontiers())
            except Exception:  # noqa: BLE001
                frontiers_now = None
            return {
                "success": bool(follow.get("success", True)),
                "arrived": arrived,
                "paused_for_vlm": True,
                "stopped_reason": reason,
                "frontier": target.as_dict(),
                "follow": {
                    "stopped_reason": reason,
                    "num_actions": follow.get("num_actions"),
                    "dist_to_goal_m": follow.get("dist_to_goal_m"),
                },
                "scan": None
                if scan_info is None
                else {
                    k: v
                    for k, v in scan_info.items()
                    if k not in {"_images", "hint"}
                },
                "frontiers": frontiers_now,
                "scene_id": self.scene_id,
                "image_order": (
                    [f"scan_{i}" for i in range(len(images))]
                    if scan
                    else ["rgb"]
                ),
                "grounding_coords": "norm1000",
                "hint": (
                    "Stopped at one frontier. Inspect returned RGB views for the "
                    "target. If visible, face_yaw to that view and approach; do not "
                    "call explore_next_frontier again until the target is absent."
                ),
                "_images": images,
            }

    def start_autonomous_mapping(
        self,
        client: VlnceClient,
        scene_id: str,
        *,
        clear_memory: bool = True,
        enable_vlm_memory: bool | None = True,
        max_actions: int = 4000,
        max_legs: int = 200,
        spin_turns: int = 24,
        force_remap: bool = False,
    ) -> dict[str, Any]:
        """Kick off background explore→save. Agent should only poll status afterward."""
        sid = sanitize_scene_id(str(scene_id))
        if self.explore_job.busy:
            return {
                "success": False,
                "error": "autonomous mapping already running",
                **self.explore_job.status(),
            }
        def bootstrap() -> dict[str, Any]:
            # Always keep an online updater: resume existing map系 or create.
            return self.ensure_mapping(
                client,
                sid,
                force_new=bool(force_remap),
                enable_vlm_memory=enable_vlm_memory,
            )

        def get_mapper() -> ExploreMapper | None:
            return self.mapper

        def finish_save() -> dict[str, Any]:
            # Persist occupancy first; VLM drain happens while job still running.
            return self.save_map()

        def finish_close() -> dict[str, Any]:
            return self.close_mapping()

        started = self.explore_job.start(
            client=client,
            scene_id=sid,
            bootstrap=bootstrap,
            get_mapper=get_mapper,
            publish_debug=self.publish_debug,
            finish_save=finish_save,
            finish_close=finish_close,
            max_actions=max_actions,
            max_legs=max_legs,
            spin_turns=spin_turns,
            enable_vlm_memory=enable_vlm_memory,
        )
        return {
            **started,
            "hint": (
                "Job is running in MCP background. Call get_autonomous_mapping_status "
                "every 10–20s until running=false / status=done (geometry saved). "
                "Do not wait for VLM drain. Do not micro-step explore yourself."
            ),
        }

    def get_autonomous_mapping_status(self) -> dict[str, Any]:
        st = self.explore_job.status()
        # Live memory counters while mapper is still open (incl. vlm_drain).
        if self.mapper is not None:
            try:
                prog = self.mapper.memory_progress()
                st = {
                    **st,
                    "keyframe_count": int(prog["keyframe_count"]),
                    "vlm_done_count": int(prog["vlm_done_count"]),
                    "vlm_pending_count": int(prog["vlm_pending_count"]),
                    "vlm_fifo": prog.get("vlm_fifo"),
                    "vlm_complete": bool(prog["vlm_complete"]),
                }
            except Exception:  # noqa: BLE001
                pass
        return st

    def stop_autonomous_mapping(self) -> dict[str, Any]:
        return self.explore_job.request_cancel()


_SESSION = MappingSession()


def get_session() -> MappingSession:
    root = os.environ.get("NAV_ROBOT_MAP_ROOT")
    if root:
        _SESSION.configure_root(root)
    return _SESSION


def ok_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)
