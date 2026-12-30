"""MCP server exposing VLNCE observation / control / memory tools."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP, Image
from mcp.types import TextContent

from mcp_vlnce.client import VlnceClient, decode_rgb_jpeg
from mcp_vlnce.mapping_session import get_session, ok_json
from mcp_vlnce.memory import KeyframeMemory
from mcp_vlnce.pose import StartFrame
from mcp_vlnce.python_sandbox import (
    PersistentPythonSandboxManager,
    SandboxConfig,
    default_coding_workspace_root,
)

logger = logging.getLogger(__name__)

mcp = FastMCP("vlnce")
_client: VlnceClient | None = None
_sandbox_manager: PersistentPythonSandboxManager | None = None
_memory = KeyframeMemory(max_frames=int(os.environ.get("VLNCE_MEM_MAX_FRAMES", "32")))
_origin: StartFrame | None = None
_origin_episode_id: str | None = None
_last_step: int | None = None
_STOP_GATE_KEY: str | None = None
_STOP_GATE_STEPS: int | None = None
_STOP_GATE_CONFIRMED: bool = False

_STOP_DEFER_RESPONSE: dict[str, Any] = {
    "success": False,
    "stop_deferred": True,
    "requires_confirmation": True,
    "message": (
        "STOP deferred once for final instruction verification (no STOP executed). "
        "Re-check EVERY clause of the instruction against your current RGB view and "
        "recent path — especially modifiers like walk past, leftmost/rightmost, "
        "first/second, through the doorway, and next to X. Confirm the named "
        "destination room/doorway itself is clearly visible (not just a wall panel "
        "or the first look-alike landmark). If ALL clauses are genuinely satisfied, "
        "call execute_action('STOP') again to stop now; otherwise continue navigating."
    ),
}


def _stop_gate_enabled() -> bool:
    return (
        os.environ.get("NAV_ROBOT_STOP_GATE", "0").strip().lower()
        in {"1", "true", "yes", "on"}
    )


def _reset_stop_gate() -> None:
    global _STOP_GATE_KEY, _STOP_GATE_STEPS, _STOP_GATE_CONFIRMED
    _STOP_GATE_KEY = None
    _STOP_GATE_STEPS = None
    _STOP_GATE_CONFIRMED = False


def _should_defer_stop(episode_key: str, steps: int) -> bool:
    """Defer the first STOP of an episode once; allow the confirming STOP."""
    global _STOP_GATE_KEY, _STOP_GATE_STEPS, _STOP_GATE_CONFIRMED
    if not _stop_gate_enabled():
        return False
    changed = episode_key != _STOP_GATE_KEY
    rewound = _STOP_GATE_STEPS is not None and steps < _STOP_GATE_STEPS
    if changed or rewound:
        _STOP_GATE_CONFIRMED = False
    _STOP_GATE_KEY = episode_key
    _STOP_GATE_STEPS = steps
    if not _STOP_GATE_CONFIRMED:
        _STOP_GATE_CONFIRMED = True
        return True
    return False


def _episode_key(payload: dict[str, Any]) -> str:
    return (
        f"{payload.get('map_scene_id') or payload.get('scene_id') or ''}:"
        f"{payload.get('episode_id') or ''}"
    )


def _deferred_stop_content(payload: dict[str, Any]):
    if payload.get("rgb_base64"):
        return _image_and_meta(payload, _STOP_DEFER_RESPONSE)
    return ok_json(dict(_STOP_DEFER_RESPONSE))


def _with_stop_defer_meta(content: list[Any]) -> list[Any]:
    out: list[Any] = []
    for item in content:
        if isinstance(item, TextContent):
            try:
                meta = json.loads(item.text)
            except Exception:  # noqa: BLE001
                meta = None
            if isinstance(meta, dict):
                meta["stop_deferred"] = True
                meta["stop_defer_message"] = _STOP_DEFER_RESPONSE["message"]
                item = TextContent(
                    type="text",
                    text=json.dumps(meta, ensure_ascii=False, separators=(",", ":")),
                )
        out.append(item)
    return out


def _client_or_raise() -> VlnceClient:
    global _client
    if _client is None:
        _client = VlnceClient(os.environ.get("VLNCE_SERVER_URL"))
    return _client


def _ensure_origin(payload: dict[str, Any]) -> StartFrame:
    global _origin, _origin_episode_id, _last_step
    episode_id = str(payload.get("episode_id", ""))
    step = int(payload.get("steps", 0))
    new_episode = _origin is None or _origin_episode_id != episode_id
    reset_same_episode = _last_step is not None and step < _last_step
    if new_episode or reset_same_episode:
        _origin = StartFrame.from_world(payload["position"], payload["rotation"])
        _origin_episode_id = episode_id
        _memory.clear()
    get_session().sync_pose_trail_episode(payload)
    _last_step = step
    return _origin


def _map_pose_meta(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Map-frame pose used by scan_in_place / face_yaw, when mapping is open."""
    session = get_session()
    mapper = getattr(session, "mapper", None)
    start_frame = None if mapper is None else getattr(mapper, "start_frame", None)
    if start_frame is None or "position" not in payload or "rotation" not in payload:
        return None
    rel = start_frame.relative(payload["position"], payload["rotation"])
    return {"x": rel.x, "y": rel.y, "z": rel.z, "yaw_deg": rel.yaw_deg}


def _pose_meta(payload: dict[str, Any]) -> dict[str, Any]:
    origin = _ensure_origin(payload)
    pose = origin.relative(payload["position"], payload["rotation"])
    width = payload.get("width")
    height = payload.get("height")
    meta = {
        "success": True,
        "episode_id": payload.get("episode_id"),
        "steps": payload.get("steps"),
        "done": payload.get("done"),
        "pose_frame": "start_baselink",
        "pose": pose.as_dict(),
    }
    try:
        map_pose = _map_pose_meta(payload)
    except Exception:  # noqa: BLE001
        logger.debug("map_pose for observation failed", exc_info=True)
        map_pose = None
    if map_pose is not None:
        meta["map_pose_frame"] = "map_start_baselink"
        meta["map_pose"] = map_pose
        meta["yaw_hint"] = (
            "pose.yaw_deg is the episode-start heading. face_yaw(yaw_deg) and "
            "scan view yaw_deg use map_pose.yaw_deg. Instruction left / TURN_LEFT "
            "increases yaw; instruction right / TURN_RIGHT decreases yaw. "
            "For a left turn call face_yaw(turn='left', degrees=...) or "
            "face_yaw(relative_deg=+degrees). For a right turn call "
            "face_yaw(turn='right', degrees=...) or face_yaw(relative_deg=-degrees). "
            "To face a scan view, pass that view's yaw_deg unchanged."
        )
    if width is not None:
        meta["width"] = int(width)
    if height is not None:
        meta["height"] = int(height)
    # Tell the VLM how to ground clicks for navigate_to_image_point / get_point3d_from_kf.
    meta["grounding_coords"] = "norm1000"
    meta["grounding_hint"] = (
        "For navigate_to_image_point / get_point3d_from_kf, pass (u,v) in [0,1000] "
        "normalized image coords (VLM grounding). MCP denormalizes to pixels."
    )
    return meta


def _map_occ_png_for_observation(
    payload: dict[str, Any],
    *,
    rgb_jpeg: bytes | None = None,
    title: str | None = None,
) -> bytes | None:
    """Refresh debug overlays and return the occupancy map PNG shown on the lab UI."""
    session = get_session()
    if session.mapper is None and session.map_service is None:
        return None
    pose = None
    if session.mapper is not None:
        try:
            # Keep the robot marker aligned with the observation being returned.
            pose = session.mapper.sync_pose_from_step(payload)
        except Exception:  # noqa: BLE001
            logger.debug("sync_pose_from_step for map image failed", exc_info=True)
            pose = session.mapper._last_pose  # noqa: SLF001
    label = title or f"obs scene={session.scene_id}"
    try:
        session.publish_debug(rgb_jpeg=rgb_jpeg, pose=pose, title=label)
    except Exception:  # noqa: BLE001
        logger.debug("publish_debug for map image failed", exc_info=True)
    if session.debug is not None:
        png = session.debug.occ_png()
        if png:
            return png
    return session.render_debug_occ_png(pose=pose, title=label)


def _panoramic_enabled() -> bool:
    return (
        os.environ.get("NAV_ROBOT_PANORAMIC", "1").strip().lower()
        not in {"0", "false", "no", "off"}
    )


def _include_map_image() -> bool:
    return (
        os.environ.get("NAV_ROBOT_INCLUDE_MAP_IMAGE", "1").strip().lower()
        not in {"0", "false", "no", "off"}
    )


def _image_and_meta(
    payload: dict[str, Any],
    extra: dict[str, Any] | None = None,
    *,
    include_map: bool = True,
):
    meta = _pose_meta(payload)
    if extra:
        meta.update(extra)
    content: list[Any] = []
    image_order: list[str] = []
    views = payload.get("views")
    if _panoramic_enabled() and isinstance(views, list) and len(views) >= 2:
        sorted_views = sorted(views, key=lambda v: int(v.get("view_index", 0)))
        front = next(
            (v for v in sorted_views if int(v.get("view_index", 0)) == 0),
            sorted_views[0],
        )
        front_jpeg = base64.b64decode(front["rgb_base64"])
        jpeg: bytes | None = front_jpeg
        for view in sorted_views:
            idx = int(view.get("view_index", 0))
            view_jpeg = (
                front_jpeg
                if view is front
                else base64.b64decode(view["rgb_base64"])
            )
            content.append(Image(data=view_jpeg, format="jpeg"))
            image_order.append(
                f"{view.get('name', 'v' + str(idx))}(view_index={idx})"
            )
        meta["panoramic"] = True
        meta["views"] = [
            {
                "view_index": int(v.get("view_index", 0)),
                "name": v.get("name", ""),
                "yaw_offset_deg": float(v.get("yaw_offset_deg", 0.0)),
            }
            for v in sorted_views
        ]
        meta["image_order"] = image_order
        meta["panoramic_hint"] = (
            "Images are 4x90 deg views at the same pose. Pass view_index "
            "(0=front, 1=right, 2=back, 3=left) and norm1000 (u,v) into "
            "navigate_to_image_point."
        )
    else:
        jpeg = decode_rgb_jpeg(payload)
        content.append(Image(data=jpeg, format="jpeg"))
        image_order.append("rgb")
    if include_map and _include_map_image():
        map_png = _map_occ_png_for_observation(payload, rgb_jpeg=jpeg)
        if map_png:
            content.append(Image(data=map_png, format="png"))
            image_order.append("occupancy_map")
            meta["map_image"] = "occupancy_debug"
            meta["image_order"] = image_order
            meta["map_hint"] = (
                "Second image is the online occupancy/GVD map (same as the lab "
                "debug view): free=white, occupied=black, unknown=gray, robot=cyan "
                "arrow, planned path=solid red, history trail blue (earlier) → red "
                "(later). Use the trail plus RGB to judge whether the latest "
                "movement matches the current instruction. Grounding clicks still "
                "use the first RGB image only."
            )
            try:
                meta.update(get_session().local_mode_status())
                if meta.get("local_mode"):
                    meta["local_mode_hint"] = (
                        "Planning failed consecutively. Enter local mode: call "
                        "get_local_waypoints, then execute_actions with suggested_actions "
                        "(TURN toward open floor, then MOVE_FORWARD). Do not plan again "
                        "until that discrete escape finishes."
                    )
                hist = get_session().pose_trail_summary(recent=6, sample=8)
                meta["pose_history"] = {
                    "count": hist.get("count"),
                    "recent_turn": hist.get("recent_turn"),
                    "recent_yaw_delta_deg": hist.get("recent_yaw_delta_deg"),
                    "last_turn": hist.get("last_turn"),
                    "heading_now_deg": hist.get("heading_now_deg"),
                    "near_previous_visit": hist.get("near_previous_visit"),
                    "left_right_rule": hist.get("left_right_rule"),
                    "hint": (
                        "Call get_pose_history(expected_turn='left'|'right') to "
                        "check whether the latest turn matches the instruction."
                    ),
                }
                meta["motion_check"] = get_session().observation_motion_check()
            except Exception:  # noqa: BLE001
                logger.debug("pose_history summary failed", exc_info=True)
    content.append(
        TextContent(
            type="text",
            text=json.dumps(meta, ensure_ascii=False, separators=(",", ":")),
        )
    )
    return content


def _action_feedback(payload: dict[str, Any]) -> dict[str, Any]:
    """Return actual per-action motion so blocked steps are diagnosable."""
    results = []
    observations = payload.get("action_observations") or []
    for action, obs in zip(payload.get("actions_executed", []), observations):
        previous = obs.get("previous_position")
        position = obs.get("position")
        moved = math.dist(previous, position) if previous and position else 0.0
        results.append(
            {
                "action": action,
                "step": obs.get("steps"),
                "moved_m": round(moved, 3),
            }
        )
    blocked = next(
        (
            item
            for item in results
            if item["action"] == "MOVE_FORWARD" and item["moved_m"] < 0.05
        ),
        None,
    )
    return {
        "actions_executed": payload.get("actions_executed", []),
        "actions_skipped": payload.get("actions_skipped", []),
        "action_results": results,
        "blocked": blocked is not None,
        "blocked_step": None if blocked is None else blocked["step"],
        "early_stop_reason": payload.get("early_stop_reason"),
        "recovery_hint": (
            "Forward motion was blocked; remaining actions were skipped. "
            "Turn toward visible open space before moving again."
            if payload.get("early_stop_reason") == "forward_blocked"
            else (
                "A forward step made no progress. Turn toward visible open space "
                "before retrying forward motion."
                if blocked is not None
                else ""
            )
        ),
    }


def _step_with_feedback(actions: list[str]):
    client = _client_or_raise()
    payload = client.step(actions=actions)
    # Keep temporary / scene map live while VLN takes discrete steps.
    session = get_session()
    session.sync_pose_trail_episode(payload)
    if session.mapper is not None:
        try:
            session.mapper.sync_pose_from_step(payload)
        except Exception:  # noqa: BLE001
            logger.exception("sync_pose_from_step after discrete action failed")
        session.maybe_update_online_map(refresh_topology=False)
        # Always refresh the debug-map robot marker after discrete steps
        # (even if map fuse was skipped / failed).
        try:
            rgb = decode_rgb_jpeg(payload)
        except Exception:  # noqa: BLE001
            rgb = None
        session.publish_debug(
            rgb_jpeg=rgb,
            pose=session.mapper._last_pose,  # noqa: SLF001
            title=f"step scene={session.scene_id} a={len(actions)}",
        )
    session.note_discrete_motion()
    extra = _action_feedback(payload)
    extra.update(session.local_mode_status())
    return _image_and_meta(payload, extra)


def _images_and_meta(payload: dict[str, Any]):
    """Return RGB images plus JSON metadata; drop internal image bytes."""
    images = list(payload.pop("_images", []) or [])
    content: list[Any] = []
    for jpeg in images:
        if jpeg:
            content.append(Image(data=jpeg, format="jpeg"))
    content.append(
        TextContent(
            type="text",
            text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        )
    )
    return content


def _error_content(message: str):
    return [
        TextContent(
            type="text",
            text=json.dumps({"success": False, "error": message}, ensure_ascii=False),
        )
    ]


def reset_local_state() -> None:
    """Clear start frame + memory (e.g. after runner /reset)."""
    global _origin, _origin_episode_id, _last_step
    _origin = None
    _origin_episode_id = None
    _last_step = None
    _memory.clear()
    get_session().reset()


def _guard_not_following() -> None:
    session = get_session()
    if session.explore_job.busy:
        raise RuntimeError(
            "autonomous mapping job running; poll get_autonomous_mapping_status"
        )
    if session.following:
        raise RuntimeError("path follow in progress; do not call execute_action concurrently")


@mcp.tool()
def get_instruction() -> str:
    """Return the current VLN-CE episode navigation instruction text."""
    payload = _client_or_raise().instruction()
    return json.dumps(
        {
            "success": True,
            "episode_id": payload.get("episode_id"),
            "trajectory_id": payload.get("trajectory_id"),
            "scene_id": payload.get("scene_id"),
            "map_scene_id": payload.get("map_scene_id"),
            "instruction": payload.get("instruction", ""),
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
def get_episode_info() -> str:
    """Return current episode metadata from the VLNCE simulator.

    Use this to resolve the map key: prefer ``map_scene_id`` (e.g. ``zsNo4HB9uLZ``)
    for ``start_autonomous_mapping`` / ``map_status`` / ``load_map``. Do not invent
    names like ``scene_1`` or fall back to episode_id when map_scene_id is present.
    ``scene_id`` is the raw dataset path (``mp3d/<scan>/<scan>.glb``).
    """
    try:
        payload = _client_or_raise().episode_info()
        return ok_json(
            {
                "success": True,
                "episode_id": payload.get("episode_id"),
                "trajectory_id": payload.get("trajectory_id"),
                "scene_id": payload.get("scene_id"),
                "map_scene_id": payload.get("map_scene_id"),
                "scene_path": payload.get("scene_path"),
                "instruction": payload.get("instruction", ""),
                "object_category": payload.get("object_category"),
                "success_radius": payload.get("success_radius"),
                # Do NOT expose goal_position / geodesic_distance / distances-to-goal
                # here — VLN agents must navigate from the language instruction only.
                # Lab UI and eval read goal and geodesic_distance via agent-server
                # → VLNCE /episode_info and /status, not through MCP tools.
            }
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_episode_info failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def get_observation():
    """Return the current RGB view, optional occupancy-map image, and pose.

    Images (when mapping is active): 1) RGB egocentric view, 2) occupancy/GVD
    debug map with the history trail drawn blue (earlier) → red (later).
    ``motion_check`` asks the VLM to judge whether the latest movement matches
    the current instruction before acting. Pose is start_baselink
    (Y-up, forward=-Z). The first observation stores one return-to-start anchor.
    Grounding / navigate_to_image_point still uses the RGB image only.
    """
    try:
        payload = _client_or_raise().observation()
        origin = _ensure_origin(payload)
        extra = None
        if not _memory.frames:
            pose = origin.relative(payload["position"], payload["rotation"])
            frame = _memory.save(
                step=int(payload.get("steps", 0)),
                pose=pose,
                rgb_jpeg=decode_rgb_jpeg(payload),
                note="Episode start; automatic return anchor",
            )
            extra = {"start_keyframe_index": frame.index}
        return _image_and_meta(payload, extra)
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_observation failed")
        return _error_content(str(exc))


@mcp.tool()
def execute_action(action: str, steps: int = 1):
    """Repeat one discrete action several times.

    Actions: STOP, MOVE_FORWARD (0.25m), TURN_LEFT (+15deg), TURN_RIGHT (-15deg).
    `steps` is clamped to 1..20. STOP ends the episode. Does not auto-save keyframes.
    """
    try:
        _guard_not_following()
        n = max(1, min(int(steps), 20))
        act = action.strip().upper()
        if act == "STOP" and _stop_gate_enabled():
            client = _client_or_raise()
            payload = client.observation()
            cur_steps = int(payload.get("steps", 0) or 0)
            if _should_defer_stop(_episode_key(payload), cur_steps):
                return _deferred_stop_content(payload)
        return _step_with_feedback([act] * n)
    except Exception as exc:  # noqa: BLE001
        logger.exception("execute_action failed")
        return _error_content(str(exc))


@mcp.tool()
def execute_actions(actions: list[str]):
    """Run a short heterogeneous action list (max 20).

    Example: ["MOVE_FORWARD", "TURN_LEFT", "MOVE_FORWARD"].
    STOP ends the episode and skips remaining actions. Does not auto-save keyframes.
    """
    try:
        _guard_not_following()
        cleaned = [str(a).strip().upper() for a in actions if str(a).strip()]
        if not cleaned:
            return _error_content("actions must be a non-empty list")
        if len(cleaned) > 20:
            return _error_content("at most 20 actions per call")
        if "STOP" in cleaned and _stop_gate_enabled():
            client = _client_or_raise()
            payload = client.observation()
            cur_steps = int(payload.get("steps", 0) or 0)
            if _should_defer_stop(_episode_key(payload), cur_steps):
                remaining = [a for a in cleaned if a != "STOP"]
                if not remaining:
                    return _deferred_stop_content(payload)
                return _with_stop_defer_meta(_step_with_feedback(remaining))
        return _step_with_feedback(cleaned)
    except Exception as exc:  # noqa: BLE001
        logger.exception("execute_actions failed")
        return _error_content(str(exc))


@mcp.tool()
def save_keyframe(note: str = ""):
    """Explicitly store the current posed RGB into sparse keyframe memory.

    Keep memory compact: save only at decision points (start, junctions, doors,
    landmarks, large reorientations). Pass a short note explaining why it matters.
    """
    try:
        payload = _client_or_raise().observation()
        origin = _ensure_origin(payload)
        pose = origin.relative(payload["position"], payload["rotation"])
        jpeg = decode_rgb_jpeg(payload)
        frame = _memory.save(
            step=int(payload.get("steps", 0)),
            pose=pose,
            rgb_jpeg=jpeg,
            note=note,
        )
        meta = {
            "success": True,
            "index": frame.index,
            "step": frame.step,
            "pose": frame.pose.as_dict(),
            "note": frame.note,
            "memory_size": len(_memory),
            "memory_max": _memory.max_frames,
        }
        # The agent just saw this view. Do not append a duplicate image to history.
        return [
            TextContent(type="text", text=json.dumps(meta, ensure_ascii=False, indent=2)),
        ]
    except Exception as exc:  # noqa: BLE001
        logger.exception("save_keyframe failed")
        return _error_content(str(exc))


@mcp.tool()
def get_memory(num_frames: int = 4):
    """Retrieve the most recent saved keyframes (posed RGB + notes).

    `num_frames` is clamped to 1..16. Only returns frames previously stored via save_keyframe.
    """
    try:
        n = max(1, min(int(num_frames), 16))
        frames = _memory.recent(n)
        meta = {
            "success": True,
            "requested": n,
            "returned": len(frames),
            "memory_size": len(_memory),
            "frames": [
                {
                    "index": f.index,
                    "step": f.step,
                    "pose": f.pose.as_dict(),
                    "note": f.note,
                }
                for f in frames
            ],
        }
        content: list[Any] = [
            TextContent(type="text", text=json.dumps(meta, ensure_ascii=False, indent=2))
        ]
        for frame in frames:
            content.append(Image(data=frame.rgb_jpeg, format="jpeg"))
        return content
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_memory failed")
        return _error_content(str(exc))



@mcp.tool()
def return_to_keyframe(index: int, max_actions: int = 16):
    """Move toward a previously saved keyframe pose using normal discrete actions.

    Use this to recover to an agent-chosen junction/landmark after backtracking or
    a loop. This does not know the goal and does not teleport: it turns toward the
    saved start_baselink pose and advances at most `max_actions` (1..20). Re-inspect
    the returned view and repeat only if the direct path is visibly traversable.
    """
    try:
        frame = next((item for item in _memory.frames if item.index == int(index)), None)
        if frame is None:
            return _error_content(
                f"No saved keyframe index {index}; call get_memory to inspect valid indices"
            )
        current = _client_or_raise().observation()
        origin = _ensure_origin(current)
        pose = origin.relative(current["position"], current["rotation"])
        dx = frame.pose.x - pose.x
        dz = frame.pose.z - pose.z
        distance = math.hypot(dx, dz)
        target_yaw = math.degrees(math.atan2(-dx, -dz)) if distance > 0.05 else frame.pose.yaw_deg
        delta = (target_yaw - pose.yaw_deg + 180.0) % 360.0 - 180.0
        turn_count = min(12, int(round(abs(delta) / 15.0)))
        turn = "TURN_LEFT" if delta > 0 else "TURN_RIGHT"
        budget = max(1, min(int(max_actions), 20))
        actions = [turn] * min(turn_count, budget)
        forward_count = min(
            max(0, int(round(distance / 0.25))), budget - len(actions)
        )
        if distance > 0.35:
            actions.extend(["MOVE_FORWARD"] * forward_count)
        if not actions:
            return _image_and_meta(
                current,
                {
                    "return_keyframe": frame.index,
                    "already_at_keyframe": True,
                    "distance_to_keyframe_m": round(distance, 3),
                    "keyframe_note": frame.note,
                },
            )
        payload = _client_or_raise().step(actions=actions)
        final_pose = origin.relative(payload["position"], payload["rotation"])
        remaining = math.hypot(frame.pose.x - final_pose.x, frame.pose.z - final_pose.z)
        extra = _action_feedback(payload)
        extra.update(
            {
                "return_keyframe": frame.index,
                "keyframe_note": frame.note,
                "distance_to_keyframe_m": round(remaining, 3),
                "target_pose": frame.pose.as_dict(),
                "already_at_keyframe": remaining < 0.35,
            }
        )
        return _image_and_meta(payload, extra)
    except Exception as exc:  # noqa: BLE001
        logger.exception("return_to_keyframe failed")
        return _error_content(str(exc))


@mcp.tool()
def map_status(scene_id: str | None = None) -> str:
    """Check whether a persisted scene map exists under NAV_ROBOT_MAP_ROOT/<scene_id>."""
    try:
        return ok_json(get_session().map_status(scene_id))
    except Exception as exc:  # noqa: BLE001
        logger.exception("map_status failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def load_map(scene_id: str) -> str:
    """Load an existing scene map_memory.db for planning and keyframe queries."""
    try:
        return ok_json(get_session().load_map(scene_id))
    except Exception as exc:  # noqa: BLE001
        logger.exception("load_map failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def configure_mapping_vlm(
    model: str | None = None,
    host: str | None = None,
    api_key: str | None = None,
    provider_url: str | None = None,
) -> str:
    """Set OpenAI-compatible VLM endpoint used by explore mapping keyframe enrichment.

    Prefer agent-server startup push; this tool is for manual override / debugging.
    Applies to the next start_mapping / start_autonomous_mapping (not a live job).
    """
    try:
        return ok_json(
            get_session().configure_vlm(
                model=model,
                host=host,
                api_key=api_key,
                provider_url=provider_url,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("configure_mapping_vlm failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def get_mapping_vlm_config() -> str:
    """Return the effective mapping VLM host/model (api key redacted)."""
    try:
        return ok_json(get_session().vlm_config())
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_mapping_vlm_config failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def ensure_mapping(
    scene_id: str,
    force_new: bool = False,
    enable_vlm_memory: bool | None = None,
) -> str:
    """Open online map updater for a scene: resume if DB exists, else create.

    Map coordinates stay in a fixed map frame (persisted start_frame). Use this
    for VLN / unmapped navigation before navigate_to_image_point. Discrete
    actions and follow_path keep fusing RGB-D while the mapper is open.
    """
    try:
        get_session()._require_agent_idle()  # noqa: SLF001
        return ok_json(
            get_session().ensure_mapping(
                _client_or_raise(),
                scene_id,
                force_new=force_new,
                enable_vlm_memory=enable_vlm_memory,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("ensure_mapping failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def start_mapping(
    scene_id: str,
    clear_memory: bool = True,
    enable_vlm_memory: bool | None = None,
    resume: bool = False,
) -> str:
    """Start online occupancy/GVD mapping for one scene (one map per scene_id).

    Prefer ``ensure_mapping`` for VLN. Prefer ``start_autonomous_mapping`` for
    full autonomous explore. Set resume=true to continue an existing map frame.
    """
    try:
        # Prefer start_autonomous_mapping for normal 「开始建图」.
        get_session()._require_agent_idle()  # noqa: SLF001
        return ok_json(
            get_session().start_mapping(
                _client_or_raise(),
                scene_id,
                clear_memory=clear_memory,
                enable_vlm_memory=enable_vlm_memory,
                resume=resume,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("start_mapping failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def get_local_waypoints():
    """Observe nearby floor patches and discrete escape actions. Does not move.

    Returns an RGB overlay with numbered local floor candidates, bearings,
    ranges, ``frame_id``, and ``suggested_actions``. After consecutive planning
    failures the session enters local mode: execute ``suggested_actions`` with
    ``execute_actions`` to escape, then resume planning.
    """
    try:
        observed = get_session().observe_local_waypoints(_client_or_raise())
        jpeg = observed.pop("annotated_jpeg")
        return [
            Image(data=jpeg, format="jpeg"),
            TextContent(type="text", text=ok_json(observed)),
        ]
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_local_waypoints failed")
        return _error_content(str(exc))


@mcp.tool()
def navigate_to_image_point(
    u: float,
    v: float,
    follow: bool = True,
    update_map: bool = True,
    max_actions: int = 500,
    max_distance_m: float | None = None,
    view_index: int = 0,
) -> str:
    """Pick a traversable FLOOR point in the current RGB, unproject, plan, follow.

    For 4x90 panoramic observations, pass ``view_index`` (0=front, 1=right,
    2=back, 3=left) so ``(u,v)`` ground in that view; default 0 is the front RGB.
    Pass ``max_distance_m=1.5`` on final doorway/corner/threshold approaches to
    avoid overshooting; the followed waypoints are truncated by path distance.
    Always fuses the latest RGB-D (if update_map) and refreshes topology before planning.
    ``(u,v)`` are **VLM-native normalized grounding coords in [0, 1000]**
    (origin top-left, relative to the current RGB). MCP denormalizes to pixels with
    ``pixel = norm/1000 * (size-1)``. Do **not** pass raw pixel coordinates.

    Prefer omitting ``max_actions`` (default 500). Tiny budgets are raised to ≥120
    so the follower can actually MOVE_FORWARD instead of only turning.

    **Must click open floor / ground near the landmark**, not the landmark body
    (doorway sill / floor through opening / corridor floor / floor in front of
    couch-rug — never door leaf, cushion, table top, bed, wall). Rejected if the
    point is too high in the image, 3D height is not near the floor, or the map
    cell is OCCUPIED. Never click walls, furniture, ceilings, people, or sky.
    Requires ``ensure_mapping`` first. After consecutive planning failures the
    call returns ``local_mode=true`` and ``suggested_actions``; execute those
    discrete actions instead of planning again.
    """
    try:
        return ok_json(
            get_session().navigate_to_image_point(
                _client_or_raise(),
                float(u),
                float(v),
                follow=bool(follow),
                update_map=bool(update_map),
                max_actions=int(max_actions),
                max_distance_m=(None if max_distance_m is None else float(max_distance_m)),
                view_index=int(view_index),
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("navigate_to_image_point failed")
        return ok_json(
            {
                "success": False,
                "error": str(exc),
                "fallback": "use execute_action / execute_actions",
            }
        )


@mcp.tool()
def update_map(
    integrate: bool = True,
    refresh_topology: bool = False,
    save_keyframe: bool | None = None,
    note: str = "",
) -> str:
    """Fuse the current full observation into the online map."""
    try:
        return ok_json(
            get_session().update_map(
                integrate=integrate,
                refresh_topology=refresh_topology,
                save_keyframe=save_keyframe,
                note=note,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("update_map failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def get_frontiers(select_best: bool = False) -> str:
    """Return current GVD frontiers; optionally include the best-scoring candidate."""
    try:
        return ok_json(get_session().get_frontiers(select_best=select_best))
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_frontiers failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def plan_to_frontier(gx: int | None = None, gz: int | None = None) -> str:
    """Plan a GVD path to a frontier (auto-select if gx/gz omitted)."""
    try:
        return ok_json(get_session().plan_to_frontier(gx=gx, gz=gz))
    except Exception as exc:  # noqa: BLE001
        logger.exception("plan_to_frontier failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def plan_to_pose(
    goal_x: float,
    goal_z: float,
    start_x: float | None = None,
    start_y: float | None = None,
    start_z: float | None = None,
    start_yaw_deg: float | None = None,
    simplify: bool = True,
) -> str:
    """Plan soft-cost A* to a start_baselink (x,z) goal (online or loaded map).

    FREE / UNKNOWN / OCCUPIED are traversable; unknown and occupied cost more.
    Robot radius (default 0.30 m) inflates soft costs. Empty waypoints only if
    start/goal are out of bounds (``error=unreachable``). After consecutive
    planning failures, returns ``local_mode=true`` and ``suggested_actions``.
    """
    try:
        return ok_json(
            get_session().plan_to_pose(
                goal_x,
                goal_z,
                start_x=start_x,
                start_y=start_y,
                start_z=start_z,
                start_yaw_deg=start_yaw_deg,
                simplify=simplify,
                client=_client_or_raise(),
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("plan_to_pose failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def save_map() -> str:
    """Flush VLM memory and persist the current scene map under MAP_ROOT/<scene_id>."""
    try:
        return ok_json(get_session().save_map())
    except Exception as exc:  # noqa: BLE001
        logger.exception("save_map failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def close_mapping() -> str:
    """Stop the online mapper worker (does not delete the saved map)."""
    try:
        return ok_json(get_session().close_mapping())
    except Exception as exc:  # noqa: BLE001
        logger.exception("close_mapping failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def start_autonomous_mapping(
    scene_id: str | int,
    clear_memory: bool = True,
    enable_vlm_memory: bool = True,
    max_actions: int = 4000,
    max_legs: int = 200,
    spin_turns: int = 24,
    force_remap: bool = False,
) -> str:
    """Start background autonomous exploration+mapping for one scene.

    Returns immediately. Poll ``get_autonomous_mapping_status`` until ``running`` is
    false / ``status=done`` (geometry saved). Do not wait on VLM drain. Do not
    manually loop frontiers/follow_path for ordinary mapping requests. If a map
    already exists and ``force_remap`` is false, loads it instead.

    Stops early on ``max_actions`` / ``max_legs`` budget even if frontiers remain —
    that is a budget stop, not "map finished". Default enables keyframe + async VLM
    enrichment (POIs); set enable_vlm_memory=false to skip VLM.
    """
    try:
        return ok_json(
            get_session().start_autonomous_mapping(
                _client_or_raise(),
                str(scene_id),
                clear_memory=clear_memory,
                enable_vlm_memory=enable_vlm_memory,
                max_actions=max_actions,
                max_legs=max_legs,
                spin_turns=spin_turns,
                force_remap=force_remap,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("start_autonomous_mapping failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def get_autonomous_mapping_status() -> str:
    """Poll autonomous mapping: phase/actions/frontiers + VLM FIFO progress.

    Stop when ``running=false`` / ``status=done|failed|cancelled``. Geometry is
    marked done before optional VLM drain, so do not keep polling for
    ``vlm_complete``. Fields: ``keyframe_count``, ``vlm_done_count``,
    ``vlm_pending_count``, ``geometry_complete``, ``worker_alive``.
    """
    try:
        return ok_json(get_session().get_autonomous_mapping_status())
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_autonomous_mapping_status failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def stop_autonomous_mapping() -> str:
    """Request cancellation of the background autonomous mapping job."""
    try:
        return ok_json(get_session().stop_autonomous_mapping())
    except Exception as exc:  # noqa: BLE001
        logger.exception("stop_autonomous_mapping failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def follow_path(
    waypoints: list[dict],
    goal_yaw_deg: float | None = None,
    stop_on_block: bool = True,
    update_map: bool = True,
    max_actions: int = 500,
) -> str:
    """Follow start_baselink waypoints with discrete VLNCE actions.

    Each waypoint is ``{"x": float, "z": float}``. When mapping is active and
    ``update_map`` is true, each step fuses the observation into the online map.
    Blocked follows count as planning failures; consecutive failures enter local mode.
    """
    try:
        return ok_json(
            get_session().follow_path(
                _client_or_raise(),
                waypoints,
                goal_yaw_deg=goal_yaw_deg,
                stop_on_block=stop_on_block,
                update_map=update_map,
                max_actions=max_actions,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("follow_path failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def scan_in_place(views: int = 4, restore_yaw: bool = False):
    """Rotate in place, fuse the online map, and return RGB views for inspection.

    Requires ``ensure_mapping``. Captures ``views`` headings covering about 360°.
    Default ``restore_yaw=False`` saves turning steps (call ``face_yaw`` to face a
    chosen view); pass ``restore_yaw=True`` to turn back to the starting yaw. Use
    the returned images to check whether a target object is visible before
    exploring further.
    """
    try:
        payload = get_session().scan_in_place(
            _client_or_raise(),
            views=int(views),
            restore_yaw=bool(restore_yaw),
        )
        get_session().note_discrete_motion()
        return _images_and_meta(payload)
    except Exception as exc:  # noqa: BLE001
        logger.exception("scan_in_place failed")
        return _error_content(str(exc))


@mcp.tool()
def face_yaw(
    yaw_deg: float | None = None,
    relative_deg: float | None = None,
    turn: str | None = None,
    degrees: float | None = None,
):
    """Turn in place and return the resulting RGB view.

    ``yaw_deg`` is an absolute **map-frame** heading (same as scan view
    ``yaw_deg`` and observation ``map_pose.yaw_deg``). It is not the
    episode-start ``pose.yaw_deg`` from ``get_observation``.

    Instruction turns must follow left/right sign:
    - left / TURN_LEFT increases yaw. Use ``turn="left"`` with ``degrees``,
      or ``relative_deg`` > 0.
    - right / TURN_RIGHT decreases yaw. Use ``turn="right"`` with ``degrees``,
      or ``relative_deg`` < 0.

    After a scan view shows the target, pass that view's ``yaw_deg`` unchanged.
    """
    try:
        payload = get_session().face_yaw(
            _client_or_raise(),
            None if yaw_deg is None else float(yaw_deg),
            relative_deg=None if relative_deg is None else float(relative_deg),
            turn=turn,
            degrees=None if degrees is None else float(degrees),
        )
        get_session().note_discrete_motion()
        return _images_and_meta(payload)
    except Exception as exc:  # noqa: BLE001
        logger.exception("face_yaw failed")
        return _error_content(str(exc))


@mcp.tool()
def explore_next_frontier(
    scan: bool = True,
    max_actions: int = 200,
    gx: int | None = None,
    gz: int | None = None,
    scan_views: int = 4,
):
    """Go to one exploration frontier, STOP, then return RGB views.

    Selects/plans/follows a single frontier like mapping, but never continues to
    the next frontier. After arrival it scans in place (unless ``scan=false``)
    and returns those RGB images so the agent can check for the target.
    Requires ``ensure_mapping``. Do not use ``start_autonomous_mapping`` when
    searching for an object, because that job does not pause for visual checks.
    """
    try:
        payload = get_session().explore_next_frontier(
            _client_or_raise(),
            scan=bool(scan),
            max_actions=int(max_actions),
            gx=gx,
            gz=gz,
            scan_views=int(scan_views),
        )
        return _images_and_meta(payload)
    except Exception as exc:  # noqa: BLE001
        logger.exception("explore_next_frontier failed")
        return _error_content(str(exc))


@mcp.tool()
def list_all_kf_poi(
    query: str | None = None,
    only_vlm_done: bool = True,
    compact: bool = True,
    limit: int = 200,
) -> str:
    """List keyframe POI index for the loaded/active map.

    Prefer ``search_kf_poi(query)`` when looking for a named object — a full dump
    of hundreds of keyframes may be truncated in the model context.
    Default returns only ``vlm_done`` rows in compact form.
    """
    try:
        return ok_json(
            get_session().list_all_kf_poi(
                query=query,
                only_vlm_done=only_vlm_done,
                compact=compact,
                limit=limit,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("list_all_kf_poi failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def search_kf_poi(
    query: str,
    only_vlm_done: bool = True,
    limit: int = 80,
    offset: int = 0,
) -> str:
    """Return keyframe ids and object names for the agent to match.

    This does not filter by substring. ``records`` are ``{id, key_pois}``.
    The agent decides which ids mean ``query``, including synonyms such as
    电视 / 显示器 / tv. Page with ``offset`` when ``has_more`` is true.
    """
    try:
        return ok_json(
            get_session().search_kf_poi(
                query,
                only_vlm_done=only_vlm_done,
                limit=limit,
                offset=offset,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("search_kf_poi failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def get_kf_content(kf_ids: list[int]) -> str:
    """Fetch text/pose metadata for selected keyframe ids (no RGB/depth blobs)."""
    try:
        return ok_json(get_session().get_kf_content(kf_ids))
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_kf_content failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def get_pose_history(
    recent: int = 20,
    sample: int = 80,
    expected_turn: str | None = None,
) -> str:
    """Return historical poses plus left/right turn analysis.

    Poses are map-frame start_baselink (x, z, yaw_deg). ``recent_turn`` /
    ``last_turn`` classify the latest heading change: left means yaw increased
    (TURN_LEFT), right means yaw decreased (TURN_RIGHT). Pass
    ``expected_turn='left'|'right'|'around'|'straight'`` (or 左转/右转) to get
    ``instruction_match.matches`` for the current instruction turn.
    """
    try:
        return ok_json(
            get_session().get_pose_history(
                recent=int(recent),
                sample=int(sample),
                expected_turn=expected_turn,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_pose_history failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def get_nearest_map_keyframes(k: int = 4, include_rgb: bool = True):
    """Return the k nearest map keyframes to the current pose (default 4).

    For VLN recovery when lost / cannot find the next landmark: inspect nearby
    stored RGB views (and optional abstracts). Sorted by horizontal (x,z)
    distance, then yaw delta. ``k`` is clamped to 1..8.
    Prefer this over ``search_kf_poi`` / ``list_all_kf_poi`` during VLN.
    """
    try:
        payload = get_session().get_nearest_map_keyframes(
            _client_or_raise(),
            k=k,
            include_rgb=include_rgb,
        )
        rgbs = payload.pop("_rgbs", [])
        content: list[Any] = []
        if include_rgb:
            for jpeg in rgbs:
                if jpeg:
                    content.append(Image(data=jpeg, format="jpeg"))
        content.append(
            TextContent(
                type="text",
                text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            )
        )
        return content
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_nearest_map_keyframes failed")
        return _error_content(str(exc))


@mcp.tool()
def get_kf_rgb(kf_id: int):
    """Return the RGB JPEG for one map keyframe."""
    try:
        jpeg = get_session().get_kf_rgb_bytes(int(kf_id))
        meta = {"success": True, "kf_id": int(kf_id), "bytes": len(jpeg)}
        return [
            Image(data=jpeg, format="jpeg"),
            TextContent(
                type="text",
                text=json.dumps(meta, ensure_ascii=False, separators=(",", ":")),
            ),
        ]
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_kf_rgb failed")
        return _error_content(str(exc))


@mcp.tool()
def get_point3d_from_kf(kf_id: int, u: float, v: float) -> str:
    """Unproject a keyframe grounding point to start_baselink 3D + nav goal (x,z).

    ``(u,v)`` are VLM-native **[0,1000] normalized** coords on that keyframe RGB
    (not raw pixels). MCP denormalizes before depth unprojection.
    """
    try:
        return ok_json(get_session().get_point3d_from_kf(int(kf_id), float(u), float(v)))
    except Exception as exc:  # noqa: BLE001
        logger.exception("get_point3d_from_kf failed")
        return ok_json({"success": False, "error": str(exc)})


@mcp.tool()
def navigate_to_keyframe_point(
    kf_id: int,
    u: float,
    v: float,
    follow: bool = True,
    update_map: bool = False,
    max_actions: int = 500,
) -> str:
    """Unproject an object pixel in a stored keyframe, plan, and follow to face it.

    Designed for object-goal-mapped navigation without exposing low-level
    ``plan_to_pose`` / ``follow_path``. ``(u,v)`` are [0,1000] normalized coords
    on the keyframe RGB from ``get_kf_rgb``. Defaults to ``update_map=False``
    to keep the loaded scene map clean, and aligns heading toward the object.
    """
    try:
        return ok_json(
            get_session().navigate_to_keyframe_point(
                _client_or_raise(),
                int(kf_id),
                float(u),
                float(v),
                follow=bool(follow),
                update_map=bool(update_map),
                max_actions=int(max_actions),
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("navigate_to_keyframe_point failed")
        return ok_json(
            {
                "success": False,
                "error": str(exc),
                "fallback": "try another keyframe or get_point3d_from_kf",
            }
        )


MINIMAL_DISABLED_TOOLS = (
    "follow_path",
    "get_frontiers",
    "plan_to_frontier",
    "plan_to_pose",
)


def _apply_tool_filters(target_mcp: FastMCP | None = None) -> list[str]:
    target = target_mcp or mcp
    names: list[str] = []
    if os.environ.get("NAV_ROBOT_MINIMAL_TOOLS", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        names.extend(MINIMAL_DISABLED_TOOLS)
    for raw in os.environ.get("NAV_ROBOT_DISABLE_TOOLS", "").split(","):
        name = raw.strip()
        if name:
            names.append(name)
    removed: list[str] = []
    for name in dict.fromkeys(names):
        try:
            target.remove_tool(name)
        except Exception:  # noqa: BLE001
            logger.debug("tool filter: skipping %s", name, exc_info=True)
        else:
            removed.append(name)
    return removed


def _parse_ro_binds(values: list[str] | None) -> tuple[tuple[str, str], ...]:
    binds: list[tuple[str, str]] = []
    for raw in values or []:
        text = str(raw).strip()
        if not text:
            continue
        if ":" in text:
            src, dst = text.split(":", 1)
        else:
            src, dst = text, text
        src = src.strip()
        dst = dst.strip()
        if not src or not dst:
            raise ValueError(f"Invalid --coding-ro-bind value: {raw!r} (expected SRC[:DST])")
        binds.append((src, dst))
    return tuple(binds)


def _env_coding_default() -> bool:
    mode = os.environ.get("NAV_ROBOT_AGENT_MODE", "").strip().lower()
    if mode == "coding":
        return True
    if mode == "mcp":
        return False
    raw = os.environ.get("NAV_ROBOT_ENABLE_CODING", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def register_coding_tools(
    target_mcp: FastMCP,
    manager: PersistentPythonSandboxManager,
) -> None:
    """Register persistent bwrap-sandboxed Python tools on ``target_mcp``."""
    existing = {getattr(t, "name", "") for t in target_mcp._tool_manager.list_tools()}  # noqa: SLF001

    if "run_python" not in existing:
        @target_mcp.tool()
        def run_python(
            code: str,
            session_id: str = "default",
            timeout_s: float | None = None,
            reset: bool = False,
        ) -> str:
            """Execute Python in a persistent bubblewrap-sandboxed kernel.

            Variables, imports, and functions persist across calls within the same
            ``session_id``, and files under ``/workspace`` persist on disk. Network
            access and host files outside ``/workspace`` are isolated.
            """
            return ok_json(
                manager.run(
                    code,
                    session_id=session_id,
                    timeout_s=timeout_s,
                    reset=reset,
                )
            )

    if "reset_python" not in existing:
        @target_mcp.tool()
        def reset_python(
            session_id: str = "default",
            clear_files: bool = False,
        ) -> str:
            """Restart the persistent Python kernel for ``session_id``.

            Set ``clear_files=True`` to also remove files inside ``/workspace``.
            """
            return ok_json(
                manager.reset(session_id=session_id, clear_files=clear_files)
            )

    if "list_workspace_files" not in existing:
        @target_mcp.tool()
        def list_workspace_files(session_id: str = "default") -> str:
            """List files stored in the sandbox ``/workspace`` for ``session_id``."""
            return ok_json(manager.list_files(session_id=session_id))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mcp_vlnce")
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default=os.environ.get("NAV_ROBOT_MCP_TRANSPORT", "stdio"),
    )
    parser.add_argument("--host", default=os.environ.get("NAV_ROBOT_MCP_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("NAV_ROBOT_MCP_PORT", "8767")),
    )
    parser.add_argument(
        "--vlnce-url",
        default=os.environ.get("VLNCE_SERVER_URL", "http://127.0.0.1:18765"),
        help="Base URL of the py36 VLNCE HTTP server",
    )
    parser.add_argument(
        "--map-root",
        default=os.environ.get("NAV_ROBOT_MAP_ROOT", "maps"),
        help="Root directory for per-scene maps (MAP_ROOT/<scene_id>/map_memory.db)",
    )
    parser.add_argument(
        "--debug-host",
        default=os.environ.get("NAV_ROBOT_MAP_DEBUG_HOST", "127.0.0.1"),
        help="Host for map occupancy debug HTTP (0.0.0.0 ok; empty disables)",
    )
    parser.add_argument(
        "--debug-port",
        type=int,
        default=int(os.environ.get("NAV_ROBOT_MAP_DEBUG_PORT", "8768")),
        help="Port for map debug HTTP (/occ.png); 0 disables",
    )
    parser.add_argument(
        "--vlm-host",
        default=os.environ.get("NAV_ROBOT_VLM_HOST")
        or os.environ.get("NAV_ROBOT_PROVIDER_URL")
        or "",
        help="OpenAI-compatible VLM base URL for keyframe enrichment",
    )
    parser.add_argument(
        "--vlm-model",
        default=os.environ.get("NAV_ROBOT_VLM_MODEL")
        or os.environ.get("NAV_ROBOT_MODEL")
        or "",
        help="VLM model id for keyframe enrichment",
    )
    parser.add_argument(
        "--vlm-api-key",
        default=os.environ.get("NAV_ROBOT_VLM_API_KEY")
        or os.environ.get("NAV_ROBOT_API_KEY")
        or "",
        help="API key for mapping VLM (or set NAV_ROBOT_VLM_API_KEY)",
    )
    env_vlm_mem = os.environ.get("NAV_ROBOT_ENABLE_VLM_MEMORY", "1").strip().lower()
    parser.add_argument(
        "--enable-vlm-memory",
        action=argparse.BooleanOptionalAction,
        default=env_vlm_mem not in {"0", "false", "no", "off"},
        help=(
            "Allow async VLM keyframe enrichment (default on). "
            "Use --no-enable-vlm-memory to hard-disable for this process "
            "(also via NAV_ROBOT_ENABLE_VLM_MEMORY=0)."
        ),
    )
    parser.add_argument(
        "--enable-coding",
        action=argparse.BooleanOptionalAction,
        default=_env_coding_default(),
        help=(
            "Expose persistent bwrap-sandboxed Python MCP tools (coding mode). "
            "Default off (pure MCP mode). Also controlled by NAV_ROBOT_AGENT_MODE=coding."
        ),
    )
    parser.add_argument(
        "--coding-workspace-root",
        default=str(default_coding_workspace_root()),
        help="Host root directory for per-session sandbox /workspace mounts.",
    )
    parser.add_argument(
        "--coding-timeout-s",
        type=float,
        default=float(os.environ.get("NAV_ROBOT_CODING_TIMEOUT_S", "30")),
        help="Default per-call timeout (seconds) for run_python.",
    )
    parser.add_argument(
        "--coding-memory-mb",
        type=int,
        default=int(os.environ.get("NAV_ROBOT_CODING_MEMORY_MB", "1024")),
        help="Memory limit (RLIMIT_AS, MB) inside the sandbox Python kernel.",
    )
    parser.add_argument(
        "--coding-idle-ttl-s",
        type=float,
        default=float(os.environ.get("NAV_ROBOT_CODING_IDLE_TTL_S", "600")),
        help="Idle seconds before a persistent Python kernel is reaped.",
    )
    parser.add_argument(
        "--coding-ro-bind",
        action="append",
        default=None,
        help="Extra read-only bind mount SRC[:DST] exposed inside coding sandbox (repeatable).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    args = build_parser().parse_args(argv)
    os.environ["VLNCE_SERVER_URL"] = args.vlnce_url
    os.environ["NAV_ROBOT_MAP_ROOT"] = args.map_root
    global _client, _sandbox_manager
    _client = VlnceClient(args.vlnce_url)
    reset_local_state()
    if args.enable_coding:
        _sandbox_manager = PersistentPythonSandboxManager(
            SandboxConfig(
                workspace_root=Path(args.coding_workspace_root).expanduser().resolve(),
                default_timeout_s=float(args.coding_timeout_s),
                memory_mb=int(args.coding_memory_mb),
                idle_ttl_s=float(args.coding_idle_ttl_s),
                ro_binds=_parse_ro_binds(args.coding_ro_bind),
            )
        )
        register_coding_tools(mcp, _sandbox_manager)
        logger.info(
            "Agent mode=coding (persistent bwrap Python tools enabled, workspace_root=%s)",
            _sandbox_manager.config.workspace_root,
        )
        print(
            f"[mcp_vlnce] mode=coding workspace_root={_sandbox_manager.config.workspace_root}",
            flush=True,
        )
    else:
        _sandbox_manager = None
        logger.info("Agent mode=mcp (pure MCP mode; coding tools disabled)")
        print("[mcp_vlnce] mode=mcp", flush=True)
    session = get_session()
    session.configure_root(args.map_root)
    mem = session.configure_vlm_memory_allowed(bool(args.enable_vlm_memory))
    logger.info(
        "Mapping VLM memory allowed=%s",
        mem.get("vlm_memory_allowed"),
    )
    print(
        f"[mcp_vlnce] vlm-memory {'on' if mem.get('vlm_memory_allowed') else 'OFF'}",
        flush=True,
    )
    if args.vlm_host or args.vlm_model or args.vlm_api_key:
        vlm = session.configure_vlm(
            host=args.vlm_host or None,
            model=args.vlm_model or None,
            api_key=args.vlm_api_key or None,
        )
        logger.info(
            "Mapping VLM configured model=%s host=%s",
            vlm.get("vlm_model"),
            vlm.get("vlm_host"),
        )
    if args.debug_port > 0 and args.debug_host:
        debug_url = session.start_debug(host=args.debug_host, port=args.debug_port)
        if debug_url:
            logger.info("Map debug UI at %s", debug_url)
            print(f"[mcp_vlnce] map-debug {debug_url}", flush=True)
    removed = _apply_tool_filters()
    if removed:
        print(f"[mcp_vlnce] disabled tools: {', '.join(removed)}", flush=True)
    try:
        if args.transport in {"sse", "streamable-http"}:
            mcp.settings.host = args.host
            mcp.settings.port = args.port
            path = (
                mcp.settings.sse_path
                if args.transport == "sse"
                else mcp.settings.streamable_http_path
            )
            url = f"http://{args.host}:{args.port}{path}"
            logger.info("VLNCE MCP listening at %s (%s)", url, args.transport)
            print(f"[mcp_vlnce] {args.transport} {url}", flush=True)
            mcp.run(transport=args.transport)
        else:
            mcp.run(transport="stdio")
    finally:
        if _sandbox_manager is not None:
            _sandbox_manager.close_all()
        session.stop_debug()
        if _client is not None:
            _client.close()


if __name__ == "__main__":
    main()
