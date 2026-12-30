"""HTTP bridge for VLNCEEnv (intended for the py36 / habitat conda env)."""

import argparse
import base64
import io
import json
import logging
import os
import threading
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

from .dataset import (
    DEFAULT_EPISODES_JSON,
    DEFAULT_SCENES_DIR,
    load_episode,
    map_scene_id,
)
from .dump import TrajectoryDumper, make_dump_dir
from .env import ACTIONS, VLNCEEnv
from .navmesh import default_navmesh_cache_dir, ensure_navmeshes_for_episodes

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18765
DEFAULT_DUMP_ROOT = os.environ.get("VLNCE_DUMP_ROOT", "./vlnce_dumps")
MAX_ACTIONS = 20

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


class EnvSession(object):
    """Single-env session with optional trajectory dump."""

    def __init__(self, dump_root=DEFAULT_DUMP_ROOT, dump_enabled=True, navmesh_cache_dir=None):
        # type: (str, bool, Optional[str]) -> None
        self.dump_root = dump_root
        self.dump_enabled_default = dump_enabled
        self.navmesh_cache_dir = navmesh_cache_dir
        self.lock = threading.Lock()
        self.env = None  # type: Optional[VLNCEEnv]
        self.dumper = None  # type: Optional[TrajectoryDumper]
        self.dump_dir = None  # type: Optional[str]

    def close(self):
        # type: () -> None
        if self.env is not None:
            self.env.close()
            self.env = None
        self.dumper = None
        self.dump_dir = None

    def reset(self, body):
        # type: (Dict[str, Any]) -> Dict[str, Any]
        episode_id = body.get("episode_id")
        if episode_id is None or str(episode_id).strip() == "":
            raise ValueError("episode_id is required")

        episodes_json = body.get("episodes_json", DEFAULT_EPISODES_JSON)
        scenes_dir = body.get("scenes_dir", DEFAULT_SCENES_DIR)
        width = int(body.get("width", 640))
        height = int(body.get("height", 480))
        gpu_device_id = int(body.get("gpu_device_id", 0))
        dump_enabled = bool(body.get("dump", self.dump_enabled_default))
        dump_dir = body.get("dump_dir") or None
        panoramic = body.get("panoramic")
        if panoramic is not None:
            panoramic = bool(panoramic)

        episode = load_episode(
            episode_id,
            episodes_json=episodes_json,
            scenes_dir=scenes_dir,
        )
        self.close()
        self.env = VLNCEEnv(
            episode,
            width=width,
            height=height,
            gpu_device_id=gpu_device_id,
            navmesh_cache_dir=self.navmesh_cache_dir,
            panoramic=panoramic,
        )
        obs = self.env.get_observation()

        if dump_enabled:
            self.dump_dir = make_dump_dir(
                self.dump_root, episode.episode_id, dump_dir=dump_dir
            )
            self.dumper = TrajectoryDumper(self.dump_dir)
            self.dumper.write_meta(
                {
                    "episode_id": episode.episode_id,
                    "trajectory_id": episode.trajectory_id,
                    "scene_id": episode.scene_id,
                    "map_scene_id": map_scene_id(episode.scene_id),
                    "scene_path": episode.scene_path,
                    "instruction": episode.instruction_text,
                    "start_position": list(episode.start_position),
                    "start_rotation": list(episode.start_rotation),
                    "goal_position": list(episode.goal_position),
                    "success_radius": episode.success_radius,
                    "width": width,
                    "height": height,
                }
            )
            self.dumper.append(action="RESET", obs=obs)
        else:
            self.dump_dir = None
            self.dumper = None

        payload = _agent_safe_obs(obs, include_rgb=True)
        payload["ok"] = True
        payload["dump_dir"] = self.dump_dir
        return payload

    def require_env(self):
        # type: () -> VLNCEEnv
        if self.env is None:
            raise RuntimeError("No episode loaded. POST /reset first.")
        return self.env

    def instruction(self):
        # type: () -> Dict[str, Any]
        env = self.require_env()
        ep = env.episode
        return {
            "ok": True,
            "episode_id": ep.episode_id,
            "trajectory_id": ep.trajectory_id,
            "scene_id": ep.scene_id,
            "map_scene_id": map_scene_id(ep.scene_id),
            "instruction": ep.instruction_text,
            "object_category": ep.object_category,
        }

    def episode_info(self):
        # type: () -> Dict[str, Any]
        """Lightweight episode metadata for map tools / agents."""
        env = self.require_env()
        ep = env.episode
        return {
            "ok": True,
            "episode_id": ep.episode_id,
            "trajectory_id": ep.trajectory_id,
            "scene_id": ep.scene_id,
            "map_scene_id": map_scene_id(ep.scene_id),
            "scene_path": ep.scene_path,
            "instruction": ep.instruction_text,
            "success_radius": float(ep.success_radius),
            "geodesic_distance": ep.geodesic_distance,
            "start_position": [float(x) for x in list(ep.start_position)],
            "start_rotation": [float(x) for x in list(ep.start_rotation)],
            "goal_position": [float(x) for x in list(ep.goal_position)],
            "object_category": ep.object_category,
        }

    def observation(self):
        # type: () -> Dict[str, Any]
        obs = self.require_env().get_observation()
        payload = _agent_safe_obs(obs, include_rgb=True)
        payload["ok"] = True
        payload["dump_dir"] = self.dump_dir
        return payload

    def depth(self):
        # type: () -> Dict[str, Any]
        obs = self.require_env().get_observation()
        payload = _agent_safe_obs(obs, include_rgb=False, include_depth=True)
        payload["ok"] = True
        payload["dump_dir"] = self.dump_dir
        return payload

    def full_observation(self):
        # type: () -> Dict[str, Any]
        env = self.require_env()
        obs = env.get_observation()
        payload = _agent_safe_obs(obs, include_rgb=True, include_depth=True)
        payload["camera_intrinsics"] = env.get_camera_intrinsics()
        payload["ok"] = True
        payload["dump_dir"] = self.dump_dir
        return payload

    def status(self):
        # type: () -> Dict[str, Any]
        env = self.require_env()
        obs = env.get_observation()
        ep = env.episode
        return {
            "ok": True,
            "episode_id": ep.episode_id,
            "trajectory_id": ep.trajectory_id,
            "scene_id": ep.scene_id,
            "map_scene_id": map_scene_id(ep.scene_id),
            "steps": int(obs["steps"]),
            "done": bool(obs["done"]),
            "success": bool(obs["success"]),
            "position": [float(x) for x in np.asarray(obs["position"]).tolist()],
            "rotation": [float(x) for x in list(obs["rotation"])],
            "yaw": float(obs["yaw"]),
            "goal_position": [float(x) for x in list(ep.goal_position)],
            "success_radius": float(ep.success_radius),
            "euclidean_to_goal": float(obs["euclidean_to_goal"]),
            "geodesic_to_goal": (
                None
                if obs["geodesic_to_goal"] is None
                else float(obs["geodesic_to_goal"])
            ),
            "dump_dir": self.dump_dir,
        }

    def step(self, body):
        # type: (Dict[str, Any]) -> Dict[str, Any]
        actions = _parse_actions(body)
        env = self.require_env()
        executed = []  # type: List[str]
        skipped = []  # type: List[str]
        obs = env.get_observation()
        already_done = bool(obs["done"])
        action_observations = []
        early_stop_reason = None
        early_stop_on_block = os.environ.get("VLNCE_EARLY_STOP_ON_BLOCK", "0") == "1"

        for action in actions:
            if already_done or obs["done"] or early_stop_reason:
                skipped.append(action)
                if self.dumper is not None:
                    self.dumper.append(action=action, obs=obs, skipped=True)
                continue
            previous_position = obs["position"]
            previous_yaw = float(obs["yaw"])
            obs, _reward, done, _info = env.step(action)
            executed.append(action)
            already_done = bool(done)
            action_obs = {
                "steps": int(obs["steps"]),
                "position": [float(x) for x in obs["position"]],
                "rotation": [float(x) for x in obs["rotation"]],
                "previous_position": [float(x) for x in previous_position],
            }
            action_observations.append(action_obs)
            if self.dumper is not None:
                self.dumper.append(action=action, obs=obs)
            if action == "MOVE_FORWARD":
                moved = float(np.linalg.norm(
                    np.asarray(obs["position"], dtype=np.float32)
                    - np.asarray(previous_position, dtype=np.float32)
                ))
                turned = abs(float(obs["yaw"]) - previous_yaw) > 0.1
                # A small slide along a wall is still useful progress. Stop only
                # when the attempted forward step made almost no motion at all.
                if early_stop_on_block and moved < 0.05 and not turned and not done:
                    early_stop_reason = "forward_blocked"

        payload = _agent_safe_obs(obs, include_rgb=True)
        payload.update(
            {
                "ok": True,
                "actions_requested": actions,
                "actions_executed": executed,
                "actions_skipped": skipped,
                "action_observations": action_observations,
                "early_stop_reason": early_stop_reason,
                "dump_dir": self.dump_dir,
            }
        )
        return payload


SESSION = EnvSession()


def _parse_actions(body):
    # type: (Dict[str, Any]) -> List[str]
    if body.get("actions") is not None:
        raw = body["actions"]
        if not isinstance(raw, list) or not raw:
            raise ValueError("actions must be a non-empty list")
        actions = [str(a).strip().upper() for a in raw]
    else:
        action = body.get("action")
        if action is None:
            raise ValueError("provide actions=[...] or action + optional repeat")
        repeat = int(body.get("repeat", 1))
        if repeat < 1:
            raise ValueError("repeat must be >= 1")
        actions = [str(action).strip().upper()] * repeat

    if len(actions) > MAX_ACTIONS:
        raise ValueError("at most {} actions per request".format(MAX_ACTIONS))
    for action in actions:
        if action not in ACTIONS:
            raise ValueError(
                "Unknown action {!r}. Expected one of {}".format(action, ACTIONS)
            )
    return actions


def _encode_rgb(rgb):
    # type: (np.ndarray) -> Tuple[str, str, int, int]
    if Image is None:
        raise RuntimeError("Pillow is required to encode RGB observations")
    arr = rgb.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    height, width = int(arr.shape[0]), int(arr.shape[1])
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return encoded, "jpeg", width, height


def _encode_depth(depth):
    # type: (np.ndarray) -> Tuple[str, str, int, int]
    """Encode metric depth (meters) as little-endian float32 raw bytes + base64."""
    arr = np.asarray(depth, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(
            "depth must be HxW or HxWx1, got shape {}".format(arr.shape)
        )
    height, width = int(arr.shape[0]), int(arr.shape[1])
    encoded = base64.b64encode(arr.tobytes()).decode("ascii")
    return encoded, "float32", width, height


def _agent_safe_obs(obs, include_rgb=True, include_depth=False):
    # type: (Dict[str, Any], bool, bool) -> Dict[str, Any]
    scene_id = obs.get("scene_id")
    payload = {
        "episode_id": obs["episode_id"],
        "trajectory_id": obs.get("trajectory_id"),
        "scene_id": scene_id,
        "map_scene_id": obs.get("map_scene_id")
        or (map_scene_id(scene_id) if scene_id else None),
        "steps": int(obs["steps"]),
        "done": bool(obs["done"]),
        "position": [float(x) for x in np.asarray(obs["position"]).tolist()],
        "rotation": [float(x) for x in list(obs["rotation"])],
        "yaw": float(obs["yaw"]),
    }
    if include_rgb:
        rgb_b64, fmt, width, height = _encode_rgb(obs["rgb"])
        payload["rgb_base64"] = rgb_b64
        payload["rgb_format"] = fmt
        payload["width"] = width
        payload["height"] = height
    if include_depth:
        depth_b64, fmt, width, height = _encode_depth(obs["depth"])
        payload["depth_base64"] = depth_b64
        payload["depth_format"] = fmt
        payload["depth_dtype"] = "float32"
        payload["depth_unit"] = "meter"
        if "width" not in payload:
            payload["width"] = width
            payload["height"] = height
    if obs.get("views"):
        payload["views"] = [
            _encode_view(
                view,
                include_rgb=include_rgb,
                include_depth=include_depth,
            )
            for view in obs["views"]
        ]
    return payload


def _encode_view(view, include_rgb=True, include_depth=False):
    # type: (Dict[str, Any], bool, bool) -> Dict[str, Any]
    encoded = {
        "view_index": int(view.get("view_index", 0)),
        "name": view.get("name"),
        "yaw_offset_deg": float(view.get("yaw_offset_deg", 0.0)),
    }
    width = None
    height = None
    if include_rgb:
        rgb_b64, fmt, width, height = _encode_rgb(view["rgb"])
        encoded["rgb_base64"] = rgb_b64
        encoded["rgb_format"] = fmt
        encoded["width"] = width
        encoded["height"] = height
    if include_depth:
        depth_b64, fmt, depth_width, depth_height = _encode_depth(view["depth"])
        encoded["depth_base64"] = depth_b64
        encoded["depth_format"] = fmt
        encoded["depth_dtype"] = "float32"
        encoded["depth_unit"] = "meter"
        if width is None:
            encoded["width"] = depth_width
            encoded["height"] = depth_height
    return encoded


def _json_response(handler, status, payload):
    # type: (BaseHTTPRequestHandler, int, Dict[str, Any]) -> None
    data = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _read_json(handler):
    # type: (BaseHTTPRequestHandler) -> Dict[str, Any]
    length = int(handler.headers.get("Content-Length", "0") or 0)
    raw = handler.rfile.read(length) if length > 0 else b"{}"
    if not raw:
        return {}
    return json.loads(raw.decode("utf-8"))


class VlnceHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        logger.info("%s - " + fmt, self.address_string(), *args)

    def do_GET(self):
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            with SESSION.lock:
                if path == "/health":
                    ep = None if SESSION.env is None else SESSION.env.episode
                    payload = {
                        "ok": True,
                        "episode_loaded": SESSION.env is not None,
                        "episode_id": None if ep is None else ep.episode_id,
                        "scene_id": None if ep is None else ep.scene_id,
                        "map_scene_id": (
                            None if ep is None else map_scene_id(ep.scene_id)
                        ),
                        "dump_dir": SESSION.dump_dir,
                        "implementation": "motion_feedback_v1",
                    }
                    _json_response(self, 200, payload)
                    return
                if path == "/instruction":
                    _json_response(self, 200, SESSION.instruction())
                    return
                if path == "/episode_info":
                    _json_response(self, 200, SESSION.episode_info())
                    return
                if path == "/observation":
                    _json_response(self, 200, SESSION.observation())
                    return
                if path == "/depth":
                    _json_response(self, 200, SESSION.depth())
                    return
                if path == "/full_observation":
                    _json_response(self, 200, SESSION.full_observation())
                    return
                if path == "/status":
                    _json_response(self, 200, SESSION.status())
                    return
            _json_response(self, 404, {"ok": False, "error": "not found: " + path})
        except Exception as exc:
            logger.exception("GET %s failed", path)
            _json_response(
                self,
                400,
                {"ok": False, "error": str(exc), "traceback": traceback.format_exc()},
            )

    def do_POST(self):
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            body = _read_json(self)
            with SESSION.lock:
                if path == "/reset":
                    _json_response(self, 200, SESSION.reset(body))
                    return
                if path == "/step":
                    _json_response(self, 200, SESSION.step(body))
                    return
            _json_response(self, 404, {"ok": False, "error": "not found: " + path})
        except Exception as exc:
            logger.exception("POST %s failed", path)
            _json_response(
                self,
                400,
                {"ok": False, "error": str(exc), "traceback": traceback.format_exc()},
            )


def build_parser():
    # type: () -> argparse.ArgumentParser
    p = argparse.ArgumentParser(description="VLNCE HTTP server (py36 / habitat)")
    p.add_argument("--host", default=os.environ.get("VLNCE_HOST", DEFAULT_HOST))
    p.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("VLNCE_PORT", str(DEFAULT_PORT))),
    )
    p.add_argument(
        "--dump-root",
        default=os.environ.get("VLNCE_DUMP_ROOT", DEFAULT_DUMP_ROOT),
    )
    p.add_argument(
        "--no-dump",
        action="store_true",
        help="Disable trajectory dumps unless /reset sets dump=true",
    )
    p.add_argument(
        "--episodes-json",
        default=os.environ.get("VLNCE_EPISODES_JSON", DEFAULT_EPISODES_JSON),
        help="Episodes JSON checked for missing .navmesh on startup",
    )
    p.add_argument(
        "--scenes-dir",
        default=os.environ.get("VLNCE_SCENES_DIR", DEFAULT_SCENES_DIR),
        help="Scenes root directory checked for missing .navmesh on startup",
    )
    p.add_argument(
        "--navmesh-cache-dir",
        default=default_navmesh_cache_dir(),
        help="Fallback cache directory when scene directory is read-only",
    )
    p.add_argument(
        "--skip-navmesh-check",
        action="store_true",
        default=os.environ.get("VLNCE_SKIP_NAVMESH_CHECK", "0").lower()
        in ("1", "true", "yes", "on"),
        help="Skip startup batch navmesh check (per-GLB check on /reset remains active)",
    )
    return p


def _split_episodes_arg(value):
    # type: (Optional[str]) -> List[str]
    if not value:
        return []
    return [part.strip() for part in str(value).split(os.pathsep) if part.strip()]


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    if not args.skip_navmesh_check:
        episodes_jsons = _split_episodes_arg(args.episodes_json)
        existing_jsons = [p for p in episodes_jsons if os.path.isfile(p)]
        if existing_jsons:
            result = ensure_navmeshes_for_episodes(
                episodes_jsons=existing_jsons,
                scenes_dir=args.scenes_dir,
                cache_dir=args.navmesh_cache_dir,
                skip_missing=True,
            )
            if result["missing_scenes"]:
                logger.warning(
                    "Navmesh check skipped %d missing scene GLB(s) under %s: %s",
                    len(result["missing_scenes"]),
                    args.scenes_dir,
                    ", ".join(result["missing_scenes"]),
                )
            logger.info(
                "Navmesh startup check: checked=%d existing=%d extracted=%d missing_scenes=%d",
                len(result["scenes"]),
                len(result["existing"]),
                len(result["extracted"]),
                len(result["missing_scenes"]),
            )
        else:
            logger.warning(
                "Skipping startup navmesh check; episodes JSON not found: %s",
                args.episodes_json,
            )
    global SESSION
    SESSION = EnvSession(
        dump_root=args.dump_root,
        dump_enabled=not args.no_dump,
        navmesh_cache_dir=args.navmesh_cache_dir,
    )
    server = HTTPServer((args.host, args.port), VlnceHandler)
    logger.info(
        "VLNCE server listening on http://%s:%s (dump_root=%s)",
        args.host,
        args.port,
        args.dump_root,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("shutting down")
    finally:
        SESSION.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
