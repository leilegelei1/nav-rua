
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .dataset import Episode, map_scene_id
from .navmesh import ensure_sim_navmesh

try:
    import habitat_sim
    from habitat_sim.agent import ActionSpec, ActuationSpec
    from habitat_sim.utils.common import quat_from_coeffs, quat_to_coeffs
except Exception as exc:  # pragma: no cover
    habitat_sim = None
    ActionSpec = None
    ActuationSpec = None
    quat_from_coeffs = None
    quat_to_coeffs = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


ACTIONS = ("STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT")

# (view_index, name, yaw_offset_deg, rgb_sensor_uuid, depth_sensor_uuid)
# Habitat: +Y up, forward=-Z, right=+X. Rotation about +Y by yaw maps
# forward to Ry(yaw)*[0,0,-1] = [-sin(yaw), 0, -cos(yaw)].
PANORAMIC_VIEWS = (
    (0, "front", 0.0, "rgb", "depth"),
    (1, "right", -90.0, "rgb_right", "depth_right"),
    (2, "back", 180.0, "rgb_back", "depth_back"),
    (3, "left", 90.0, "rgb_left", "depth_left"),
)


def panoramic_from_env() -> bool:
    return os.environ.get("VLNCE_PANORAMIC", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def yaw_from_quat_xyzw(rotation: List[float]) -> float:
    """Yaw (rad) around +Y for Habitat agent forward (-Z)."""
    forward = Rotation.from_quat(rotation).apply([0.0, 0.0, -1.0])
    return float(math.atan2(-forward[0], -forward[2]))


def _require_habitat_sim() -> None:
    if habitat_sim is None:
        raise RuntimeError(
            "habitat_sim is not available in this Python. "
            "Activate the vlnce conda env first.\n"
            "Original import error: {}".format(_IMPORT_ERROR)
        )


def _make_sensor(
    uuid: str,
    sensor_type: "habitat_sim.SensorType",
    *,
    width: int,
    height: int,
    sensor_height: float,
    hfov: float,
    orientation: Optional[List[float]] = None,
) -> "habitat_sim.SensorSpec":
    spec = habitat_sim.SensorSpec()
    spec.uuid = uuid
    spec.sensor_type = sensor_type
    spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    spec.resolution = [height, width]
    spec.position = [0.0, sensor_height, 0.0]
    spec.parameters["hfov"] = str(int(hfov))
    if orientation is not None:
        spec.orientation = list(orientation)
    return spec


def make_sim_config(
    scene_path: str,
    *,
    width: int = 640,
    height: int = 480,
    hfov: float = 90.0,
    sensor_height: float = 1.25,
    forward_step: float = 0.25,
    turn_angle: float = 15.0,
    gpu_device_id: int = 0,
    panoramic: bool = False,
) -> "habitat_sim.Configuration":
    _require_habitat_sim()

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = scene_path
    sim_cfg.gpu_device_id = gpu_device_id

    rgb = _make_sensor(
        "rgb",
        habitat_sim.SensorType.COLOR,
        width=width,
        height=height,
        sensor_height=sensor_height,
        hfov=hfov,
    )
    depth = _make_sensor(
        "depth",
        habitat_sim.SensorType.DEPTH,
        width=width,
        height=height,
        sensor_height=sensor_height,
        hfov=hfov,
    )

    sensors = [rgb, depth]
    if panoramic:
        for _idx, _name, yaw_offset_deg, rgb_uuid, depth_uuid in PANORAMIC_VIEWS:
            if _idx == 0:
                continue
            orientation = [0.0, math.radians(yaw_offset_deg), 0.0]
            sensors.append(
                _make_sensor(
                    rgb_uuid,
                    habitat_sim.SensorType.COLOR,
                    width=width,
                    height=height,
                    sensor_height=sensor_height,
                    hfov=hfov,
                    orientation=orientation,
                )
            )
            sensors.append(
                _make_sensor(
                    depth_uuid,
                    habitat_sim.SensorType.DEPTH,
                    width=width,
                    height=height,
                    sensor_height=sensor_height,
                    hfov=hfov,
                    orientation=orientation,
                )
            )

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = sensors
    agent_cfg.action_space = {
        "MOVE_FORWARD": ActionSpec(
            "move_forward", ActuationSpec(amount=forward_step)
        ),
        "TURN_LEFT": ActionSpec(
            "turn_left", ActuationSpec(amount=turn_angle)
        ),
        "TURN_RIGHT": ActionSpec(
            "turn_right", ActuationSpec(amount=turn_angle)
        ),
    }
    return habitat_sim.Configuration(sim_cfg, [agent_cfg])


def camera_intrinsics_from_hfov(
    width: int,
    height: int,
    hfov_deg: float = 90.0,
    sensor_height: float = 1.25,
) -> Dict[str, Any]:
    """Pinhole K from Habitat-style horizontal FOV (square pixels)."""
    width = int(width)
    height = int(height)
    hfov_rad = math.radians(float(hfov_deg))
    fx = float(width) / (2.0 * math.tan(hfov_rad / 2.0))
    fy = fx
    cx = float(width) / 2.0
    cy = float(height) / 2.0
    return {
        "width": width,
        "height": height,
        "hfov_deg": float(hfov_deg),
        "sensor_height": float(sensor_height),
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "K": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
    }


class VLNCEEnv:
    """Minimal VLN-CE continuous env around Habitat-Sim 0.1.7."""

    def __init__(
        self,
        episode: Episode,
        *,
        width: int = 640,
        height: int = 480,
        hfov: float = 90.0,
        sensor_height: float = 1.25,
        gpu_device_id: int = 0,
        navmesh_cache_dir: Optional[str] = None,
        panoramic: Optional[bool] = None,
    ) -> None:
        _require_habitat_sim()
        self.episode = episode
        self.width = int(width)
        self.height = int(height)
        self.hfov = float(hfov)
        self.sensor_height = float(sensor_height)
        self.panoramic = (
            panoramic_from_env() if panoramic is None else bool(panoramic)
        )
        self._done = False
        self._steps = 0
        # Cached RGB/depth (+pose/metrics) from the last reset/step render.
        # Repeated /observation and /full_observation reuse this — no re-render.
        self._obs_cache: Optional[Dict[str, Any]] = None
        self._nearest_cache = None  # type: Optional[Tuple[List[float], float, Optional[float], float]]
        self._nearest_cache_key = None
        self._objectnav_points_cache = None
        self.sim = habitat_sim.Simulator(
            make_sim_config(
                episode.scene_path,
                width=width,
                height=height,
                hfov=hfov,
                sensor_height=sensor_height,
                gpu_device_id=gpu_device_id,
                panoramic=self.panoramic,
            )
        )
        self.navmesh_path = ensure_sim_navmesh(
            self.sim,
            episode.scene_path,
            cache_dir=navmesh_cache_dir,
            habitat_sim_mod=habitat_sim,
        )
        self.reset()

    def get_camera_intrinsics(self) -> Dict[str, Any]:
        return camera_intrinsics_from_hfov(
            self.width,
            self.height,
            self.hfov,
            sensor_height=self.sensor_height,
        )

    def close(self) -> None:
        if getattr(self, "sim", None) is not None:
            self.sim.close()
            self.sim = None

    def __enter__(self) -> "VLNCEEnv":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def reset(self) -> Dict[str, Any]:
        agent_state = habitat_sim.AgentState()
        agent_state.position = np.array(
            self.episode.start_position, dtype=np.float32
        )
        # VLN-CE stores quaternion as [x, y, z, w]
        agent_state.rotation = quat_from_coeffs(self.episode.start_rotation)
        self.sim.initialize_agent(0, agent_state)
        self._done = False
        self._steps = 0
        self._obs_cache = None
        self._nearest_cache = None
        self._nearest_cache_key = None
        self._objectnav_points_cache = None
        return self._render_observation()

    def get_agent_position(self) -> np.ndarray:
        return np.array(
            self.sim.get_agent(0).get_state().position, dtype=np.float32
        )

    def get_agent_rotation(self) -> List[float]:
        """Return quaternion as [x, y, z, w]."""
        rotation = self.sim.get_agent(0).get_state().rotation
        coeffs = quat_to_coeffs(rotation)
        return [float(coeffs[0]), float(coeffs[1]), float(coeffs[2]), float(coeffs[3])]

    def get_agent_yaw(self) -> float:
        return yaw_from_quat_xyzw(self.get_agent_rotation())

    def _geodesic_to_point(self, point: List[float]) -> Optional[float]:
        pathfinder = self.sim.pathfinder
        if pathfinder is None or not pathfinder.is_loaded:
            return None
        path = habitat_sim.ShortestPath()
        path.requested_start = self.get_agent_position()
        path.requested_end = np.array(point, dtype=np.float32)
        found = pathfinder.find_path(path)
        if not found:
            return None
        return float(path.geodesic_distance)

    def _euclidean_to_point(self, point: List[float]) -> float:
        pos = self.get_agent_position()
        goal = np.array(point, dtype=np.float32)
        return float(np.linalg.norm(pos - goal))

    def _objectnav_success_points(self, goal: Dict[str, Any]) -> List[List[float]]:
        points = []  # type: List[List[float]]
        obj = goal.get("object_position")
        if obj:
            points.append([float(x) for x in list(obj)[:3]])
        for view in goal.get("view_points") or []:
            if isinstance(view, dict):
                pos = view.get("position") or (view.get("agent_state") or {}).get("position")
            else:
                pos = view
            if pos:
                points.append([float(x) for x in list(pos)[:3]])
        if goal.get("position"):
            points.append([float(x) for x in list(goal.get("position"))[:3]])
        if not points:
            points.append([float(x) for x in list(self.episode.goal_position)])
        return points

    def _nearest_goal(self) -> Tuple[List[float], float, Optional[float], float]:
        pos = self.get_agent_position()
        key = (
            round(float(pos[0]), 4),
            round(float(pos[1]), 4),
            round(float(pos[2]), 4),
            int(self._steps),
            bool(self._done),
        )
        if self._nearest_cache is not None and self._nearest_cache_key == key:
            return self._nearest_cache
        result = self._compute_nearest_goal()
        self._nearest_cache_key = key
        self._nearest_cache = result
        return result

    def _objectnav_points(self):
        if self._objectnav_points_cache is None:
            points = []  # type: List[List[float]]
            radii = []  # type: List[float]
            for goal in self.episode.goals or []:
                radius = goal.get("radius", self.episode.success_radius)
                if radius is None:
                    radius = self.episode.success_radius
                for point in self._objectnav_success_points(goal):
                    points.append(point)
                    radii.append(float(radius))
            array = np.asarray(points, dtype=np.float32) if points else None
            self._objectnav_points_cache = (array, radii, points)
        return self._objectnav_points_cache

    def _compute_nearest_goal(self) -> Tuple[List[float], float, Optional[float], float]:
        """Return (position, euclidean, geodesic, radius) of the nearest goal.

        ObjectNav succeeds when the agent is within the goal radius
        (currently 1 m) Euclidean distance of any instance, or within that
        radius of any observable viewpoint of that instance. VLN episodes
        have one goal and keep the previous single-target behavior.
        """
        goals = self.episode.goals or []
        if self.episode.object_category:
            array, radii, points = self._objectnav_points()
            if array is not None and len(points) > 0:
                dist = np.linalg.norm(array - self.get_agent_position(), axis=1)
                idx = int(np.argmin(dist))
                point = points[idx]
                euc = float(dist[idx])
                return (point, euc, self._geodesic_to_point(point), float(radii[idx]))
        if len(goals) <= 1:
            point = list(self.episode.goal_position)
            return (
                point,
                self._euclidean_to_point(point),
                self._geodesic_to_point(point),
                float(self.episode.success_radius),
            )

        ranked = []  # type: List[Tuple[float, List[float], float]]
        for goal in goals:
            point = [float(x) for x in list(goal.get("position") or self.episode.goal_position)]
            euc = self._euclidean_to_point(point)
            radius = goal.get("radius", self.episode.success_radius)
            if radius is None:
                radius = self.episode.success_radius
            ranked.append((euc, point, float(radius)))
        ranked.sort(key=lambda item: item[0])

        best = None  # type: Optional[Tuple[List[float], float, Optional[float], float]]
        best_key = None  # type: Optional[float]
        for euc, point, radius in ranked:
            # Euclidean distance is a lower bound, so later goals cannot be closer.
            if best_key is not None and euc >= best_key:
                break
            geo = self._geodesic_to_point(point)
            key = float(geo) if geo is not None else float(euc)
            if best is None or key < best_key:
                best = (point, euc, geo, float(radius))
                best_key = key
        if best is None:
            point = list(self.episode.goal_position)
            return (
                point,
                self._euclidean_to_point(point),
                self._geodesic_to_point(point),
                float(self.episode.success_radius),
            )
        return best

    def geodesic_to_goal(self) -> Optional[float]:
        return self._nearest_goal()[2]

    def euclidean_to_goal(self) -> float:
        return float(self._nearest_goal()[1])

    def success(self) -> bool:
        _point, euc, geo, radius = self._nearest_goal()
        if self.episode.object_category:
            return float(euc) <= float(radius)
        dist = geo if geo is not None else euc
        return dist < float(radius)

    def _goal_metrics(self) -> Tuple[float, Optional[float], bool]:
        """ObjectNav judges success only after STOP. Other steps stay cheap."""
        if self.episode.object_category and not self._done:
            point = list(self.episode.goal_position)
            return (
                self._euclidean_to_point(point),
                self._geodesic_to_point(point),
                False,
            )
        return (
            self.euclidean_to_goal(),
            self.geodesic_to_goal(),
            self.success(),
        )

    def _render_observation(
        self, sensor_obs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Render (or reuse sim.step sensors) once and cache RGB+depth+metrics."""
        if sensor_obs is None or "rgb" not in sensor_obs or "depth" not in sensor_obs:
            sensor_obs = self.sim.get_sensor_observations()
        rgb = sensor_obs["rgb"]
        if rgb.ndim == 3 and rgb.shape[-1] == 4:
            rgb = rgb[:, :, :3]
        rotation = self.get_agent_rotation()
        euc, geo, success = self._goal_metrics()
        payload = {
            "rgb": rgb,
            "depth": sensor_obs["depth"],
            "position": self.get_agent_position(),
            "rotation": rotation,
            "yaw": yaw_from_quat_xyzw(rotation),
            "instruction": self.episode.instruction_text,
            "episode_id": self.episode.episode_id,
            "scene_id": self.episode.scene_id,
            "map_scene_id": map_scene_id(self.episode.scene_id),
            "trajectory_id": self.episode.trajectory_id,
            "steps": self._steps,
            "done": self._done,
            "euclidean_to_goal": euc,
            "geodesic_to_goal": geo,
            "success": success,
        }
        if self.panoramic:
            views = []  # type: List[Dict[str, Any]]
            for idx, name, yaw_offset_deg, rgb_uuid, depth_uuid in PANORAMIC_VIEWS:
                if rgb_uuid not in sensor_obs or depth_uuid not in sensor_obs:
                    continue
                view_rgb = sensor_obs[rgb_uuid]
                if view_rgb.ndim == 3 and view_rgb.shape[-1] == 4:
                    view_rgb = view_rgb[:, :, :3]
                views.append(
                    {
                        "view_index": idx,
                        "name": name,
                        "yaw_offset_deg": yaw_offset_deg,
                        "rgb": view_rgb,
                        "depth": sensor_obs[depth_uuid],
                    }
                )
            if views:
                payload["views"] = views
        self._obs_cache = payload
        return payload

    def get_observation(self, *, refresh: bool = False) -> Dict[str, Any]:
        """Return cached sensors from last reset/step unless ``refresh=True``."""
        if self._obs_cache is not None and not refresh:
            return self._obs_cache
        return self._render_observation()

    def step(
        self, action: str
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        action = action.upper()
        if action not in ACTIONS:
            raise ValueError(
                "Unknown action {!r}. Expected one of {}".format(
                    action, ACTIONS
                )
            )
        if self._done:
            obs = self.get_observation()
            return obs, 0.0, True, {"already_done": True}

        sensor_obs = None  # type: Optional[Dict[str, Any]]
        if action == "STOP":
            self._done = True
        else:
            # Habitat-Sim step already renders sensors; reuse that buffer.
            stepped = self.sim.step(action)
            if isinstance(stepped, dict):
                sensor_obs = stepped

        self._steps += 1
        if action == "STOP" and self._obs_cache is not None:
            # Pose/sensors unchanged; only refresh episode flags/metrics.
            obs = dict(self._obs_cache)
            obs["steps"] = self._steps
            obs["done"] = self._done
            euc, geo, success = self._goal_metrics()
            obs["euclidean_to_goal"] = euc
            obs["geodesic_to_goal"] = geo
            obs["success"] = success
            self._obs_cache = obs
        else:
            obs = self._render_observation(sensor_obs)
        reward = 1.0 if (self._done and obs["success"]) else 0.0
        info = {
            "action": action,
            "success": obs["success"],
            "euclidean_to_goal": obs["euclidean_to_goal"],
            "geodesic_to_goal": obs["geodesic_to_goal"],
        }
        return obs, reward, self._done, info
