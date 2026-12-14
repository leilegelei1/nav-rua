
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union


DEFAULT_EPISODES_JSON = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "opennav_r2r_ce_100.json",
)
DEFAULT_SCENES_DIR = "/data/MatterPort3D"
# ObjectNav success distance. Dataset files store the official 1.0 m radius;
# evaluation uses this override for every object-goal instance.
OBJECTNAV_SUCCESS_RADIUS = 1.0


@dataclass
class Episode:
    episode_id: str
    trajectory_id: Any
    scene_id: str
    scene_path: str
    start_position: List[float]
    start_rotation: List[float]
    goals: List[Dict[str, Any]]
    instruction_text: str
    reference_path: Optional[List[List[float]]]
    geodesic_distance: Optional[float]
    raw: Dict[str, Any]
    object_category: Optional[str] = None

    @property
    def goal_position(self) -> List[float]:
        return list(self.goals[0]["position"])

    @property
    def success_radius(self) -> float:
        radius = self.goals[0].get("radius", 3.0)
        if radius is None:
            return 3.0
        return float(radius)

    def goal_positions(self) -> List[List[float]]:
        positions = []  # type: List[List[float]]
        for goal in self.goals or []:
            pos = goal.get("position") if isinstance(goal, dict) else None
            if pos:
                positions.append([float(x) for x in list(pos)])
        if not positions and self.goals:
            positions.append(self.goal_position)
        return positions


def map_scene_id(scene_id: str) -> str:
    """Normalize dataset scene_id to a stable map key (Matterport scan id).

    Examples:
      ``mp3d/zsNo4HB9uLZ/zsNo4HB9uLZ.glb`` -> ``zsNo4HB9uLZ``
      ``zsNo4HB9uLZ`` -> ``zsNo4HB9uLZ``
    """
    text = (scene_id or "").strip().replace("\\", "/")
    if not text:
        return ""
    parts = [p for p in text.split("/") if p]
    if not parts:
        return text
    leaf = parts[-1]
    if leaf.lower().endswith(".glb"):
        leaf = leaf[:-4]
        if len(parts) >= 2 and parts[-2] and parts[-2] != "mp3d":
            return parts[-2]
    if leaf and leaf != "mp3d":
        return leaf
    return text


def _resolve_scene_path(scene_id: str, scenes_dir: str) -> str:
    # JSON stores paths like "mp3d/<scan>/<scan>.glb"
    if os.path.isabs(scene_id) and os.path.exists(scene_id):
        return scene_id

    candidates = [
        os.path.join(scenes_dir, scene_id),
        os.path.join(scenes_dir, "scene_datasets", scene_id),
        os.path.join(scenes_dir, os.path.basename(os.path.dirname(scene_id)), os.path.basename(scene_id)),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Scene not found for scene_id={!r}. Tried:\n  - {}".format(
            scene_id, "\n  - ".join(candidates)
        )
    )


def load_episodes_index(
    episodes_json: str = DEFAULT_EPISODES_JSON,
) -> Dict[str, Dict[str, Any]]:
    with open(episodes_json, "r") as f:
        data = json.load(f)
    episodes = data["episodes"] if isinstance(data, dict) else data
    index: Dict[str, Dict[str, Any]] = {}
    for ep in episodes:
        index[str(ep["episode_id"])] = ep
    return index


def load_episode(
    episode_id: Union[str, int],
    episodes_json: str = DEFAULT_EPISODES_JSON,
    scenes_dir: str = DEFAULT_SCENES_DIR,
) -> Episode:
    index = load_episodes_index(episodes_json)
    key = str(episode_id)
    if key not in index:
        raise KeyError(
            "episode_id={} not found in {} ({} episodes)".format(
                key, episodes_json, len(index)
            )
        )
    raw = index[key]
    scene_path = _resolve_scene_path(raw["scene_id"], scenes_dir)
    instruction = raw.get("instruction") or {}
    if isinstance(instruction, str):
        instruction_text = instruction
    else:
        instruction_text = instruction.get("instruction_text", "")
    category = raw.get("object_category")
    if not instruction_text and category:
        instruction_text = "Find the {}.".format(str(category).replace("_", " "))
    goals = list(raw.get("goals") or [])
    if not goals and raw.get("goal_position"):
        goals = [
            {
                "position": list(raw["goal_position"]),
                "radius": OBJECTNAV_SUCCESS_RADIUS if category else 1.0,
            }
        ]
    if category:
        copied = []  # type: List[Dict[str, Any]]
        for goal in goals:
            if isinstance(goal, dict):
                item = dict(goal)
                item["radius"] = OBJECTNAV_SUCCESS_RADIUS
                copied.append(item)
            else:
                copied.append(goal)
        goals = copied
    info = raw.get("info") or {}
    geodesic = raw.get("geodesic_distance")
    if geodesic is None:
        geodesic = info.get("geodesic_distance")
    return Episode(
        episode_id=str(raw["episode_id"]),
        trajectory_id=raw.get("trajectory_id"),
        scene_id=raw["scene_id"],
        scene_path=scene_path,
        start_position=list(raw["start_position"]),
        start_rotation=list(raw["start_rotation"]),
        goals=goals,
        instruction_text=instruction_text,
        reference_path=raw.get("reference_path"),
        geodesic_distance=geodesic,
        raw=raw,
        object_category=None if category is None else str(category),
    )
