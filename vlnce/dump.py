"""Per-step trajectory dump for VLNCE debug replay."""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


def _as_list(value):
    # type: (Any) -> List[float]
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    return [float(x) for x in arr.tolist()]


def save_rgb(rgb, path):
    # type: (np.ndarray, str) -> str
    if Image is None:
        raise RuntimeError("Pillow is required to dump RGB frames")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Image.fromarray(rgb.astype(np.uint8)).save(path, format="JPEG", quality=90)
    return path


class TrajectoryDumper(object):
    """Write rgb + action + pose after every executed step."""

    def __init__(self, dump_dir):
        # type: (str) -> None
        self.dump_dir = os.path.abspath(dump_dir)
        self.rgb_dir = os.path.join(self.dump_dir, "rgb")
        self.traj_path = os.path.join(self.dump_dir, "trajectory.jsonl")
        self._index = 0
        os.makedirs(self.rgb_dir, exist_ok=True)
        if os.path.exists(self.traj_path):
            os.remove(self.traj_path)

    def write_meta(self, meta):
        # type: (Dict[str, Any]) -> None
        path = os.path.join(self.dump_dir, "meta.json")
        with open(path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

    def append(self, action, obs, skipped=False):
        # type: (str, Dict[str, Any], bool) -> Dict[str, Any]
        record = {
            "index": self._index,
            "step": int(obs.get("steps", 0)),
            "action": action,
            "skipped": bool(skipped),
            "position": _as_list(obs.get("position", [])),
            "rotation": _as_list(obs.get("rotation", [])),
            "yaw": float(obs["yaw"]) if obs.get("yaw") is not None else None,
            "done": bool(obs.get("done", False)),
            "euclidean_to_goal": _optional_float(obs.get("euclidean_to_goal")),
            "geodesic_to_goal": _optional_float(obs.get("geodesic_to_goal")),
            "success": bool(obs["success"]) if "success" in obs else None,
            "rgb_path": None,
        }
        if not skipped and obs.get("rgb") is not None:
            filename = "{:03d}_{}.jpg".format(self._index, action)
            abs_path = os.path.join(self.rgb_dir, filename)
            save_rgb(obs["rgb"], abs_path)
            record["rgb_path"] = os.path.join("rgb", filename)

        with open(self.traj_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        self._index += 1
        return record


def make_dump_dir(dump_root, episode_id, dump_dir=None):
    # type: (str, str, Optional[str]) -> str
    if dump_dir:
        path = os.path.abspath(dump_dir)
        os.makedirs(path, exist_ok=True)
        return path
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(
        os.path.abspath(dump_root),
        "episode_{}".format(episode_id),
        stamp,
    )
    os.makedirs(path, exist_ok=True)
    return path


def _optional_float(value):
    # type: (Any) -> Optional[float]
    if value is None:
        return None
    return float(value)
