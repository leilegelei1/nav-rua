#!/usr/bin/env python3
"""Sample same-floor ObjectNav episodes from MP3D ObjectNav scene files.

Source layout (Habitat MP3D ObjectNav val):

    <content>/<scene>.json.gz

Each scene file stores ``episodes`` and ``goals_by_category``. Episode
``goals`` lists are empty; category instances live in ``goals_by_category``
under ``<scene>.glb_<category>``.

An episode is kept only when the start pose and the closest-goal viewpoint
(the navigation endpoint) sit on the same floor.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_CONTENT_DIR = "/data/MatterPort3D/objectnav/mp3d/v1/val/content"
DEFAULT_OUTPUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "objectnav_mp3d_val_100.json",
)
DEFAULT_N = 100
DEFAULT_SEED = 42
# Same-floor walking surfaces can differ by steps or a raised platform.
MAX_SAME_FLOOR_DY = 1.5
GOAL_RADIUS = 1.0


def _open_json(path: str) -> Any:
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def scene_id_from_name(name: str) -> str:
    base = os.path.basename(name)
    if base.endswith(".json.gz"):
        return base[: -len(".json.gz")]
    if base.endswith(".json"):
        return base[: -len(".json")]
    return base


def list_scene_files(content_dir: str) -> List[str]:
    """Prefer ``.json.gz``; fall back to uncompressed ``.json`` for a scene."""
    names = os.listdir(content_dir)
    gz = {
        scene_id_from_name(name): os.path.join(content_dir, name)
        for name in names
        if name.endswith(".json.gz")
    }
    plain = {
        scene_id_from_name(name): os.path.join(content_dir, name)
        for name in names
        if name.endswith(".json") and not name.endswith(".json.gz")
    }
    scene_ids = sorted(set(gz) | set(plain))
    files = []
    for scene_id in scene_ids:
        files.append(gz.get(scene_id) or plain[scene_id])
    return files


def _category_key(scene_id: str, category: str) -> str:
    return "{}.glb_{}".format(scene_id, category)


def _viewpoint_heights(scene: Dict[str, Any]) -> List[float]:
    heights: List[float] = []
    for goals in (scene.get("goals_by_category") or {}).values():
        for goal in goals:
            for view in goal.get("view_points") or []:
                pos = (view.get("agent_state") or {}).get("position")
                if pos and len(pos) >= 2:
                    heights.append(float(pos[1]))
    for episode in scene.get("episodes") or []:
        start = episode.get("start_position") or []
        if len(start) >= 2:
            heights.append(float(start[1]))
        best = (episode.get("info") or {}).get("best_viewpoint_position") or []
        if len(best) >= 2:
            heights.append(float(best[1]))
    return heights


def cluster_floors(
    heights: Sequence[float],
    *,
    bin_width: float = 0.10,
    merge_gap: float = 1.25,
    min_mass_frac: float = 0.008,
) -> List[Dict[str, float]]:
    """Cluster navigable heights into floors.

    Nearby peaks within ``merge_gap`` stay on one storey so steps and
    split levels are not treated as a different floor. Sparse stair
    heights do not form their own floor.
    """
    if not heights:
        return []

    counts: Counter = Counter(int(math.floor(h / bin_width)) for h in heights)
    lo, hi = min(counts), max(counts)
    bins = list(range(lo, hi + 1))
    raw = [counts.get(b, 0) for b in bins]
    smooth = []
    for i in range(len(raw)):
        window = raw[max(0, i - 1) : i + 2]
        smooth.append(sum(window) / float(len(window)))

    thresh = max(3.0, min_mass_frac * len(heights))
    significant = [value >= thresh for value in smooth]

    components: List[Tuple[int, int]] = []
    i = 0
    n = len(significant)
    while i < n:
        if not significant[i]:
            i += 1
            continue
        k = i
        holes = 0
        while k + 1 < n:
            if significant[k + 1]:
                k += 1
                holes = 0
            elif holes < 1 and k + 2 < n and significant[k + 2]:
                holes += 1
                k += 1
            else:
                break
        components.append((i, k))
        i = k + 1

    clusters: List[Dict[str, float]] = []
    for a, b in components:
        mass = float(sum(raw[a : b + 1]))
        weight = 0.0
        weighted = 0.0
        for t in range(a, b + 1):
            weighted += (bins[t] + 0.5) * bin_width * raw[t]
            weight += raw[t]
        center = weighted / weight if weight else (bins[a] + bins[b] + 1) * 0.5 * bin_width
        clusters.append(
            {
                "lo": bins[a] * bin_width,
                "hi": (bins[b] + 1) * bin_width,
                "center": center,
                "mass": mass,
            }
        )

    clusters.sort(key=lambda item: item["center"])
    merged: List[Dict[str, float]] = []
    for cluster in clusters:
        if merged and abs(cluster["center"] - merged[-1]["center"]) <= merge_gap:
            prev = merged[-1]
            mass = prev["mass"] + cluster["mass"]
            center = (prev["center"] * prev["mass"] + cluster["center"] * cluster["mass"]) / mass
            merged[-1] = {
                "lo": min(prev["lo"], cluster["lo"]),
                "hi": max(prev["hi"], cluster["hi"]),
                "center": center,
                "mass": mass,
            }
        else:
            merged.append(dict(cluster))

    total = sum(item["mass"] for item in merged) or 1.0
    kept = [item for item in merged if item["mass"] / total >= 0.02]
    return kept or merged


def assign_floor(height: float, clusters: Sequence[Dict[str, float]]) -> Optional[int]:
    if not clusters:
        return None

    contained: Optional[int] = None
    contained_dist = float("inf")
    for idx, cluster in enumerate(clusters):
        if cluster["lo"] - 0.35 <= height <= cluster["hi"] + 0.35:
            dist = abs(height - cluster["center"])
            if dist < contained_dist:
                contained_dist = dist
                contained = idx
    if contained is not None:
        return contained

    best = 0
    best_dist = float("inf")
    for idx, cluster in enumerate(clusters):
        if height < cluster["lo"]:
            dist = cluster["lo"] - height
        elif height > cluster["hi"]:
            dist = height - cluster["hi"]
        else:
            dist = 0.0
        if dist < best_dist:
            best_dist = dist
            best = idx
    return best


def _find_goal(goals: Iterable[Dict[str, Any]], object_id: Any) -> Optional[Dict[str, Any]]:
    for goal in goals:
        if goal.get("object_id") == object_id:
            return goal
    return None


def _goal_endpoint(episode: Dict[str, Any], goal: Optional[Dict[str, Any]]) -> Optional[List[float]]:
    best = (episode.get("info") or {}).get("best_viewpoint_position")
    if best and len(best) >= 3:
        return [float(best[0]), float(best[1]), float(best[2])]
    if goal:
        views = goal.get("view_points") or []
        if views:
            pos = views[0]["agent_state"]["position"]
            return [float(pos[0]), float(pos[1]), float(pos[2])]
        pos = goal.get("position")
        if pos and len(pos) >= 3:
            return [float(pos[0]), float(pos[1]), float(pos[2])]
    return None


def same_floor(
    start_y: float,
    goal_y: float,
    clusters: Sequence[Dict[str, float]],
    *,
    max_dy: float = MAX_SAME_FLOOR_DY,
) -> bool:
    if abs(start_y - goal_y) > max_dy:
        return False
    if not clusters:
        return abs(start_y - goal_y) <= max_dy
    return assign_floor(start_y, clusters) == assign_floor(goal_y, clusters)


def _view_positions(goal: Dict[str, Any]) -> List[List[float]]:
    positions: List[List[float]] = []
    for view in goal.get("view_points") or []:
        pos = (view.get("agent_state") or {}).get("position")
        if pos and len(pos) >= 3:
            positions.append([float(pos[0]), float(pos[1]), float(pos[2])])
    return positions


def _compact_goal(goal: Dict[str, Any], endpoint: Optional[List[float]] = None) -> Dict[str, Any]:
    views = goal.get("view_points") or []
    viewpoint = None
    if endpoint is not None:
        viewpoint = list(endpoint)
    elif views:
        pos = views[0]["agent_state"]["position"]
        viewpoint = [float(pos[0]), float(pos[1]), float(pos[2])]
    position = viewpoint if viewpoint is not None else list(goal.get("position") or [])
    radius = goal.get("radius")
    view_positions = _view_positions(goal)
    if viewpoint is not None:
        point = [float(viewpoint[0]), float(viewpoint[1]), float(viewpoint[2])]
        if point not in view_positions:
            view_positions.insert(0, point)
    return {
        "position": position,
        "radius": GOAL_RADIUS if radius is None else float(radius),
        "object_id": goal.get("object_id"),
        "object_name": goal.get("object_name"),
        "object_category": goal.get("object_category"),
        "object_position": list(goal.get("position") or []),
        "view_points": view_positions,
        "room_id": goal.get("room_id"),
        "room_name": goal.get("room_name"),
    }


def _goal_on_floor(
    goal: Dict[str, Any],
    start_y: float,
    clusters: Sequence[Dict[str, float]],
    max_dy: float,
) -> bool:
    views = goal.get("view_points") or []
    if views:
        heights = [float(view["agent_state"]["position"][1]) for view in views]
        # Use the viewpoint closest in height to the start.
        goal_y = min(heights, key=lambda y: abs(y - start_y))
        return same_floor(start_y, goal_y, clusters, max_dy=max_dy)
    pos = goal.get("position") or []
    if len(pos) < 2:
        return False
    return same_floor(start_y, float(pos[1]), clusters, max_dy=max_dy + 0.8)


def collect_candidates(
    content_dir: str,
    *,
    max_dy: float = MAX_SAME_FLOOR_DY,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {"scenes": {}, "total_episodes": 0, "same_floor": 0}

    for path in list_scene_files(content_dir):
        scene_name = scene_id_from_name(path)
        scene = _open_json(path)
        clusters = cluster_floors(_viewpoint_heights(scene))
        kept = 0
        episodes = scene.get("episodes") or []
        stats["total_episodes"] += len(episodes)

        for episode in episodes:
            category = episode.get("object_category")
            goals = list((scene.get("goals_by_category") or {}).get(_category_key(scene_name, category), []))
            closest_id = (episode.get("info") or {}).get("closest_goal_object_id")
            closest = _find_goal(goals, closest_id)
            endpoint = _goal_endpoint(episode, closest)
            start = episode.get("start_position") or []
            if endpoint is None or len(start) < 2:
                continue
            start_y = float(start[1])
            goal_y = float(endpoint[1])
            if not same_floor(start_y, goal_y, clusters, max_dy=max_dy):
                continue

            same_floor_goals = [
                goal
                for goal in goals
                if _goal_on_floor(goal, start_y, clusters, max_dy)
            ]
            if closest is not None and closest not in same_floor_goals:
                same_floor_goals.insert(0, closest)
            if not same_floor_goals and closest is not None:
                same_floor_goals = [closest]
            if not same_floor_goals:
                continue

            # Closest instance first so goals[0] is the intended endpoint.
            ordered = []
            if closest is not None:
                ordered.append(closest)
            for goal in same_floor_goals:
                if closest is not None and goal.get("object_id") == closest.get("object_id"):
                    continue
                ordered.append(goal)

            compact_goals = []
            for idx, goal in enumerate(ordered):
                compact_goals.append(
                    _compact_goal(goal, endpoint if idx == 0 else None)
                )

            record = dict(episode)
            record["goals"] = compact_goals
            record["source_episode_id"] = str(episode.get("episode_id"))
            record["source_scene"] = scene_name
            record["source_file"] = os.path.basename(path)
            record["map_scene_id"] = scene_name
            record["object_category"] = category
            record["instruction"] = {
                "instruction_text": "Find the {}.".format(str(category).replace("_", " "))
            }
            record["goal_position"] = list(endpoint)
            record["start_floor_y"] = start_y
            record["goal_floor_y"] = goal_y
            record["same_floor"] = True
            candidates.append(record)
            kept += 1

        stats["scenes"][scene_name] = {
            "episodes": len(episodes),
            "same_floor": kept,
            "floors": [
                {
                    "center": round(cluster["center"], 3),
                    "lo": round(cluster["lo"], 3),
                    "hi": round(cluster["hi"], 3),
                }
                for cluster in clusters
            ],
        }
        stats["same_floor"] += kept

    return candidates, stats


def sample_episodes(
    candidates: Sequence[Dict[str, Any]],
    n: int,
    seed: int,
) -> List[Dict[str, Any]]:
    if n > len(candidates):
        raise ValueError(
            "requested {} episodes, but only {} same-floor candidates".format(
                n, len(candidates)
            )
        )
    rng = random.Random(seed)
    picked = rng.sample(list(candidates), n)
    picked.sort(key=lambda item: (item["source_scene"], item["object_category"], item["source_episode_id"]))
    output = []
    for idx, episode in enumerate(picked):
        item = dict(episode)
        item["episode_id"] = idx
        output.append(item)
    return output


def build_dataset(
    episodes: Sequence[Dict[str, Any]],
    *,
    content_dir: str,
    seed: int,
    stats: Dict[str, Any],
) -> Dict[str, Any]:
    category_counts = Counter(ep["object_category"] for ep in episodes)
    scene_counts = Counter(ep["source_scene"] for ep in episodes)
    return {
        "name": "MP3D-ObjectNav-same-floor-{}".format(len(episodes)),
        "source": content_dir,
        "split": "val",
        "n": len(episodes),
        "seed": seed,
        "same_floor": True,
        "same_floor_rule": (
            "start_position and closest-goal viewpoint share a floor cluster, "
            "and |start_y - goal_y| <= {}".format(MAX_SAME_FLOOR_DY)
        ),
        "candidate_stats": {
            "total_episodes": stats["total_episodes"],
            "same_floor": stats["same_floor"],
            "scenes": stats["scenes"],
        },
        "scene_counts": dict(sorted(scene_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "episodes": list(episodes),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Randomly sample same-floor MP3D ObjectNav episodes."
    )
    parser.add_argument("--content-dir", default=DEFAULT_CONTENT_DIR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-dy", type=float, default=MAX_SAME_FLOOR_DY)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    candidates, stats = collect_candidates(args.content_dir, max_dy=args.max_dy)
    episodes = sample_episodes(candidates, args.n, args.seed)
    dataset = build_dataset(
        episodes,
        content_dir=os.path.abspath(args.content_dir),
        seed=args.seed,
        stats=stats,
    )
    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(dataset, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(
        "sampled {} / {} same-floor episodes (from {} total) -> {}".format(
            len(episodes), stats["same_floor"], stats["total_episodes"], output
        )
    )
    print("scenes:", json.dumps(dataset["scene_counts"], ensure_ascii=False))
    print("categories:", json.dumps(dataset["category_counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
