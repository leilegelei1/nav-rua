"""ObjNav-100 batch runner for the agent lab UI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nav_robot_agent.agents.codex.vln_prompt import (
    OBJECT_GOAL_MAPPED_SKILL,
    OBJECT_GOAL_UNMAPPED_SKILL,
    build_objectnav_memory_prompt,
    build_objectnav_unmapped_prompt,
)
from nav_robot_agent.opennav_batch import OpenNavBatchRunner

DEFAULT_OBJECTNAV_EPISODES = (
    Path(__file__).resolve().parents[1] / "data" / "objectnav_mp3d_val_100.json"
)


def load_objectnav_episodes(path: Path | None = None) -> list[dict[str, Any]]:
    src = Path(path or DEFAULT_OBJECTNAV_EPISODES)
    payload = json.loads(src.read_text(encoding="utf-8"))
    episodes = payload.get("episodes") if isinstance(payload, dict) else payload
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"no episodes in {src}")
    out: list[dict[str, Any]] = []
    for item in episodes:
        if not isinstance(item, dict):
            out.append({"episode_id": str(item)})
            continue
        info = item.get("info") if isinstance(item.get("info"), dict) else {}
        geo = item.get("geodesic_distance")
        if geo is None:
            geo = info.get("geodesic_distance")
        instruction = item.get("instruction") or {}
        if isinstance(instruction, str):
            instruction_text = instruction
        else:
            instruction_text = instruction.get("instruction_text", "")
        category = item.get("object_category")
        if not instruction_text and category:
            instruction_text = "Find the {}.".format(str(category).replace("_", " "))
        out.append(
            {
                "episode_id": str(item["episode_id"]),
                "map_scene_id": item.get("map_scene_id") or item.get("source_scene"),
                "trajectory_id": item.get("trajectory_id"),
                "geodesic_distance": geo,
                "scene_id": item.get("scene_id"),
                "object_category": category,
                "instruction": instruction_text,
                "success_radius": 1.0,
                "source_episode_id": item.get("source_episode_id"),
                "source_scene": item.get("source_scene"),
            }
        )
    return out


@dataclass
class ObjectNavBatchRunner(OpenNavBatchRunner):
    """Sequential object-goal eval over the sampled ObjectNav set."""

    episodes_file: Path = DEFAULT_OBJECTNAV_EPISODES
    task_label: str = "objnav-100找物"
    output_subdir: str = "objectnav100_lab"
    thread_name: str = "objectnav100-batch"
    always_pass_episodes_file: bool = True
    oracle_success_radius: float = 1.0
    timeout_s: float = 900.0
    clear_maps_each_episode: bool = True

    def load_episodes(self) -> list[dict[str, Any]]:
        return load_objectnav_episodes(self.episodes_file)

    def maps_clear_policy(self) -> str:
        if self.clear_maps_each_episode:
            return "entire_folder_each_episode"
        return "keep_maps_memory_search"

    def prepare_maps(self) -> dict[str, Any]:
        if self.clear_maps_each_episode:
            return super().prepare_maps()
        root = Path(self.map_root).expanduser()
        return {
            "map_root": str(root),
            "removed": [],
            "n_removed": 0,
            "kept": True,
        }

    def skill_paths(self) -> tuple[Any, ...]:
        if self.clear_maps_each_episode:
            return (OBJECT_GOAL_UNMAPPED_SKILL,)
        return (OBJECT_GOAL_MAPPED_SKILL, OBJECT_GOAL_UNMAPPED_SKILL)

    def build_prompt(
        self,
        instruction: str,
        episode_id: str,
        map_scene_id: str | None,
        ep: dict[str, Any],
    ) -> str:
        category = str(ep.get("object_category") or "")
        text = instruction or str(ep.get("instruction") or "")
        if self.clear_maps_each_episode:
            prompt = build_objectnav_unmapped_prompt(category, text)
            task = "unmapped_object_goal"
        else:
            prompt = build_objectnav_memory_prompt(category, text)
            task = "memory_object_goal"
        prompt += (
            f"\n\n[context] episode_id={episode_id}; "
            f"scene_id={map_scene_id} (use this scene_id for map tools); "
            f"object_category={category}; task={task}; "
            f"clear_maps={str(self.clear_maps_each_episode).lower()}."
        )
        return prompt

    def start(
        self,
        *,
        timeout_s: float | None = None,
        clear_maps: bool | None = None,
    ) -> dict[str, Any]:
        if clear_maps is not None:
            self.clear_maps_each_episode = bool(clear_maps)
        return super().start(timeout_s=timeout_s)

    def restart(
        self,
        *,
        timeout_s: float | None = None,
        clear_maps: bool | None = None,
    ) -> dict[str, Any]:
        if clear_maps is not None:
            self.clear_maps_each_episode = bool(clear_maps)
        return super().restart(timeout_s=timeout_s)

    def status(self) -> dict[str, Any]:
        payload = super().status()
        payload["clear_maps"] = bool(self.clear_maps_each_episode)
        payload["map_mode"] = "delete" if self.clear_maps_each_episode else "keep"
        payload["task_label"] = self.task_label
        return payload
