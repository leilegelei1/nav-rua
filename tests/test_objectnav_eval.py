"""ObjectNav episode loading and unmapped eval wiring."""

from __future__ import annotations

from pathlib import Path

from nav_robot_agent.agents.codex.vln_prompt import (
    build_objectnav_memory_prompt,
    build_objectnav_unmapped_prompt,
)
from nav_robot_agent.objectnav_batch import (
    DEFAULT_OBJECTNAV_EPISODES,
    ObjectNavBatchRunner,
    load_objectnav_episodes,
)
from vlnce.dataset import load_episode, load_episodes_index


def test_objectnav_catalog_has_100_same_floor_episodes() -> None:
    episodes = load_objectnav_episodes()
    assert len(episodes) == 100
    assert {ep["episode_id"] for ep in episodes} == {str(i) for i in range(100)}
    assert all(ep.get("object_category") for ep in episodes)
    assert all(ep.get("instruction") for ep in episodes)
    assert all(ep.get("map_scene_id") for ep in episodes)


def test_objectnav_prompt_uses_unmapped_search() -> None:
    prompt = build_objectnav_unmapped_prompt("tv_monitor", "Find the tv monitor.")
    assert "object-goal-unmapped" in prompt
    assert "tv_monitor" in prompt
    assert "start_autonomous_mapping" in prompt
    assert "scan_in_place" in prompt
    assert "explore_next_frontier" in prompt
    assert "Find the tv monitor." in prompt
    assert "小于 1 m" not in prompt
    assert "靠近到 1 m" not in prompt
    assert "seating" in prompt
    assert "sofa" in prompt
    assert "尽可能靠近" in prompt
    assert "仍可见" in prompt


def test_objectnav_skills_document_mp3d_categories() -> None:
    root = Path(__file__).resolve().parents[1] / "nav_robot_agent" / "agents" / "codex" / "skills"
    unmapped = (root / "object-goal-unmapped" / "SKILL.md").read_text(encoding="utf-8")
    mapped = (root / "object-goal-mapped" / "SKILL.md").read_text(encoding="utf-8")
    for text in (unmapped, mapped):
        assert "`seating`" in text
        assert "bench" in text
        assert "sofa" in text
        assert "chair" in text
        assert "stool" in text
    assert "Not** sofa, chair, or stool" in unmapped or "Not sofa, chair, or stool" in unmapped


def test_objectnav_runner_defaults_to_sampled_file() -> None:
    runner = ObjectNavBatchRunner(
        model="test",
        provider_url="http://127.0.0.1:9/v1",
        api_key="dummy",
        model_endpoint="http://127.0.0.1:9/v1",
        vlnce_url="http://127.0.0.1:18765",
        mcp_url="http://127.0.0.1:8767/mcp",
        map_root="maps",
        output_dir=Path("runs"),
    )
    assert Path(runner.episodes_file) == DEFAULT_OBJECTNAV_EPISODES
    assert runner.always_pass_episodes_file is True
    assert runner.skill_paths()[0].name == "object-goal-unmapped"
    loaded = runner.load_episodes()
    assert len(loaded) == 100
    prompt = runner.build_prompt(
        loaded[0]["instruction"],
        loaded[0]["episode_id"],
        loaded[0]["map_scene_id"],
        loaded[0],
    )
    assert "unmapped_object_goal" in prompt
    assert loaded[0]["object_category"] in prompt
    assert runner.clear_maps_each_episode is True
    assert runner.task_label == "objnav-100找物"


def test_objectnav_memory_mode_keeps_maps_and_uses_memory_search(tmp_path: Path) -> None:
    runner = ObjectNavBatchRunner(
        model="test",
        provider_url="http://127.0.0.1:9/v1",
        api_key="dummy",
        model_endpoint="http://127.0.0.1:9/v1",
        vlnce_url="http://127.0.0.1:18765",
        mcp_url="http://127.0.0.1:8767/mcp",
        map_root=str(tmp_path / "maps"),
        output_dir=Path("runs"),
    )
    scene_dir = tmp_path / "maps" / "sceneA"
    scene_dir.mkdir(parents=True)
    marker = scene_dir / "map_memory.db"
    marker.write_text("keep", encoding="utf-8")

    runner.clear_maps_each_episode = False
    kept = runner.prepare_maps()
    assert kept["kept"] is True
    assert kept["n_removed"] == 0
    assert marker.exists()
    assert runner.maps_clear_policy() == "keep_maps_memory_search"
    assert [path.name for path in runner.skill_paths()] == [
        "object-goal-mapped",
        "object-goal-unmapped",
    ]
    loaded = runner.load_episodes()
    prompt = runner.build_prompt(
        loaded[0]["instruction"],
        loaded[0]["episode_id"],
        loaded[0]["map_scene_id"],
        loaded[0],
    )
    assert "memory_object_goal" in prompt
    assert "记忆找物" in prompt
    assert "search_kf_poi" in prompt
    assert "force_new=True" in prompt
    assert "clear_maps=false" in prompt

    memory_prompt = build_objectnav_memory_prompt("chair", "Find the chair.")
    assert "object-goal-mapped" in memory_prompt
    assert "不要在此结束" in memory_prompt

    runner.clear_maps_each_episode = True
    cleared = runner.prepare_maps()
    assert cleared["n_removed"] >= 1
    assert not marker.exists()


def test_vlnce_loads_objectnav_episode_goals_and_instruction(tmp_path: Path) -> None:
    index = load_episodes_index(str(DEFAULT_OBJECTNAV_EPISODES))
    assert len(index) == 100
    scene_id = str(index["0"]["scene_id"])
    scene_file = tmp_path / scene_id
    scene_file.parent.mkdir(parents=True)
    scene_file.write_bytes(b"glb")
    episode = load_episode(
        "0",
        episodes_json=str(DEFAULT_OBJECTNAV_EPISODES),
        scenes_dir=str(tmp_path),
    )
    assert episode.scene_path == str(scene_file)
    assert episode.goals
    assert episode.instruction_text
    assert episode.object_category
    assert episode.goal_position
    assert episode.success_radius == 1.0
    assert all(float(goal.get("radius")) == 1.0 for goal in episode.goals)
    assert len(episode.goal_positions()) == len(episode.goals)
