"""Tests for the omnidirectional-camera VLN prompt mode."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nav_robot_agent.agents.codex.vln_prompt import (
    BASE_SYSTEM_PROMPT,
    OMNI_SYSTEM_PROMPT,
    VLN_INSTRUCTION_NAV_SKILL,
    build_vln_omni_prompt,
    build_vln_user_prompt,
    prompt_style_from_env,
)
from nav_robot_agent.opennav_batch import OpenNavBatchRunner

_FORBIDDEN = ("follow_path", "get_frontiers", "plan_to_pose", "stop_deferred", "Plan")
_REQUIRED = (
    "view_index",
    "navigate_to_image_point",
    "[0, 1000]",
    "max_distance_m=1.5",
    "MOVE_FORWARD",
    "Checklist",
    "STOP",
)


def _runner() -> OpenNavBatchRunner:
    return OpenNavBatchRunner(
        model="dummy",
        provider_url="http://localhost:0",
        api_key="key",
        model_endpoint="http://localhost:0",
        vlnce_url="http://localhost:0",
        mcp_url="http://localhost:0",
        map_root=str(Path(".")),
        output_dir=Path("."),
    )


class TestPromptStyleEnv:
    def test_defaults_to_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NAV_ROBOT_VLN_PROMPT_STYLE", raising=False)
        assert prompt_style_from_env() == "default"

    def test_omni_when_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NAV_ROBOT_VLN_PROMPT_STYLE", " OMNI ")
        assert prompt_style_from_env() == "omni"

    def test_unknown_value_falls_back_to_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NAV_ROBOT_VLN_PROMPT_STYLE", "something-else")
        assert prompt_style_from_env() == "default"


class TestOmniPrompts:
    @pytest.mark.parametrize("text", [OMNI_SYSTEM_PROMPT, build_vln_omni_prompt("Go to the kitchen.")])
    def test_required_and_forbidden_tokens(self, text: str) -> None:
        for token in _REQUIRED:
            assert token in text, f"missing {token!r}"
        for token in _FORBIDDEN:
            assert token not in text, f"unexpected {token!r}"
        assert "open" + "xnav" not in text.lower()

    def test_episode_instruction_is_appended(self) -> None:
        prompt = build_vln_omni_prompt("Walk past the stairs and stop by the bed.")
        assert prompt.endswith("Episode instruction:\nWalk past the stairs and stop by the bed.")


class TestRunnerPromptWiring:
    def test_default_mode_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NAV_ROBOT_VLN_PROMPT_STYLE", raising=False)
        runner = _runner()
        assert runner.skill_paths() == (VLN_INSTRUCTION_NAV_SKILL,)
        prompt = runner.build_prompt("Go to the kitchen.", "ep1", "sceneA", {})
        expected = build_vln_user_prompt("Go to the kitchen.").replace(
            "ensure_mapping(map_scene_id) 一次；",
            "ensure_mapping(map_scene_id, force_new=True) 一次（本局必须清空并新建地图）；",
        )
        assert prompt.startswith(expected)
        assert prompt.endswith("episode_id=ep1; scene_id=sceneA (use this scene_id for map tools).")
        assert runner.system_prompt() == BASE_SYSTEM_PROMPT

    def test_omni_mode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NAV_ROBOT_VLN_PROMPT_STYLE", "omni")
        runner = _runner()
        assert runner.skill_paths() == ()
        prompt = runner.build_prompt("Go to the kitchen.", "ep1", "sceneA", {})
        assert prompt.startswith(build_vln_omni_prompt("Go to the kitchen."))
        assert "episode_id=ep1; scene_id=sceneA" in prompt
        assert runner.system_prompt() == OMNI_SYSTEM_PROMPT

    def test_default_prompt_force_new_rewrite_preserved(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NAV_ROBOT_VLN_PROMPT_STYLE", raising=False)
        prompt = _runner().build_prompt("Go to the kitchen.", "ep1", "sceneA", {})
        assert "ensure_mapping(map_scene_id, force_new=True)" in prompt
