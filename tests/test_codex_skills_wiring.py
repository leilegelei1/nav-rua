"""Codex skill path / turn-input helpers."""

from __future__ import annotations

from pathlib import Path

from nav_robot_agent.agents.codex.agent import SkillSpec, _build_turn_input, _skills_manifest
from nav_robot_agent.agents.codex.vln_prompt import (
    ALL_NAV_SKILLS,
    BASE_SYSTEM_PROMPT,
    VLN_INSTRUCTION_NAV_SKILL,
    skill_specs_for_paths,
)


class _FakeCodex:
    class SkillInput:
        def __init__(self, name: str, path: str) -> None:
            self.name = name
            self.path = path

    class TextInput:
        def __init__(self, text: str) -> None:
            self.text = text


def test_skill_files_exist() -> None:
    for path in ALL_NAV_SKILLS:
        assert (path / "SKILL.md").is_file(), path
    assert "navigation agent" in BASE_SYSTEM_PROMPT.lower() or "MCP" in BASE_SYSTEM_PROMPT


def test_skill_specs_and_manifest() -> None:
    specs = skill_specs_for_paths((VLN_INSTRUCTION_NAV_SKILL,))
    assert len(specs) == 1
    assert specs[0].name == "vln-instruction-nav"
    assert specs[0].resolved_path().name == "SKILL.md"
    meta = _skills_manifest(specs)
    assert meta[0]["sha256"]
    assert Path(meta[0]["path"]).is_file()


def test_build_turn_input_with_skills() -> None:
    specs = [SkillSpec(name="vln-instruction-nav", path=VLN_INSTRUCTION_NAV_SKILL)]
    items = _build_turn_input(_FakeCodex, "go to the kitchen", specs)
    assert len(items) == 2
    assert items[0].name == "vln-instruction-nav"
    assert items[1].text.startswith("go to the kitchen")
    assert _build_turn_input(_FakeCodex, "hi", []) == "hi"
