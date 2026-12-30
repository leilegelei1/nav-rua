"""Tests for V4.1 keyframe-point navigation prompts."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nav_robot_agent.agents.codex.vln_prompt import (
    OBJECT_GOAL_MAPPED_SKILL,
    build_objectnav_memory_prompt,
)

_SKILL_MD = (OBJECT_GOAL_MAPPED_SKILL / "SKILL.md").read_text(encoding="utf-8")


def test_skill_references_navigate_to_keyframe_point() -> None:
    assert "navigate_to_keyframe_point" in _SKILL_MD
    assert "object-goal-mapped" in _SKILL_MD


def test_memory_prompt_references_navigate_to_keyframe_point() -> None:
    prompt = build_objectnav_memory_prompt("chair", "Find a chair.")
    assert "navigate_to_keyframe_point" in prompt


def test_memory_prompt_drops_plan_and_follow() -> None:
    prompt = build_objectnav_memory_prompt("chair", "Find a chair.")
    assert "plan_to_pose" not in prompt
    assert "follow_path" not in prompt
