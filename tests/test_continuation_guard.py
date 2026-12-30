"""Continuation guard tests: STOP detection, batch default, prompt rules."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from nav_robot_agent.agents.codex.agent import (
    CONTINUATION_NUDGE,
    CodexAgent,
    McpServerSpec,
    _is_stop_call,
)
from nav_robot_agent.agents.codex.vln_prompt import (
    BASE_SYSTEM_PROMPT,
    VLN_INSTRUCTION_NAV_SKILL,
    build_vln_user_prompt,
)

# mcp_vlnce lives under mcps/; make it importable when running from a worktree.
_MCPS_DIR = str(Path(__file__).resolve().parents[1] / "mcps")
if _MCPS_DIR not in sys.path:
    sys.path.insert(0, _MCPS_DIR)

from nav_robot_agent.opennav_batch import OpenNavBatchRunner


def test_stop_call_detection() -> None:
    assert _is_stop_call("execute_action", {"action": "STOP"})
    assert _is_stop_call("vlnce_execute_action", {"action": "stop"})
    assert _is_stop_call(
        "mcp__vlnce__execute_actions", {"actions": ["MOVE_FORWARD", "STOP"]}
    )
    assert _is_stop_call("execute_actions", {"actions": ["STOP"]})
    assert not _is_stop_call("execute_action", {"action": "MOVE_FORWARD"})
    assert not _is_stop_call(
        "execute_actions", {"actions": ["TURN_LEFT", "MOVE_FORWARD"]}
    )
    assert not _is_stop_call("get_observation", {"action": "STOP"})
    assert not _is_stop_call("execute_action", {})


def test_agent_max_continuations_default_and_kwarg(tmp_path: Path) -> None:
    base = dict(
        model="m",
        api_key="k",
        cwd=str(tmp_path),
        mcp_servers=[McpServerSpec(name="vlnce", url="http://mcp")],
    )
    assert CodexAgent(**base)._max_continuations == 0
    assert CodexAgent(**base, max_continuations=3)._max_continuations == 3


def test_opennav_runner_default_max_continuations(tmp_path: Path) -> None:
    runner = OpenNavBatchRunner(
        model="m",
        provider_url="http://provider",
        api_key="k",
        model_endpoint="http://endpoint",
        vlnce_url="http://vlnce",
        mcp_url="http://mcp",
        map_root=str(tmp_path / "maps"),
        output_dir=tmp_path / "runs",
    )
    assert runner.max_continuations == 3


def test_vln_prompts_contain_non_privileged_rules() -> None:
    skill = (VLN_INSTRUCTION_NAV_SKILL / "SKILL.md").read_text(encoding="utf-8")
    user_prompt = build_vln_user_prompt("Walk into the kitchen and stop by the counter.")
    combined = "\n".join([BASE_SYSTEM_PROMPT, user_prompt, skill])

    # Act immediately after writing the Plan in the same turn.
    assert "IMMEDIATELY call the first observation/grounding/movement tool" in (
        BASE_SYSTEM_PROMPT
    )
    assert "same turn" in skill
    assert "同一回合" in user_prompt

    # Near-accessible-corner stop rule.
    assert "Near-accessible-corner stop rule" in BASE_SYSTEM_PROMPT
    assert "near accessible side" in BASE_SYSTEM_PROMPT
    assert "近侧可到达处 STOP" in user_prompt
    assert "Near-accessible-corner stop" in skill

    # Relax redundant get_pose_history loops once inside the destination room.
    assert "relax redundant `get_pose_history` turn loops" in BASE_SYSTEM_PROMPT
    assert "artificial extra turns" in skill
    assert "不要为凑 instruction_match.matches=true" in user_prompt

    # Prefer one scan_in_place at multi-way intersections.
    assert "scan_in_place" in combined
    assert "all doorways in one pass" in BASE_SYSTEM_PROMPT
    assert "all doorways in a single pass" in skill
    assert "一次 scan_in_place" in user_prompt


def _install_fake_codex(monkeypatch, make_events):
    inputs: list[object] = []

    class FakeTurn:
        def __init__(self, events) -> None:
            self._events = events

        def stream(self):
            yield from self._events

        def interrupt(self) -> None:
            pass

    class FakeThread:
        id = "thread-1"

        def turn(self, turn_input, **options):
            inputs.append(turn_input)
            return FakeTurn(make_events(len(inputs)))

    class FakeCodex:
        def __init__(self, config=None) -> None:
            self.config = config

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def thread_start(self, **options):
            return FakeThread()

        def close(self) -> None:
            pass

    class FakeCodexConfig:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class _Input:
        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)

    fake = types.SimpleNamespace(
        Codex=FakeCodex,
        CodexConfig=FakeCodexConfig,
        ApprovalMode=types.SimpleNamespace(deny_all="deny_all"),
        Sandbox=types.SimpleNamespace(full_access="full_access"),
        SkillInput=_Input,
        TextInput=_Input,
    )
    monkeypatch.setitem(sys.modules, "openai_codex", fake)
    return inputs


def _clean_turn_events(*, stop_call: bool = False):
    events = []
    if stop_call:
        item = types.SimpleNamespace(
            type="mcpToolCall",
            tool="execute_action",
            arguments={"action": "STOP"},
            id="call-1",
        )
        events.append({"method": "item/completed", "payload": {"item": item}})
    message = types.SimpleNamespace(type="agentMessage", text="working")
    events.append({"method": "item/completed", "payload": {"item": message}})
    events.append({"method": "turn/completed"})
    return events


def test_continues_clean_turn_without_stop(monkeypatch, tmp_path: Path) -> None:
    inputs = _install_fake_codex(monkeypatch, lambda n: _clean_turn_events())
    agent = CodexAgent(
        model="m",
        api_key="k",
        cwd=str(tmp_path),
        mcp_servers=[McpServerSpec(name="vlnce", url="http://mcp")],
        max_continuations=2,
    )
    result = agent.run(instruction="go to kitchen")
    assert result.success is True
    assert inputs == ["go to kitchen", CONTINUATION_NUDGE, CONTINUATION_NUDGE]


def test_no_continuation_after_stop(monkeypatch, tmp_path: Path) -> None:
    inputs = _install_fake_codex(
        monkeypatch, lambda n: _clean_turn_events(stop_call=True)
    )
    agent = CodexAgent(
        model="m",
        api_key="k",
        cwd=str(tmp_path),
        mcp_servers=[McpServerSpec(name="vlnce", url="http://mcp")],
        max_continuations=2,
    )
    result = agent.run(instruction="go to kitchen")
    assert result.success is True
    assert inputs == ["go to kitchen"]
