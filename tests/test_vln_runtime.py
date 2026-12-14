"""Runtime configuration and run-record regression tests."""

import json

from nav_robot_agent.agents.codex.agent import (
    AgentResult,
    CodexAgent,
    McpServerSpec,
    _sdk_config_overrides,
)
from nav_robot_agent.events import AssistantText
from nav_robot_agent.runner import agent_result_payload


def test_lightweight_vln_disables_coding_tools_and_sets_real_context_limit(tmp_path):
    values = _sdk_config_overrides(
        mcp_servers=[McpServerSpec(name="vlnce", url="http://127.0.0.1:8767/mcp")],
        reasoning_effort="low",
        instructions_file=tmp_path / "prompt.md",
        model_endpoint="http://127.0.0.1:9999/v1",
        lightweight=True,
        model_context_window=32768,
    )
    assert "features.shell_tool=false" in values
    assert "features.unified_exec=false" in values
    assert "features.skip_host_skill_discovery=true" in values
    assert "model_context_window=32768" in values
    assert "model_auto_compact_token_limit=24576" in values


def test_normal_agent_keeps_coding_tools(tmp_path):
    values = _sdk_config_overrides(
        mcp_servers=[McpServerSpec(name="vlnce", command=["python", "-m", "mcp_vlnce"])],
        reasoning_effort="low",
        instructions_file=tmp_path / "prompt.md",
        model_endpoint=None,
    )
    assert not any(value.startswith("features.shell_tool") for value in values)
    assert not any(value.startswith("model_context_window") for value in values)


def test_model_budget_counts_only_forwarded_requests():
    agent = CodexAgent(
        model="test",
        api_key="test",
        mcp_servers=[McpServerSpec(name="vlnce", url="http://127.0.0.1:8767/mcp")],
    )
    agent._max_turns = 2
    assert [agent.allow_model_request() for _ in range(4)] == [True, True, False, False]
    assert agent._state["model_calls"] == 2
    assert agent._state["rejected_model_calls"] == 2
    assert agent._state["stop_reason"] == "max_turns"


def test_agent_result_schema_is_shared_by_all_entrypoints():
    result = AgentResult(
        success=True,
        message="arrived",
        turns_used=2,
        tool_calls=3,
        steps_used=5,
        model_calls=2,
        elapsed_s=1.25,
    )
    assert agent_result_payload(result) == {
        "success": True,
        "message": "arrived",
        "error": None,
        "turns": 2,
        "tool_calls": 3,
        "steps": 5,
        "elapsed_s": 1.25,
        "stop_reason": None,
    }


def test_run_directory_retries_same_timestamp(tmp_path, monkeypatch):
    from datetime import datetime
    from nav_robot_agent import config

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 7, 12, 0, 0)

    monkeypatch.setattr(config, "datetime", FrozenDateTime)
    first = config.make_run_dir(tmp_path)
    second = config.make_run_dir(tmp_path)
    assert first.name == "run_20261207_120000"
    assert second.name == "run_20261207_120000_001"


def test_run_store_tracks_metadata_and_reads_events(tmp_path):
    from nav_robot_agent.run_store import RunStore

    store = RunStore()
    run_dir = tmp_path / "run_one"
    run_dir.mkdir()
    run_id = store.create(run_dir, instruction="go forward")
    (run_dir / "trajectory.jsonl").write_text(
        json.dumps({"type": "AssistantText", "text": "done", "timestamp": 1.0}) + "\n"
    )
    store.finish(run_id, {"success": True})
    state = store.state(run_id)
    assert state["running"] is False
    assert state["success"] is True
    assert state["instruction"] == "go forward"
    assert state["messages"] == [
        {"type": "AssistantText", "timestamp": 1.0, "text": "done"}
    ]


def test_agent_turn_records_result_and_closes_agent(tmp_path):
    from nav_robot_agent.runner import recorded_session, run_agent_turn

    class FakeAgent:
        closed = False

        def run(self, **kwargs):
            kwargs["event_bus"].emit(AssistantText(text="done"))
            return AgentResult(success=True, message="done", turns_used=1)

        def close(self):
            self.closed = True

    agent = FakeAgent()
    result = {"run_dir": str(tmp_path)}
    with recorded_session(tmp_path) as recorder:
        run_agent_turn(
            agent=agent,
            instruction="test",
            run_dir=tmp_path,
            model_endpoint="http://127.0.0.1:9999/v1",
            result=result,
            recorder=recorder,
            failure_label="Test turn",
        )
    assert agent.closed is True
    assert result["success"] is True
    records = [
        json.loads(line)
        for line in (tmp_path / "trajectory.jsonl").read_text().splitlines()
    ]
    assert [record["type"] for record in records] == [
        "SessionOpened",
        "AssistantText",
        "SessionClosed",
    ]
