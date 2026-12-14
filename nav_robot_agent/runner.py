"""Shared building blocks for Agent run sessions.

The experiment lab uses the same event subscribers and result schema.
Keeping those mechanics here makes the control flow easier to follow
without changing the persisted run format.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nav_robot_agent.agents.codex import AgentResult, CodexAgent
from nav_robot_agent.events import (
    EventBus,
    EventJsonlSubscriber,
    EventSubscriptions,
    SessionClosed,
    SessionOpened,
)
from nav_robot_agent.ui.console import ConsoleSubscriber

logger = logging.getLogger(__name__)


def agent_result_payload(result: AgentResult) -> dict[str, Any]:
    """Return the common ``result.json`` fields for an Agent run."""
    return {
        "success": result.success,
        "message": result.message,
        "error": result.error,
        "turns": result.turns_used,
        "tool_calls": result.tool_calls,
        "steps": result.steps_used,
        "elapsed_s": result.elapsed_s,
        "stop_reason": result.stop_reason,
    }


@dataclass
class SessionRecorder:
    """Own an event bus and its console/JSONL subscribers for one run."""

    run_dir: Path
    bus: EventBus
    subscriptions: EventSubscriptions

    @classmethod
    def create(cls, run_dir: Path) -> SessionRecorder:
        bus = EventBus()
        subscriptions = EventSubscriptions(bus)
        subscriptions.add(ConsoleSubscriber())
        subscriptions.add(EventJsonlSubscriber(run_dir))
        return cls(run_dir=run_dir, bus=bus, subscriptions=subscriptions)

    def opened(self, instruction: str) -> None:
        self.bus.emit(
            SessionOpened(instruction=instruction, session_id=self.run_dir.name)
        )

    def closed(self, *, success: bool, message: str) -> None:
        self.bus.emit(
            SessionClosed(
                success=success,
                message=message,
                session_id=self.run_dir.name,
            )
        )

    def close(self) -> None:
        self.subscriptions.close()


@contextmanager
def recorded_session(run_dir: Path) -> Iterator[SessionRecorder]:
    recorder = SessionRecorder.create(run_dir)
    try:
        yield recorder
    finally:
        try:
            recorder.close()
        except Exception:
            logger.exception("Failed to close event subscriptions")


def write_run_result(run_dir: Path, payload: dict[str, Any]) -> None:
    (run_dir / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_agent_turn(
    *,
    agent: CodexAgent,
    instruction: str,
    run_dir: Path,
    model_endpoint: str,
    max_turns: int = 0,
    timeout_s: float = 0.0,
    result: dict[str, Any],
    recorder: SessionRecorder,
    failure_label: str,
    after_run: Callable[[dict[str, Any], AgentResult], None] | None = None,
) -> dict[str, Any]:
    """Run one Agent, record lifecycle events, and always close the Agent."""
    recorder.opened(instruction)
    try:
        agent_result = agent.run(
            instruction=instruction,
            event_bus=recorder.bus,
            session_dir=run_dir,
            model_endpoint=model_endpoint,
            max_turns=max_turns,
            timeout_s=timeout_s,
        )
        result.update(agent_result_payload(agent_result))
        if after_run is not None:
            after_run(result, agent_result)
        recorder.closed(
            success=bool(result.get("success")),
            message=agent_result.message or (agent_result.error or ""),
        )
    except Exception as exc:
        logger.exception("%s failed", failure_label)
        result.update({"success": False, "error": f"{type(exc).__name__}: {exc}"})
        recorder.closed(success=False, message=str(exc))
    finally:
        try:
            agent.close()
        except Exception:
            logger.exception("Failed to close Codex agent")
    return result
