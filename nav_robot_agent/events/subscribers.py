"""Event subscribers for console output and JSONL persistence."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import IO, Any

from nav_robot_agent.events.core import (
    AgentRunFinished,
    AgentRunStarted,
    AssistantText,
    ErrorEvent,
    Event,
    EventBus,
    ToolCall,
    ToolResult,
)


class EventSubscriptions:
    """Register subscribers with failure isolation."""

    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self._subscribers: list[tuple[Any, Callable[[Event], None]]] = []
        self._errors: dict[str, str] = {}
        self._error_lock = threading.Lock()

    @property
    def errors(self) -> dict[str, str]:
        with self._error_lock:
            return dict(self._errors)

    def _record_error(self, name: str, error: Exception) -> None:
        message = f"{type(error).__name__}: {error}"
        with self._error_lock:
            self._errors[name] = message
        logging.getLogger(__name__).warning("Event output failed (%s): %s", name, message)

    def add(self, subscriber: Callable[[Event], None]) -> None:
        name = f"event_output/{len(self._subscribers)}/{type(subscriber).__name__}"
        lock = threading.Lock()
        failed = False

        def deliver(event: Event) -> None:
            nonlocal failed
            with lock:
                if failed:
                    return
                try:
                    subscriber(event)
                except Exception as exc:
                    failed = True
                    self._record_error(name, exc)

        self._bus.subscribe(deliver)
        self._subscribers.append((subscriber, deliver))

    def close(self) -> None:
        subscribers, self._subscribers = self._subscribers, []
        for _, callback in subscribers:
            self._bus.unsubscribe(callback)
        first_error: Exception | None = None
        for index in reversed(range(len(subscribers))):
            subscriber, _ = subscribers[index]
            close = getattr(subscriber, "close", None)
            if close is not None:
                try:
                    close()
                except Exception as exc:
                    self._record_error(
                        f"event_output/{index}/{type(subscriber).__name__}/close",
                        exc,
                    )
                    first_error = first_error or exc
        if first_error is not None:
            raise first_error


class EventJsonlSubscriber:
    """Append session events to trajectory.jsonl."""

    def __init__(self, session_dir: str | Path) -> None:
        directory = Path(session_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self._path = directory / "trajectory.jsonl"
        self._file: IO[str] | None = open(self._path, "a", buffering=1, encoding="utf-8")

    @property
    def path(self) -> Path:
        return self._path

    def __call__(self, event: Event) -> None:
        if self._file is None:
            return
        record = event_to_record(event)
        self._file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        if isinstance(event, AgentRunFinished):
            self._file.flush()

    def close(self) -> None:
        if self._file:
            stream, self._file = self._file, None
            try:
                stream.flush()
            finally:
                stream.close()


def event_to_record(event: Event) -> dict[str, Any]:
    """Convert an Event dataclass into a JSONL-compatible dictionary."""
    record = asdict(event)
    record["timestamp"] = record.pop("timestamp_unix_s")
    if isinstance(event, AssistantText):
        record["step"] = record.pop("agent_step")
    elif isinstance(event, (ToolCall, ErrorEvent)):
        record["step"] = record.pop("source_step")
    elif isinstance(event, ToolResult):
        record["step"] = record.pop("tool_execution_seq")
    if isinstance(event, AgentRunStarted):
        record["task"] = record.pop("instruction")
    record["type"] = {
        AgentRunStarted: "SessionStart",
        AgentRunFinished: "SessionEnd",
    }.get(type(event), type(event).__name__)
    return {
        key: value
        for key, value in record.items()
        if value is not None and value != "" and value != {} and value != []
    }
