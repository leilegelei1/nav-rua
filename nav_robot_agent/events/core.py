"""Event types and thread-safe EventBus."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class Event:
    timestamp_unix_s: float = field(default_factory=time.time)
    session_id: str = ""
    event_seq: int = 0


@dataclass
class SessionOpened(Event):
    instruction: str = ""


@dataclass
class SessionClosed(Event):
    success: bool = True
    message: str = ""


@dataclass
class AgentRunStarted(Event):
    agent_backend: str = ""
    instruction: str = ""
    model: str = ""
    tool_event_source: Literal["agent", "execution"] = "agent"


@dataclass
class AgentRunFinished(Event):
    success: bool = False
    turns: int = 0
    steps: int = 0
    tool_calls: int = 0
    message: str = ""
    elapsed_s: float = 0.0


@dataclass
class ReasoningSummary(Event):
    text: str = ""


@dataclass
class AssistantText(Event):
    text: str = ""
    agent_step: int = 0
    turn: int = 0


@dataclass
class ToolCall(Event):
    call_id: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    source_step: int = 0
    turn: int = 0


@dataclass
class ToolResult(Event):
    call_id: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    success: bool = True
    output: Any = None
    tool_execution_seq: int = 0
    turn: int = 0


@dataclass
class ErrorEvent(Event):
    message: str = ""
    source_step: int = 0
    turn: int = 0


class EventBus:
    """Thread-safe publish/subscribe bus."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._handlers: list[Callable[[Event], None]] = []
        self._history: list[Event] = []
        self._next_seq = 1

    def subscribe(self, handler: Callable[[Event], None]) -> None:
        with self._lock:
            self._handlers.append(handler)

    def unsubscribe(self, handler: Callable[[Event], None]) -> None:
        with self._lock:
            self._handlers = [h for h in self._handlers if h is not handler]

    def emit(self, event: Event) -> None:
        with self._lock:
            event.event_seq = self._next_seq
            self._next_seq += 1
            self._history.append(event)
            handlers = list(self._handlers)
        for handler in handlers:
            handler(event)

    def replay(self) -> list[Event]:
        with self._lock:
            return list(self._history)
