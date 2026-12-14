"""Read trajectory.jsonl for the experiment lab run store."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def project_events(events: list[dict[str, Any]], *, name: str) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    tools: list[dict[str, Any]] = []
    instruction = ""
    model = ""
    started = None
    ended = None
    success = None

    for index, event in enumerate(events):
        kind = event.get("type")
        timestamp = event.get("timestamp")
        if timestamp is not None:
            started = timestamp if started is None else min(started, timestamp)
        if kind in {"SessionStart", "AgentRunStarted", "SessionOpened"}:
            instruction = event.get("task") or event.get("instruction") or instruction
            model = event.get("model") or model
        elif kind in {"AssistantText", "ReasoningSummary", "ErrorEvent"}:
            messages.append(
                {
                    "type": kind,
                    "timestamp": timestamp,
                    "text": event.get("text") or event.get("message") or "",
                }
            )
        elif kind == "ToolCall":
            tools.append(
                {
                    "id": event.get("call_id") or f"call_{index}",
                    "name": event.get("tool_name", ""),
                    "arguments": event.get("arguments", {}),
                    "status": "submitted",
                    "timestamp": timestamp,
                }
            )
        elif kind == "ToolResult":
            call_id = event.get("call_id")
            match = next((item for item in tools if item["id"] == call_id), None)
            payload = {
                "id": call_id or f"result_{index}",
                "name": event.get("tool_name", ""),
                "arguments": event.get("arguments", {}),
                "status": "completed" if event.get("success", True) else "failed",
                "output": event.get("output"),
                "timestamp": timestamp,
            }
            if match is None:
                tools.append(payload)
            else:
                match.update(payload)
        elif kind in {"SessionEnd", "AgentRunFinished", "SessionClosed"}:
            ended = timestamp
            if "success" in event:
                success = event.get("success")

    return {
        "name": name,
        "instruction": instruction,
        "model": model,
        "started_at": started,
        "ended_at": ended,
        "success": success,
        "messages": messages,
        "tools": tools,
        "event_count": len(events),
    }


class RunReader:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.run_id = hashlib.sha256(str(self.run_dir).encode()).hexdigest()[:12]
        self._offset = 0
        self._events: list[dict[str, Any]] = []

    def poll(self) -> dict[str, Any]:
        path = self.run_dir / "trajectory.jsonl"
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                handle.seek(self._offset)
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self._events.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                self._offset = handle.tell()
        result_path = self.run_dir / "result.json"
        result = {}
        if result_path.is_file():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                result = {}
        state = project_events(self._events, name=self.run_dir.name)
        if result:
            state["result"] = result
            if state.get("success") is None and "success" in result:
                state["success"] = result.get("success")
        state["run_id"] = self.run_id
        state["run_dir"] = str(self.run_dir)
        state["revision"] = f"{len(self._events)}:{self._offset}"
        return state
