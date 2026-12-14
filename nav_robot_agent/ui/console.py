"""Simple Rich console rendering for agent events."""

from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from nav_robot_agent.events import (
    AgentRunFinished,
    AgentRunStarted,
    AssistantText,
    ErrorEvent,
    Event,
    ReasoningSummary,
    ToolCall,
    ToolResult,
)

console = Console(highlight=False)


def _format_tool_output(output: Any) -> str:
    """Compact tool output for the terminal; never dump raw image base64."""
    if output is None:
        return ""
    if isinstance(output, str):
        return output if len(output) < 2000 else f"{output[:200]}… ({len(output)} chars)"
    if isinstance(output, dict):
        content = output.get("content")
        if isinstance(content, list):
            lines: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    lines.append(str(block))
                    continue
                if block.get("type") == "image":
                    path = block.get("path") or ""
                    mime = block.get("mimeType") or block.get("mime_type") or "image"
                    nbytes = block.get("bytes")
                    size = f", {nbytes} bytes" if nbytes is not None else ""
                    lines.append(f"[image] {path or mime}{size}")
                elif block.get("type") == "text" and block.get("text") is not None:
                    text = str(block["text"])
                    lines.append(text if len(text) < 2000 else f"{text[:500]}… ({len(text)} chars)")
                else:
                    lines.append(json.dumps(block, ensure_ascii=False, default=str))
            return "\n".join(lines)
        return json.dumps(output, ensure_ascii=False, indent=2, default=str)
    return str(output)


class ConsoleRenderer:
    """Print agent events to the terminal."""

    def render(self, event: Event) -> None:
        if isinstance(event, AgentRunStarted):
            console.print(
                Panel.fit(
                    Text.assemble(
                        ("agent=", "dim"),
                        (event.agent_backend or "codex", "cyan"),
                        ("  model=", "dim"),
                        (event.model or "?", "cyan"),
                        ("\n", ""),
                        (event.instruction, ""),
                    ),
                    title="session start",
                    border_style="blue",
                )
            )
            return

        if isinstance(event, ReasoningSummary):
            console.print(Text("reasoning", style="bold dim"))
            console.print(event.text)
            return

        if isinstance(event, AssistantText):
            console.print(Text(f"assistant [{event.turn}]", style="bold magenta"))
            console.print(event.text)
            return

        if isinstance(event, ToolCall):
            console.print(
                Text.assemble(
                    ("tool call ", "bold yellow"),
                    (event.tool_name, "cyan"),
                    (f"  {event.arguments}", "dim"),
                )
            )
            return

        if isinstance(event, ToolResult):
            style = "green" if event.success else "red"
            console.print(
                Text.assemble(
                    ("tool result ", f"bold {style}"),
                    (event.tool_name, "cyan"),
                    (f"  success={event.success}", "dim"),
                )
            )
            formatted = _format_tool_output(event.output)
            if formatted:
                console.print(formatted, markup=False)
            return

        if isinstance(event, ErrorEvent):
            console.print(Text(f"error: {event.message}", style="bold red"))
            return

        if isinstance(event, AgentRunFinished):
            style = "bold green" if event.success else "bold red"
            console.print(
                Text(
                    f"session end │ {'success' if event.success else 'failed'} │ "
                    f"turns={event.turns} tool_calls={event.tool_calls} "
                    f"elapsed={event.elapsed_s:.1f}s",
                    style=style,
                )
            )
            if event.message:
                console.print(event.message)
            return

    def close(self) -> None:
        return


class ConsoleSubscriber:
    """Deliver events to ConsoleRenderer."""

    def __init__(self, renderer: ConsoleRenderer | None = None) -> None:
        self._renderer = renderer or ConsoleRenderer()

    def __call__(self, event: Event) -> None:
        self._renderer.render(event)

    def close(self) -> None:
        self._renderer.close()
