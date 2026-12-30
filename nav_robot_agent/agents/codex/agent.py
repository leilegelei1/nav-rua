"""Codex SDK agent wired to ProviderGateway and one or more MCP servers."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nav_robot_agent.events import (
    AgentRunFinished,
    AgentRunStarted,
    AssistantText,
    ErrorEvent,
    EventBus,
    ReasoningSummary,
    ToolCall,
    ToolResult,
)

logger = logging.getLogger(__name__)

_MCP_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

DEFAULT_SYSTEM_PROMPT = (
    "You are a robot navigation agent. Act with the connected MCP tools."
)

CONTINUATION_NUDGE = (
    "You have not called execute_action('STOP') yet and the episode is still active. "
    "Continue executing the current subgoal using MCP tool calls "
    "(grounding/navigation/observation). Only end after calling STOP."
)


@dataclass(frozen=True)
class SkillSpec:
    """Explicit Codex skill reference (SKILL.md path)."""

    name: str
    path: str | Path

    def resolved_path(self) -> Path:
        path = Path(self.path)
        if path.is_dir():
            path = path / "SKILL.md"
        return path.resolve()


@dataclass(frozen=True)
class McpServerSpec:
    """One Codex MCP server entry (url XOR stdio command)."""

    name: str
    url: str | None = None
    command: list[str] | None = None
    timeout_s: int = 120
    supports_parallel_tool_calls: bool = False

    def __post_init__(self) -> None:
        if not _MCP_NAME_RE.match(self.name or ""):
            raise ValueError(
                f"invalid MCP server name {self.name!r}; use letters/digits/underscore"
            )
        has_url = bool(self.url)
        has_cmd = bool(self.command)
        if has_url == has_cmd:
            raise ValueError(
                f"MCP server {self.name!r} requires exactly one of url or command"
            )


@dataclass
class AgentResult:
    success: bool = False
    message: str = ""
    error: str | None = None
    turns_used: int = 0
    tool_calls: int = 0
    steps_used: int = 0
    model_calls: int = 0
    rejected_model_calls: int = 0
    elapsed_s: float = 0.0
    stop_reason: str | None = None


class CodexAgent:
    """Drive one instruction through the openai-codex SDK."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        reasoning_effort: str = "low",
        cwd: str | None = None,
        mcp_servers: list[McpServerSpec] | None = None,
        mcp_command: list[str] | None = None,
        mcp_url: str | None = None,
        mcp_name: str = "vlnce",
        mcp_timeout_s: int = 120,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        skills: list[SkillSpec] | None = None,
        lightweight: bool = False,
        model_context_window: int | None = None,
        config_overrides: tuple[str, ...] = (),
        compact_prompt: str | None = None,
        max_continuations: int = 0,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._reasoning_effort = reasoning_effort
        self._cwd = cwd or os.getcwd()
        self._mcp_servers = _resolve_mcp_servers(
            mcp_servers=mcp_servers,
            mcp_url=mcp_url,
            mcp_command=mcp_command,
            mcp_name=mcp_name,
            mcp_timeout_s=mcp_timeout_s,
        )
        self._system_prompt = system_prompt
        self._skills = list(skills or [])
        self._lightweight = lightweight
        self._model_context_window = model_context_window
        self._extra_config_overrides = tuple(config_overrides)
        self._compact_prompt = compact_prompt
        self._max_continuations = max(0, int(max_continuations))
        self._worker: threading.Thread | None = None
        self._state: dict[str, Any] = {}
        self._cancel_reason: str | None = None
        self._max_turns = 0
        self._request_lock = threading.Lock()

    def allow_model_request(self) -> bool:
        """Enforce max_turns on actual provider calls, not assistant prose."""
        with self._request_lock:
            count = int(self._state.get("model_calls", 0))
            if self._max_turns > 0 and count >= self._max_turns:
                rejected = int(self._state.get("rejected_model_calls", 0)) + 1
                self._state["rejected_model_calls"] = rejected
                self._state["stop_reason"] = "max_turns"
                if turn := self._state.get("turn"):
                    try:
                        turn.interrupt()
                    except Exception:
                        pass
                return False
            self._state["model_calls"] = count + 1
            return True

    def cancel(self, reason: str = "cancelled") -> None:
        self._cancel_reason = reason
        self._state["stop_reason"] = reason
        if turn := self._state.get("turn"):
            try:
                turn.interrupt()
            except Exception:
                pass
        if codex := self._state.get("codex"):
            try:
                codex.close()
            except Exception:
                pass

    def close(self) -> None:
        worker = self._worker
        if worker is not None and worker.is_alive():
            self.cancel(self._cancel_reason or "cancelled")
            worker.join(timeout=15)
        self._worker = None

    def run(
        self,
        *,
        instruction: str,
        event_bus: EventBus | None = None,
        session_dir: Path | None = None,
        model_endpoint: str | None = None,
        max_turns: int = 0,
        timeout_s: float = 0.0,
        max_continuations: int | None = None,
    ) -> AgentResult:
        try:
            import openai_codex
        except ImportError as exc:
            raise RuntimeError("pip install openai-codex") from exc

        if event_bus:
            event_bus.emit(
                AgentRunStarted(
                    instruction=instruction,
                    model=self._model,
                    agent_backend="codex",
                    tool_event_source="agent",
                )
            )

        skills_meta = _skills_manifest(self._skills)
        if session_dir is not None:
            session_dir = Path(session_dir)
            session_dir.mkdir(parents=True, exist_ok=True)
            instructions_path = session_dir / "codex_base_instructions.md"
            instructions_path.write_text(self._system_prompt, encoding="utf-8")
            (session_dir / "codex_user_input.md").write_text(instruction, encoding="utf-8")
            (session_dir / "skills_used.json").write_text(
                json.dumps(skills_meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            instructions_path = Path(self._cwd) / ".nav_robot_codex_instructions.md"
            instructions_path.write_text(self._system_prompt, encoding="utf-8")

        config_overrides = _sdk_config_overrides(
            mcp_servers=self._mcp_servers,
            reasoning_effort=self._reasoning_effort,
            instructions_file=instructions_path,
            model_endpoint=model_endpoint,
            lightweight=self._lightweight,
            model_context_window=self._model_context_window,
            compact_prompt=self._compact_prompt,
        ) + list(self._extra_config_overrides)

        env = {**os.environ}
        if model_endpoint:
            env["NAV_ROBOT_CODEX_KEY"] = self._api_key
        if session_dir is not None and model_endpoint:
            env["CODEX_HOME"] = str(session_dir.resolve() / ".codex")
            Path(env["CODEX_HOME"]).mkdir(parents=True, exist_ok=True)

        codex_config = openai_codex.CodexConfig(
            config_overrides=tuple(config_overrides),
            cwd=self._cwd,
            env=env,
            experimental_api=False,
        )
        turn_options = {
            "approval_mode": openai_codex.ApprovalMode.deny_all,
            "cwd": self._cwd,
            "model": self._model,
            "sandbox": openai_codex.Sandbox.full_access,
        }
        turn_input = _build_turn_input(openai_codex, instruction, self._skills)

        if timeout_s < 0:
            raise ValueError("timeout_s must be non-negative")
        self._cancel_reason = None
        self._max_turns = max_turns
        eff_max_continuations = (
            self._max_continuations
            if max_continuations is None
            else max(0, int(max_continuations))
        )
        state = self._state = {}
        stopped = threading.Event()

        def run_worker() -> None:
            try:
                self._run_sdk_session(
                    openai_codex,
                    codex_config,
                    turn_options,
                    turn_input,
                    max_turns,
                    state,
                    event_bus,
                    session_dir=session_dir,
                    max_continuations=eff_max_continuations,
                    timeout_s=timeout_s,
                )
            finally:
                stopped.set()

        worker = threading.Thread(target=run_worker, name="codex-sdk", daemon=True)
        self._worker = worker
        started = time.time()
        worker.start()
        interrupted = False
        timed_out = False
        try:
            completed = stopped.wait(timeout=timeout_s if timeout_s > 0 else None)
            timed_out = not completed
            if timed_out:
                self.cancel("wall_time_limit")
                # A blocked provider socket cannot always be cancelled promptly.
                # Return control to the session so its gateway/MCP can be closed.
                stopped.wait(timeout=15)
        except KeyboardInterrupt:
            interrupted = True
            self.cancel("interrupted")
            stopped.wait(timeout=15)

        elapsed = time.time() - started
        texts = state.get("texts", [])
        error = state.get("error")
        if timed_out:
            error = f"Wall time limit exceeded ({timeout_s:g}s)"
        stop_reason = state.get("stop_reason") or (
            "interrupted" if interrupted else None
        )
        message = "\n".join(texts) if texts else ("" if error else "Codex session ended without output")
        result = AgentResult(
            success=(
                bool(texts)
                and not error
                and not interrupted
                and stop_reason not in {"max_turns", "wall_time_limit", "cancelled"}
            ),
            message=message,
            error="Interrupted by user (Ctrl-C)" if interrupted else (str(error) if error else None),
            turns_used=int(state.get("turns", 0)),
            tool_calls=int(state.get("tool_calls", 0)),
            steps_used=int(state.get("steps", 0)),
            model_calls=int(state.get("model_calls", 0)),
            rejected_model_calls=int(state.get("rejected_model_calls", 0)),
            elapsed_s=elapsed,
            stop_reason=stop_reason,
        )
        if event_bus:
            event_bus.emit(
                AgentRunFinished(
                    success=result.success,
                    turns=result.turns_used,
                    steps=result.steps_used,
                    tool_calls=result.tool_calls,
                    message=result.message or (result.error or ""),
                    elapsed_s=result.elapsed_s,
                )
            )
        return result

    @staticmethod
    def _run_sdk_session(
        openai_codex: Any,
        config: Any,
        turn_options: dict[str, Any],
        turn_input: Any,
        max_turns: int,
        state: dict[str, Any],
        event_bus: EventBus | None,
        session_dir: Path | None = None,
        max_continuations: int = 0,
        timeout_s: float = 0.0,
    ) -> None:
        try:
            state.update(
                texts=[],
                turns=0,
                tool_calls=0,
                steps=0,
                pending_reasoning=False,
                artifact_index=0,
                stop_called=False,
                completed=False,
            )
            texts = state["texts"]
            artifacts_dir = None
            if session_dir is not None:
                artifacts_dir = Path(session_dir) / "artifacts"
                artifacts_dir.mkdir(parents=True, exist_ok=True)
            deadline = time.time() + timeout_s if timeout_s > 0 else None
            with openai_codex.Codex(config=config) as codex:
                state["codex"] = codex
                thread = codex.thread_start(**turn_options)
                state["thread"] = thread
                state["thread_id"] = str(thread.id)
                turn_input_current = turn_input
                continuations_used = 0
                while True:
                    state["completed"] = False
                    turn = thread.turn(turn_input_current, **turn_options)
                    state["turn"] = turn
                    for event in turn.stream():
                        method = _get(event, "method", "")
                        payload = _get(event, "payload")
                        if method == "turn/completed":
                            state["completed"] = True
                            break
                        if method != "item/completed":
                            continue
                        item = _unwrap(_get(payload, "item"))
                        item_type = str(_get(item, "type", ""))

                        if item_type == "reasoning":
                            state["pending_reasoning"] = True
                            if event_bus and (text := _reasoning_summary(item)):
                                event_bus.emit(ReasoningSummary(text=text))
                            continue

                        if item_type == "agentMessage":
                            if max_turns > 0 and state["turns"] >= max_turns:
                                state["stop_reason"] = "max_turns"
                                turn.interrupt()
                                return
                            text = str(_get(item, "text", "")).strip()
                            if text:
                                state["pending_reasoning"] = False
                                texts.append(text)
                                state["turns"] += 1
                                state["steps"] += 1
                                if event_bus:
                                    event_bus.emit(
                                        AssistantText(
                                            text=text,
                                            agent_step=state["steps"],
                                            turn=state["turns"],
                                        )
                                    )
                            continue

                        if item_type == "imageView":
                            state["pending_reasoning"] = False
                            state["tool_calls"] += 1
                            state["steps"] += 1
                            call_id = str(_get(item, "id", "") or f"call_{state['tool_calls']}")
                            path = str(_get(item, "path", "") or "")
                            arguments = {"path": path} if path else {}
                            result_payload = _persist_path_image(
                                path,
                                artifacts_dir=artifacts_dir,
                                state=state,
                            )
                            if event_bus:
                                event_bus.emit(
                                    ToolCall(
                                        call_id=call_id,
                                        tool_name="view_image",
                                        arguments=arguments,
                                        source_step=state["steps"],
                                        turn=state["turns"],
                                    )
                                )
                                event_bus.emit(
                                    ToolResult(
                                        call_id=call_id,
                                        tool_name="view_image",
                                        arguments=arguments,
                                        success=True,
                                        output=result_payload,
                                        tool_execution_seq=state["steps"],
                                        turn=state["turns"],
                                    )
                                )
                            continue

                        if item_type not in {
                            "mcpToolCall",
                            "dynamicToolCall",
                            "commandExecution",
                            "fileChange",
                        }:
                            continue

                        state["pending_reasoning"] = False
                        state["tool_calls"] += 1
                        state["steps"] += 1
                        name = str(_get(item, "tool", "") or _get(item, "name", "") or item_type)
                        arguments = _arguments(item)
                        call_id = str(_get(item, "id", "") or f"call_{state['tool_calls']}")
                        success = _tool_success(item)
                        if _is_stop_call(name, arguments):
                            state["stop_called"] = True
                        result_payload = _tool_result_payload(
                            item,
                            artifacts_dir=artifacts_dir,
                            state=state,
                        )
                        if event_bus:
                            event_bus.emit(
                                ToolCall(
                                    call_id=call_id,
                                    tool_name=name,
                                    arguments=arguments,
                                    source_step=state["steps"],
                                    turn=state["turns"],
                                )
                            )
                            event_bus.emit(
                                ToolResult(
                                    call_id=call_id,
                                    tool_name=name,
                                    arguments=arguments,
                                    success=success,
                                    output=result_payload,
                                    tool_execution_seq=state["steps"],
                                    turn=state["turns"],
                                )
                            )
                    if not state.get("completed"):
                        return
                    if (
                        state.get("stop_reason") is not None
                        or state.get("error")
                        or state.get("stop_called")
                    ):
                        return
                    if continuations_used >= max_continuations:
                        return
                    if max_turns > 0 and state["turns"] >= max_turns:
                        return
                    if deadline is not None and time.time() >= deadline:
                        return
                    continuations_used += 1
                    state["continuations_used"] = continuations_used
                    logger.info(
                        "continuing session %s after clean turn without STOP (%d/%d)",
                        state.get("thread_id"),
                        continuations_used,
                        max_continuations,
                    )
                    turn_input_current = CONTINUATION_NUDGE
        except Exception as exc:
            if state.get("stop_reason") in {"max_turns", "wall_time_limit", "interrupted", "cancelled"}:
                return
            import traceback

            state["error"] = f"{type(exc).__name__}: {exc}"
            state["traceback"] = traceback.format_exc()
            logger.error("codex session error: %s", state["error"])
            if event_bus:
                event_bus.emit(ErrorEvent(message=state["error"]))


def _skills_manifest(skills: list[SkillSpec]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for skill in skills:
        path = skill.resolved_path()
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else ""
        out.append(
            {
                "name": skill.name,
                "path": str(path),
                "sha256": digest,
            }
        )
    return out


def _build_turn_input(
    openai_codex: Any,
    instruction: str,
    skills: list[SkillSpec],
) -> Any:
    """String when no skills; otherwise SkillInput list + TextInput."""
    if not skills:
        return instruction
    items: list[Any] = []
    for skill in skills:
        path = skill.resolved_path()
        if not path.is_file():
            raise FileNotFoundError(f"skill file not found: {path}")
        items.append(openai_codex.SkillInput(name=skill.name, path=str(path)))
    items.append(openai_codex.TextInput(text=instruction))
    return items


def _resolve_mcp_servers(
    *,
    mcp_servers: list[McpServerSpec] | None,
    mcp_url: str | None,
    mcp_command: list[str] | None,
    mcp_name: str,
    mcp_timeout_s: int,
) -> list[McpServerSpec]:
    if mcp_servers is not None:
        if not mcp_servers:
            raise ValueError("mcp_servers must be non-empty")
        names = [s.name for s in mcp_servers]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate MCP server names: {names}")
        return list(mcp_servers)
    if mcp_url and mcp_command:
        raise ValueError("use mcp_servers, or mcp_url, or mcp_command — not both url and command")
    if mcp_url:
        return [
            McpServerSpec(name=mcp_name, url=mcp_url, timeout_s=mcp_timeout_s)
        ]
    if not mcp_command:
        raise ValueError("mcp_servers, mcp_url, or mcp_command is required")
    return [
        McpServerSpec(name=mcp_name, command=mcp_command, timeout_s=mcp_timeout_s)
    ]


def _sdk_config_overrides(
    *,
    mcp_servers: list[McpServerSpec],
    reasoning_effort: str,
    instructions_file: Path,
    model_endpoint: str | None,
    lightweight: bool = False,
    model_context_window: int | None = None,
    compact_prompt: str | None = None,
) -> list[str]:
    if not mcp_servers:
        raise ValueError("CodexAgent requires at least one MCP server")
    overrides = [
        f"model_instructions_file={json.dumps(str(instructions_file.resolve()))}",
        f'model_reasoning_effort="{reasoning_effort}"',
        # Third-party Chat Completions backends cannot host OpenAI web_search.
        'web_search="disabled"',
    ]
    if compact_prompt is not None:
        overrides.append(f"compact_prompt={json.dumps(compact_prompt)}")
    if lightweight:
        overrides.extend(
            [
                # VLN is a closed tool loop, not a coding session. Avoid injecting
                # coding-agent tools and thousands of tokens of unrelated skills.
                "features.shell_tool=false",
                "features.unified_exec=false",
                "features.view_image=false",
                "features.apps=false",
                "features.plugins=false",
                "features.skip_host_skill_discovery=true",
                "features.goals=false",
                "features.multi_agent=false",
                "features.collaboration_modes=false",
            ]
        )
    if model_context_window is not None:
        if model_context_window <= 0:
            raise ValueError("model_context_window must be positive")
        overrides.append(f"model_context_window={model_context_window}")
        overrides.append(
            f"model_auto_compact_token_limit={int(model_context_window * 0.75)}"
        )
    for server in mcp_servers:
        prefix = f"mcp_servers.{server.name}"
        overrides.append(
            f"{prefix}.supports_parallel_tool_calls="
            f"{str(server.supports_parallel_tool_calls).lower()}"
        )
        overrides.append(f"{prefix}.tool_timeout_sec={int(server.timeout_s)}")
        if server.url:
            overrides.append(f"{prefix}.url={json.dumps(server.url)}")
        else:
            assert server.command is not None
            command, *args = server.command
            overrides.append(f"{prefix}.command={json.dumps(command)}")
            overrides.append(f"{prefix}.args={json.dumps(args)}")
    if model_endpoint:
        overrides.extend(
            [
                'model_provider="nav_robot_proxy"',
                'model_providers.nav_robot_proxy.name="nav_robot_proxy"',
                f'model_providers.nav_robot_proxy.base_url="{model_endpoint}"',
                'model_providers.nav_robot_proxy.wire_api="responses"',
                'model_providers.nav_robot_proxy.env_key="NAV_ROBOT_CODEX_KEY"',
            ]
        )
    return overrides


def _get(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _unwrap(value: Any) -> Any:
    return getattr(value, "root", value)


def _arguments(item: Any) -> dict[str, Any]:
    value = _get(item, "arguments")
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def _is_stop_call(tool_name: str, arguments: Any) -> bool:
    """True when a tool call is execute_action(s) requesting the STOP action."""
    name = str(tool_name or "")
    if not (name.endswith("execute_action") or name.endswith("execute_actions")):
        return False
    if not isinstance(arguments, dict):
        return False
    action = arguments.get("action")
    if isinstance(action, str) and action.strip().upper() == "STOP":
        return True
    actions = arguments.get("actions")
    if isinstance(actions, str) and actions.strip().upper() == "STOP":
        return True
    if isinstance(actions, (list, tuple)):
        return any(
            isinstance(item, str) and item.strip().upper() == "STOP"
            for item in actions
        )
    return False


def _reasoning_summary(item: Any) -> str:
    value = _get(item, "summary") or _get(item, "content")
    if isinstance(value, str):
        return value.strip()
    if not isinstance(value, (list, tuple)):
        return ""
    parts = []
    for block in value:
        text = _get(_unwrap(block), "text", "")
        if text := str(text).strip():
            parts.append(text)
    return "\n\n".join(parts)


def _tool_success(item: Any) -> bool:
    result = _get(item, "result")
    if result is None:
        status = str(_get(item, "status", "")).lower()
        return status not in {"failed", "error"}
    if isinstance(result, dict):
        if "isError" in result:
            return not bool(result.get("isError"))
        if "success" in result:
            return bool(result.get("success"))
    return True


def _to_plain(value: Any) -> Any:
    """Convert pydantic/SDK objects into plain JSON-ish data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _to_plain(model_dump(mode="python", exclude_none=False))
        except TypeError:
            return _to_plain(model_dump())
    as_dict = getattr(value, "dict", None)
    if callable(as_dict):
        return _to_plain(as_dict())
    root = getattr(value, "root", None)
    if root is not None and root is not value:
        return _to_plain(root)
    return value


def _tool_result_payload(
    item: Any,
    *,
    artifacts_dir: Path | None = None,
    state: dict[str, Any] | None = None,
) -> Any:
    result = _get(item, "result")
    if result is None:
        return {"status": _get(item, "status")}
    # Codex returns McpToolCallResult (pydantic), not a plain dict.
    plain = _to_plain(result)
    if not isinstance(plain, dict):
        return plain
    # Avoid dumping huge base64 blobs into the console/JSONL.
    # Persist images under run_dir/artifacts so the web UI can display them.
    content = plain.get("content")
    if not isinstance(content, list):
        return plain
    summarized = []
    for block in content:
        block = _to_plain(block)
        if not isinstance(block, dict):
            summarized.append(block)
            continue
        if block.get("type") == "image":
            summarized.append(
                _persist_image_block(
                    block,
                    artifacts_dir=artifacts_dir,
                    state=state,
                )
            )
        else:
            summarized.append(block)
    return {**plain, "content": summarized}


def _persist_image_block(
    block: dict[str, Any],
    *,
    artifacts_dir: Path | None,
    state: dict[str, Any] | None,
) -> dict[str, Any]:
    import base64

    mime = str(block.get("mimeType") or block.get("mime_type") or "image/jpeg")
    data = block.get("data") or ""
    # Some transports nest base64 under image_url data URIs.
    if not data and isinstance(block.get("image_url"), str):
        url = block["image_url"]
        if url.startswith("data:") and "," in url:
            header, data = url.split(",", 1)
            if ";base64" in header and "image/" in header:
                mime = header.split(";")[0].removeprefix("data:") or mime
    summary: dict[str, Any] = {
        "type": "image",
        "mimeType": mime,
        "bytes": len(data) if isinstance(data, str) else 0,
    }
    if artifacts_dir is None or not isinstance(data, str) or not data:
        return summary
    ext = "jpg" if "jpeg" in mime else mime.split("/")[-1] or "bin"
    index = int((state or {}).get("artifact_index", 0)) + 1
    if state is not None:
        state["artifact_index"] = index
    filename = f"tool_{index}.{ext}"
    path = artifacts_dir / filename
    try:
        path.write_bytes(base64.b64decode(data))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to persist tool image %s: %s", path, exc)
        return summary
    summary["path"] = f"artifacts/{filename}"
    summary["bytes"] = path.stat().st_size
    return summary


def _persist_path_image(
    source: str,
    *,
    artifacts_dir: Path | None,
    state: dict[str, Any] | None,
) -> dict[str, Any]:
    """Copy a local image path (e.g. Codex view_image) into run artifacts for the web UI."""
    import shutil

    summary: dict[str, Any] = {"type": "image", "source": source}
    if not source or artifacts_dir is None:
        return summary
    src = Path(source)
    if not src.is_file():
        summary["error"] = "source image missing"
        return summary
    ext = src.suffix.lstrip(".") or "jpg"
    index = int((state or {}).get("artifact_index", 0)) + 1
    if state is not None:
        state["artifact_index"] = index
    filename = f"tool_{index}.{ext}"
    dest = artifacts_dir / filename
    try:
        shutil.copyfile(src, dest)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to copy view_image %s -> %s: %s", src, dest, exc)
        summary["error"] = str(exc)
        return summary
    summary["path"] = f"artifacts/{filename}"
    summary["mimeType"] = "image/jpeg" if ext.lower() in {"jpg", "jpeg"} else f"image/{ext}"
    summary["bytes"] = dest.stat().st_size
    return {"content": [summary]}
