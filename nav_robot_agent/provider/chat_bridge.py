"""Convert OpenAI Responses API payloads to/from Chat Completions."""

from __future__ import annotations

import json
import logging
import re
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_IMAGE_TYPES = {"input_image", "output_image", "image"}
_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>",
    re.IGNORECASE | re.DOTALL,
)
_FUNCTION_TAG_RE = re.compile(
    r"<function\s*=\s*([^>\s]+)\s*>(.*?)</function>",
    re.IGNORECASE | re.DOTALL,
)
_PARAMETER_TAG_RE = re.compile(
    r"<parameter\s*=\s*([^>\s]+)\s*>(.*?)</parameter>",
    re.IGNORECASE | re.DOTALL,
)
_THINK_TAG_RE = re.compile(r"</?\s*think\s*>", re.IGNORECASE)
TOOL_CALL_FORMATS = ("auto", "openai", "qwen_xml")


def target_url(upstream_base_url: str, request_path: str) -> str:
    parsed = urlsplit(request_path)
    path = parsed.path
    if path.startswith("/v1/"):
        path = path[len("/v1") :]
    if path in {"/responses", "/", ""}:
        path = "/chat/completions"
    target = upstream_base_url.rstrip("/") + path
    return f"{target}?{parsed.query}" if parsed.query else target


def prune_history_images(
    messages: list[dict[str, Any]], max_images: int
) -> list[dict[str, Any]]:
    """Keep only the last ``max_images`` image_url parts; stub out older ones."""
    if max_images <= 0:
        return messages
    total = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            total += sum(
                1
                for part in content
                if isinstance(part, dict) and part.get("type") == "image_url"
            )
    to_drop = total - max_images
    if to_drop <= 0:
        return list(messages)
    pruned: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            pruned.append(message)
            continue
        replaced = False
        new_content: list[Any] = []
        for part in content:
            if (
                to_drop > 0
                and isinstance(part, dict)
                and part.get("type") == "image_url"
            ):
                new_content.append(
                    {"type": "text", "text": "[earlier observation image omitted]"}
                )
                to_drop -= 1
                replaced = True
            else:
                new_content.append(part)
        if replaced:
            new_message = dict(message)
            new_message["content"] = new_content
            pruned.append(new_message)
        else:
            pruned.append(message)
    return pruned


def encode_request(
    request: dict[str, Any],
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    hoist_tool_images: bool = True,
    max_history_images: int | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Responses request body -> Chat Completions request body.

    Returns ``(chat_body, routes)``. ``routes`` maps flattened Chat tool names
    back to Responses ``(namespace, name)`` so Codex can dispatch MCP calls.
    """
    messages = coalesce_system_messages(
        responses_messages(
            request.get("instructions"),
            request.get("input", []),
            hoist_tool_images=hoist_tool_images,
        )
    )
    if max_history_images is not None and max_history_images > 0:
        messages = prune_history_images(messages, int(max_history_images))
    flat_tools, routes = flatten_tools(request.get("tools") or [])
    tools: list[dict[str, Any]] = []
    for tool in flat_tools:
        # Hosted Responses tools (web_search, etc.) have no Chat Completions
        # equivalent; skip them so third-party OpenAI-compatible backends work.
        if not tool.get("name"):
            logger.debug("Skipping non-function Responses tool: %r", tool.get("type"))
            continue
        function = function_tool(tool)
        tools.append(
            {
                "type": "function",
                "function": {key: value for key, value in function.items() if key != "type"},
            }
        )
    body: dict[str, Any] = {
        "model": request.get("model"),
        "messages": messages,
        "stream": False,
    }
    if tools:
        body["tools"] = tools
    for key in ("temperature", "top_p", "max_tokens", "parallel_tool_calls"):
        if key in request:
            body[key] = request[key]
    if "tool_choice" in request:
        body["tool_choice"] = request["tool_choice"]
    if enable_thinking is not None:
        existing_ctk = request.get("chat_template_kwargs")
        if not isinstance(existing_ctk, dict):
            existing_ctk = {}
        body["chat_template_kwargs"] = {**existing_ctk, "enable_thinking": bool(enable_thinking)}
    eff = reasoning_effort or request.get("reasoning_effort")
    if eff:
        body["reasoning_effort"] = str(eff)
    return body, routes


def flatten_tools(
    tools: list[Any],
    *,
    namespace: str | None = None,
    routes: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Expand Responses ``namespace`` tools into flat Chat Completions names."""
    routes = {} if routes is None else routes
    flattened: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "namespace":
            child_ns = str(tool.get("name") or "")
            children, routes = flatten_tools(
                tool.get("tools") or [],
                namespace=child_ns or namespace,
                routes=routes,
            )
            flattened.extend(children)
            continue
        if tool.get("type") not in {None, "function"} and not tool.get("name"):
            # e.g. hosted web_search without a callable name
            continue
        name = str(tool.get("name") or "")
        if not name:
            continue
        flat_name = f"{namespace}__{name}" if namespace else name
        route = {
            "name": name,
            "namespace": namespace,
            "type": tool.get("type") or "function",
        }
        routes[flat_name] = route
        # Short-name alias when unique: models often drop the MCP prefix.
        if name and name not in routes:
            routes[name] = route
        elif name and routes.get(name) != route:
            # Ambiguous across MCP servers; keep only fully-qualified names.
            routes.pop(name, None)
        value = dict(tool)
        value["name"] = flat_name
        value["type"] = "function"
        flattened.append(value)
    return flattened, routes


def function_tool(tool: dict[str, Any]) -> dict[str, Any]:
    if not tool.get("name"):
        raise ValueError(f"Cannot map Responses tool type to Chat: {tool.get('type')!r}")
    value = dict(tool)
    value["type"] = "function"
    if "parameters" not in value:
        value["parameters"] = {"type": "object", "properties": {}}
    return value


def _resolve_tool_route(
    flat_name: str,
    routes: dict[str, dict[str, Any]] | None,
) -> dict[str, Any] | None:
    if not flat_name or not routes:
        return None
    candidates = [flat_name]
    if flat_name.startswith("mcp__"):
        candidates.append(flat_name[len("mcp__") :])
    for candidate in candidates:
        if candidate in routes:
            return routes[candidate]
    # Model returned bare tool name or a suffix of the flattened name.
    hits: list[dict[str, Any]] = []
    for candidate in candidates:
        hits.extend(
            route
            for key, route in routes.items()
            if route.get("name") == candidate or key.endswith(f"__{candidate}")
        )
    # Deduplicate by (namespace, name)
    uniq: dict[tuple[Any, Any], dict[str, Any]] = {}
    for route in hits:
        uniq[(route.get("namespace"), route.get("name"))] = route
    if len(uniq) == 1:
        return next(iter(uniq.values()))
    return None


def parse_qwen_xml_tool_calls(content: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse Hermes / Qwen XML ``<tool_call>`` blocks from assistant text.

    Supports:
    - ``<function=name><parameter=k>v</parameter></function>``
    - ``{"name": "...", "arguments": {...}}`` inside ``<tool_call>``
    """
    if not content or "<tool_call>" not in content.lower():
        return content, []

    calls: list[dict[str, Any]] = []

    def _replace(match: re.Match[str]) -> str:
        body = (match.group(1) or "").strip()
        parsed = _parse_one_tool_call_body(body)
        if parsed is None:
            return match.group(0)
        call_id = f"call_text_{len(calls)}_{parsed['name']}"
        calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": parsed["name"],
                    "arguments": parsed["arguments"],
                },
            }
        )
        return ""

    remainder = _TOOL_CALL_BLOCK_RE.sub(_replace, content)
    remainder = _THINK_TAG_RE.sub("", remainder)
    remainder = re.sub(r"\n{3,}", "\n\n", remainder).strip()
    return remainder, calls


def _parse_one_tool_call_body(body: str) -> dict[str, str] | None:
    fn_match = _FUNCTION_TAG_RE.search(body)
    if fn_match:
        name = fn_match.group(1).strip()
        inner = fn_match.group(2) or ""
        params: dict[str, Any] = {}
        for param in _PARAMETER_TAG_RE.finditer(inner):
            key = param.group(1).strip()
            raw = param.group(2).strip()
            params[key] = _coerce_param_value(raw)
        return {"name": name, "arguments": json.dumps(params, ensure_ascii=False)}

    text = body.strip()
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        name = str(payload.get("name") or payload.get("function") or "").strip()
        if not name:
            return None
        arguments = payload.get("arguments", payload.get("parameters", {}))
        if isinstance(arguments, str):
            args_text = arguments
        else:
            args_text = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
        return {"name": name, "arguments": args_text}
    return None


def _coerce_param_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _function_call_item(
    *,
    call: dict[str, Any],
    routes: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    function = call.get("function") or {}
    flat_name = function.get("name")
    item: dict[str, Any] = {
        "id": f"fc_{call.get('id') or flat_name or 'tool'}",
        "type": "function_call",
        "status": "completed",
        "call_id": call.get("id"),
        "name": flat_name,
        "arguments": function.get("arguments", "{}"),
    }
    route = _resolve_tool_route(str(flat_name or ""), routes)
    if route:
        item["name"] = route["name"]
        if route.get("namespace"):
            item["namespace"] = route["namespace"]
    return item


def decode_response(
    chat_body: dict[str, Any],
    *,
    routes: dict[str, dict[str, Any]] | None = None,
    tool_call_format: str = "auto",
) -> dict[str, Any]:
    """Chat Completions response -> Responses API response.

    ``tool_call_format``:
    - ``openai``: only structured ``message.tool_calls``
    - ``qwen_xml``: also parse Hermes/Qwen ``<tool_call>`` text
    - ``auto``: structured first; if empty, fall back to text parsers
    """
    fmt = (tool_call_format or "auto").strip().lower()
    if fmt not in TOOL_CALL_FORMATS:
        raise ValueError(
            f"unsupported tool_call_format={tool_call_format!r}; "
            f"expected one of {TOOL_CALL_FORMATS}"
        )

    response_id = chat_body.get("id") or "resp_chat"
    choice = (chat_body.get("choices") or [{}])[0]
    reason = choice.get("finish_reason")
    if reason not in {"stop", "tool_calls", "length", None}:
        raise ValueError(f"Chat response has unsupported finish_reason: {reason!r}")
    message = choice.get("message") or {}
    content = message.get("content")
    content_text = content if isinstance(content, str) else (_text(content) if content else "")
    structured_calls = list(message.get("tool_calls") or [])
    text_calls: list[dict[str, Any]] = []

    if fmt == "qwen_xml" or (fmt == "auto" and not structured_calls):
        content_text, text_calls = parse_qwen_xml_tool_calls(content_text)
    elif content_text:
        content_text = _THINK_TAG_RE.sub("", content_text).strip()

    output: list[dict[str, Any]] = []
    if reasoning := str(message.get("reasoning_content") or "").strip():
        output.append(
            {
                "id": f"rs_{response_id}",
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": reasoning}],
            }
        )
    if content_text:
        output.append(
            {
                "id": f"msg_{response_id}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": content_text,
                        "annotations": [],
                    }
                ],
            }
        )

    for call in structured_calls + text_calls:
        output.append(_function_call_item(call=call, routes=routes))

    result: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "status": "incomplete" if reason == "length" else "completed",
        "output": output,
    }
    if "created" in chat_body:
        result["created_at"] = chat_body["created"]
    if "model" in chat_body:
        result["model"] = chat_body["model"]
    if usage := chat_body.get("usage"):
        result["usage"] = {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        }
    return result


def encode_sse_response(response: dict[str, Any]) -> bytes:
    """Synthesize Responses SSE events Codex expects (ending with response.completed)."""
    events: list[dict[str, Any]] = [
        {
            "type": "response.created",
            "response": {**response, "status": "in_progress", "output": []},
        }
    ]
    for index, item in enumerate(response.get("output") or []):
        kind = item.get("type")
        if kind == "message":
            events.append(
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {**item, "status": "in_progress", "content": []},
                }
            )
            for content_index, part in enumerate(item.get("content") or []):
                location = {
                    "output_index": index,
                    "item_id": item.get("id"),
                    "content_index": content_index,
                }
                text = part.get("text", "") if isinstance(part, dict) else ""
                events.extend(
                    [
                        {
                            "type": "response.content_part.added",
                            **location,
                            "part": {**(part if isinstance(part, dict) else {}), "text": ""},
                        },
                        {"type": "response.output_text.delta", **location, "delta": text},
                        {"type": "response.output_text.done", **location, "text": text},
                        {"type": "response.content_part.done", **location, "part": part},
                    ]
                )
        elif kind == "function_call":
            events.append(
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {**item, "status": "in_progress", "arguments": ""},
                }
            )
            arguments = item.get("arguments") or ""
            if arguments:
                events.extend(
                    [
                        {
                            "type": "response.function_call_arguments.delta",
                            "output_index": index,
                            "item_id": item.get("id"),
                            "delta": arguments,
                        },
                        {
                            "type": "response.function_call_arguments.done",
                            "output_index": index,
                            "item_id": item.get("id"),
                            "arguments": arguments,
                        },
                    ]
                )
        else:
            events.append(
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": item,
                }
            )
        events.append(
            {
                "type": "response.output_item.done",
                "output_index": index,
                "item": item,
            }
        )
    status = response.get("status") or "completed"
    events.append({"type": f"response.{status}", "response": response})
    for sequence, event in enumerate(events):
        event["sequence_number"] = sequence
    body = b"".join(
        f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode() for event in events
    )
    return body + b"data: [DONE]\n\n"


def coalesce_system_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strict Chat backends (e.g. some SGLang builds) allow only one leading system.

    Codex emits ``instructions`` plus ``developer`` items; both become ``system``
    and trigger ``System message must be at the beginning.`` if left separate.
    Merge every system message into a single leading system turn.
    """
    systems: list[str] = []
    rest: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "system":
            content = message.get("content")
            text = content if isinstance(content, str) else _text(content)
            if text.strip():
                systems.append(text)
            continue
        rest.append(message)
    if not systems:
        return rest
    return [{"role": "system", "content": "\n\n".join(systems)}] + rest


def responses_messages(
    instructions: Any,
    items: Any,
    *,
    hoist_tool_images: bool = True,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    pending_reasoning: list[str] = []
    assistant: dict[str, Any] | None = None
    call_names: dict[str, str] = {}

    def flush_assistant() -> None:
        nonlocal assistant
        if assistant is None:
            if pending_reasoning:
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": _take_reasoning(pending_reasoning),
                    }
                )
            return
        if pending_reasoning:
            assistant["reasoning_content"] = _take_reasoning(pending_reasoning)
        messages.append(assistant)
        assistant = None

    def ensure_assistant() -> dict[str, Any]:
        nonlocal assistant
        if assistant is None:
            assistant = {"role": "assistant", "content": ""}
        return assistant

    if instructions:
        messages.append({"role": "system", "content": str(instructions)})
    if isinstance(items, str):
        return messages + [{"role": "user", "content": items}]

    index = 0
    items = items or []
    while index < len(items):
        item = items[index]
        if not isinstance(item, dict):
            index += 1
            continue
        kind = item.get("type") or ("message" if "role" in item else None)
        if kind == "reasoning":
            reasoning = _text(item.get("summary") or item.get("content")).strip()
            if reasoning:
                pending_reasoning.append(reasoning)
        elif kind == "message":
            role = item.get("role")
            if role in {"system", "developer"}:
                flush_assistant()
                messages.append({"role": "system", "content": _text(item.get("content"))})
            elif role == "user":
                flush_assistant()
                messages.append({"role": "user", "content": _content_parts(item.get("content"))})
            elif role == "assistant":
                message = ensure_assistant()
                text = _text(item.get("content"))
                previous = message.get("content") or ""
                message["content"] = f"{previous}\n{text}" if previous and text else (previous or text)
        elif kind in {"function_call", "custom_tool_call"}:
            message = ensure_assistant()
            tool_calls = message.setdefault("tool_calls", [])
            while index < len(items):
                call = items[index]
                if not isinstance(call, dict) or call.get("type") not in {
                    "function_call",
                    "custom_tool_call",
                }:
                    break
                call_id = call.get("call_id")
                name = call.get("name")
                arguments = call.get("arguments")
                if arguments is None:
                    arguments = json.dumps({"input": call.get("input", "")}, ensure_ascii=False)
                tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                )
                if isinstance(call_id, str) and isinstance(name, str) and name:
                    call_names[call_id] = name
                index += 1
            continue
        elif kind in {"function_call_output", "custom_tool_call_output"}:
            flush_assistant()
            if not hoist_tool_images:
                call_id = item.get("call_id")
                content = _content_parts(item.get("output"))
                tool_message: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content,
                }
                if isinstance(call_id, str) and call_names.get(call_id):
                    tool_message["name"] = call_names[call_id]
                messages.append(tool_message)
                index += 1
                continue
            hoisted_images: list[dict[str, Any]] = []
            while index < len(items):
                out_item = items[index]
                if not isinstance(out_item, dict) or out_item.get("type") not in {
                    "function_call_output",
                    "custom_tool_call_output",
                }:
                    break
                call_id = out_item.get("call_id")
                output = out_item.get("output")
                content = _tool_text(output)
                if _has_image(output):
                    for block in output:
                        if (
                            isinstance(block, dict)
                            and block.get("type") in _IMAGE_TYPES
                            and (part := _image_part(block))
                        ):
                            hoisted_images.append(part)
                    if not content:
                        content = "[image attached in following user message]"
                tool_message = {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content,
                }
                if isinstance(call_id, str) and call_names.get(call_id):
                    tool_message["name"] = call_names[call_id]
                messages.append(tool_message)
                index += 1
            if hoisted_images:
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Tool observation image(s):"},
                            *hoisted_images,
                        ],
                    }
                )
            continue
        else:
            logger.debug("Ignored unsupported Responses input item: %r", kind)
        index += 1
    flush_assistant()
    return messages


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(
            str(block.get("text", "")) for block in value if isinstance(block, dict)
        )
    return json.dumps(value, ensure_ascii=False) if value is not None else ""


def _has_image(value: Any) -> bool:
    return isinstance(value, list) and any(
        isinstance(block, dict) and block.get("type") in _IMAGE_TYPES for block in value
    )


def _tool_text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(
            str(block.get("text") or "")
            for block in value
            if isinstance(block, dict)
            and block.get("type") not in _IMAGE_TYPES
            and str(block.get("text") or "")
        )
    return _text(value)


def _image_part(block: dict[str, Any]) -> dict[str, Any] | None:
    nested = block.get("image_url")
    url = nested or block.get("url")
    detail = block.get("detail")
    if isinstance(nested, dict):
        detail = detail or nested.get("detail")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url:
        data = block.get("data")
        mime = block.get("mime_type") or block.get("mimeType") or "image/png"
        if not isinstance(data, str) or not data:
            return None
        url = f"data:{mime};base64,{data}"
    image_url: dict[str, Any] = {"url": url}
    if isinstance(detail, str) and detail:
        image_url["detail"] = detail
    return {"type": "image_url", "image_url": image_url}


def _content_parts(value: Any) -> Any:
    if not _has_image(value):
        return _text(value)
    parts: list[dict[str, Any]] = []
    for block in value:
        if not isinstance(block, dict):
            continue
        if block.get("type") in _IMAGE_TYPES:
            if part := _image_part(block):
                parts.append(part)
            continue
        if text := str(block.get("text") or ""):
            parts.append({"type": "text", "text": text})
    return parts or ""


def _take_reasoning(parts: list[str]) -> str:
    text = "\n\n".join(parts)
    parts.clear()
    return text
