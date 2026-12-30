from nav_robot_agent.provider.chat_bridge import (
    _image_part,
    encode_request,
    responses_messages,
)
from nav_robot_agent.provider.gateway import ProviderGateway


def _image_block(url: str, **extra):
    return {"type": "input_image", "image_url": url, **extra}


def test_image_part_preserves_top_level_detail():
    part = _image_part(_image_block("https://example.com/a.png", detail="high"))
    assert part == {
        "type": "image_url",
        "image_url": {"url": "https://example.com/a.png", "detail": "high"},
    }


def test_image_part_preserves_nested_detail():
    block = {
        "type": "input_image",
        "image_url": {"url": "https://example.com/b.png", "detail": "low"},
    }
    part = _image_part(block)
    assert part == {
        "type": "image_url",
        "image_url": {"url": "https://example.com/b.png", "detail": "low"},
    }


def test_image_part_omits_empty_or_non_string_detail():
    for detail in ("", None, 123):
        part = _image_part(_image_block("https://example.com/c.png", detail=detail))
        assert part == {
            "type": "image_url",
            "image_url": {"url": "https://example.com/c.png"},
        }


def _tool_call_batch(call_ids):
    return [
        {
            "type": "function_call",
            "call_id": call_id,
            "name": "observe",
            "arguments": "{}",
        }
        for call_id in call_ids
    ]


def test_hoist_single_tool_output_with_image():
    items = [
        *_tool_call_batch(["call_1"]),
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [
                {"type": "input_text", "text": "saw a room"},
                _image_block("https://example.com/1.png"),
            ],
        },
    ]
    messages = responses_messages(None, items)
    tool_messages = [m for m in messages if m["role"] == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_1"
    assert tool_messages[0]["content"] == "saw a room"

    user_index = next(i for i, m in enumerate(messages) if m["role"] == "user")
    assert user_index == messages.index(tool_messages[0]) + 1
    assert messages[user_index]["content"] == [
        {"type": "text", "text": "Tool observation image(s):"},
        {"type": "image_url", "image_url": {"url": "https://example.com/1.png"}},
    ]


def test_hoist_image_only_tool_output_uses_placeholder():
    items = [
        *_tool_call_batch(["call_1"]),
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [_image_block("https://example.com/only.png", detail="high")],
        },
    ]
    messages = responses_messages(None, items)
    tool_message = next(m for m in messages if m["role"] == "tool")
    assert tool_message["content"] == "[image attached in following user message]"
    user_message = next(m for m in messages if m["role"] == "user")
    assert user_message["content"] == [
        {"type": "text", "text": "Tool observation image(s):"},
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/only.png", "detail": "high"},
        },
    ]


def test_hoist_consecutive_tool_outputs_emits_single_user_message():
    items = [
        *_tool_call_batch(["call_1", "call_2", "call_3"]),
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [
                {"type": "input_text", "text": "first"},
                _image_block("https://example.com/1.png"),
            ],
        },
        {
            "type": "custom_tool_call_output",
            "call_id": "call_2",
            "output": [_image_block("https://example.com/2.png")],
        },
        {
            "type": "function_call_output",
            "call_id": "call_3",
            "output": "plain text only",
        },
        {
            "type": "function_call_output",
            "call_id": "call_4",
            "output": [_image_block("https://example.com/3.png")],
        },
    ]
    messages = responses_messages(None, items)
    tool_messages = [m for m in messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == [
        "call_1",
        "call_2",
        "call_3",
        "call_4",
    ]
    assert [m["content"] for m in tool_messages] == [
        "first",
        "[image attached in following user message]",
        "plain text only",
        "[image attached in following user message]",
    ]
    last_tool_index = max(i for i, m in enumerate(messages) if m["role"] == "tool")
    assert messages[last_tool_index + 1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "Tool observation image(s):"},
            {"type": "image_url", "image_url": {"url": "https://example.com/1.png"}},
            {"type": "image_url", "image_url": {"url": "https://example.com/2.png"}},
            {"type": "image_url", "image_url": {"url": "https://example.com/3.png"}},
        ],
    }
    assert sum(1 for m in messages if m["role"] == "user") == 1


def test_hoist_disabled_keeps_images_inline_in_tool_message():
    items = [
        *_tool_call_batch(["call_1"]),
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [
                {"type": "input_text", "text": "saw a room"},
                _image_block("https://example.com/1.png", detail="low"),
            ],
        },
    ]
    messages = responses_messages(None, items, hoist_tool_images=False)
    assert [m["role"] for m in messages] == ["assistant", "tool"]
    assert messages[1]["content"] == [
        {"type": "text", "text": "saw a room"},
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/1.png", "detail": "low"},
        },
    ]


def _request_with_tool_image():
    return {
        "model": "test-model",
        "input": [
            *_tool_call_batch(["call_1"]),
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [_image_block("https://example.com/1.png")],
            },
        ],
    }


def test_encode_request_forwards_hoist_tool_images():
    body, _ = encode_request(_request_with_tool_image())
    assert any(
        m["role"] == "user" and isinstance(m["content"], list) for m in body["messages"]
    )
    body, _ = encode_request(_request_with_tool_image(), hoist_tool_images=False)
    assert not any(m["role"] == "user" for m in body["messages"])
    tool_message = next(m for m in body["messages"] if m["role"] == "tool")
    assert isinstance(tool_message["content"], list)


def test_encode_request_enable_thinking_merges_existing_kwargs():
    request = {
        "model": "m",
        "input": "hi",
        "chat_template_kwargs": {"foo": "bar", "enable_thinking": False},
    }
    body, _ = encode_request(request, enable_thinking=True)
    assert body["chat_template_kwargs"] == {"foo": "bar", "enable_thinking": True}
    body, _ = encode_request(request, enable_thinking=False)
    assert body["chat_template_kwargs"] == {"foo": "bar", "enable_thinking": False}
    body, _ = encode_request({"model": "m", "input": "hi"})
    assert "chat_template_kwargs" not in body


def test_encode_request_reasoning_effort_forwarding():
    body, _ = encode_request(
        {"model": "m", "input": "hi"},
        reasoning_effort="high",
    )
    assert body["reasoning_effort"] == "high"

    body, _ = encode_request(
        {"model": "m", "input": "hi", "reasoning_effort": "low"},
    )
    assert body["reasoning_effort"] == "low"

    body, _ = encode_request(
        {"model": "m", "input": "hi", "reasoning_effort": "low"},
        reasoning_effort="medium",
    )
    assert body["reasoning_effort"] == "medium"

    body, _ = encode_request({"model": "m", "input": "hi"})
    assert "reasoning_effort" not in body


def test_gateway_stores_request_options():
    gateway = ProviderGateway(
        "http://127.0.0.1:9",
        enable_thinking=True,
        reasoning_effort="high",
        hoist_tool_images=False,
    )
    try:
        assert gateway.enable_thinking is True
        assert gateway.reasoning_effort == "high"
        assert gateway.hoist_tool_images is False
    finally:
        gateway.stop()
