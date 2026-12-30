import json

from fastapi.testclient import TestClient

from nav_robot_agent.provider import gateway as gateway_mod
from nav_robot_agent.provider.gateway import (
    ProviderGateway,
    _should_retry_missing_tool_call,
)


def _chat_json(finish_reason="stop", content="", tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"choices": [{"finish_reason": finish_reason, "message": message}]}


def _responses(output):
    return {"output": output}


def _message_item(text="hello"):
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def _tool_call_item():
    return {
        "type": "function_call",
        "call_id": "call_1",
        "name": "mcp__vlnce__observe",
        "arguments": "{}",
    }


def _base_chat_body(n_msgs=3, tool_content=None, assistant_text="hello"):
    messages = [{"role": "system", "content": "sys"}]
    while len(messages) < n_msgs - 1:
        messages.append({"role": "user", "content": "u"})
    messages.append({"role": "assistant", "content": assistant_text})
    if tool_content is not None:
        messages[-1] = {"role": "tool", "content": tool_content}
    return {
        "model": "m",
        "messages": messages,
        "tools": [{"type": "function", "function": {"name": "mcp__vlnce__observe"}}],
    }


def test_retry_true_on_empty_output():
    body = _base_chat_body()
    chat = _chat_json(content="")
    assert _should_retry_missing_tool_call(body, chat, _responses([])) is True
    # reasoning-only output is still "empty" for message purposes
    assert (
        _should_retry_missing_tool_call(
            body, chat, _responses([{"type": "reasoning", "summary": []}])
        )
        is True
    )


def test_retry_true_opening_phase_small_history():
    body = _base_chat_body(n_msgs=6, assistant_text="plain final-ish text")
    chat = _chat_json(content="plain final-ish text")
    assert (
        _should_retry_missing_tool_call(body, chat, _responses([_message_item()]))
        is True
    )


def test_retry_true_mid_episode_intent_text():
    body = _base_chat_body(
        n_msgs=14, assistant_text="I'll fetch the latest observation now."
    )
    chat = _chat_json(content="I'll fetch the latest observation now.")
    assert (
        _should_retry_missing_tool_call(body, chat, _responses([_message_item()]))
        is True
    )


def test_no_retry_when_function_call_present():
    body = _base_chat_body()
    chat = _chat_json(
        finish_reason="tool_calls",
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "mcp__vlnce__observe", "arguments": "{}"},
            }
        ],
    )
    assert (
        _should_retry_missing_tool_call(
            body, chat, _responses([_tool_call_item()])
        )
        is False
    )
    # Even with finish_reason stop, a decoded function_call suppresses retry.
    chat_stop = _chat_json(content="I'll fetch it.")
    assert (
        _should_retry_missing_tool_call(
            body, chat_stop, _responses([_message_item(), _tool_call_item()])
        )
        is False
    )


def test_no_retry_after_stop_done_tool_message():
    body = _base_chat_body(
        n_msgs=6, tool_content='{"done":true,"message":"stopped"}'
    )
    chat = _chat_json(content="I'll retrieve results")
    assert (
        _should_retry_missing_tool_call(body, chat, _responses([_message_item()]))
        is False
    )
    body_spaced = _base_chat_body(
        n_msgs=6, tool_content='{"done": true, "message": "stopped"}'
    )
    assert (
        _should_retry_missing_tool_call(
            body_spaced, chat, _responses([_message_item()])
        )
        is False
    )


def test_no_retry_when_tool_choice_already_required():
    body = _base_chat_body()
    body["tool_choice"] = "required"
    chat = _chat_json(content="")
    assert _should_retry_missing_tool_call(body, chat, _responses([])) is False


def test_no_retry_plain_text_after_opening_phase():
    body = _base_chat_body(n_msgs=12, assistant_text="The kitchen is ahead.")
    chat = _chat_json(content="The kitchen is ahead.")
    assert (
        _should_retry_missing_tool_call(body, chat, _responses([_message_item()]))
        is False
    )


class _FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.content = json.dumps(payload).encode()
        self.headers = {"content-type": "application/json"}

    def json(self):
        return self._payload


def _make_fake_client(responses, calls):
    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            self.timeout = kwargs.get("timeout")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            calls.append({"url": url, "json": json, "headers": headers})
            return responses.pop(0)

    return _FakeAsyncClient


def _responses_request():
    return {
        "model": "test-model",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Explore the house."}],
            }
        ],
        "tools": [
            {
                "type": "function",
                "name": "mcp__vlnce__observe",
                "description": "observe",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
    }


def test_gateway_retries_once_with_required_and_returns_function_call(monkeypatch):
    monkeypatch.setenv("NAV_ROBOT_FILTER_CODEX_BUILTINS", "1")
    monkeypatch.setenv("NAV_ROBOT_RETRY_EMPTY_TC", "1")
    calls = []
    fake_responses = [
        _FakeResponse(
            200,
            _chat_json(
                finish_reason="stop",
                content="I'll fetch the initial observation.",
            ),
        ),
        _FakeResponse(
            200,
            _chat_json(
                finish_reason="tool_calls",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "mcp__vlnce__observe",
                            "arguments": "{}",
                        },
                    }
                ],
            ),
        ),
    ]
    monkeypatch.setattr(
        gateway_mod.httpx,
        "AsyncClient",
        _make_fake_client(fake_responses, calls),
    )
    gateway = ProviderGateway("http://127.0.0.1:9")
    try:
        client = TestClient(gateway._app)
        resp = client.post("/v1/responses", json=_responses_request())
    finally:
        gateway.stop()
    assert resp.status_code == 200
    data = resp.json()
    function_calls = [
        item for item in data.get("output", []) if item.get("type") == "function_call"
    ]
    assert len(function_calls) == 1
    assert function_calls[0]["name"] == "mcp__vlnce__observe"
    assert len(calls) == 2
    assert "tool_choice" not in calls[0]["json"]
    assert calls[1]["json"]["tool_choice"] == "required"
    assert calls[1]["json"]["messages"] == calls[0]["json"]["messages"]
