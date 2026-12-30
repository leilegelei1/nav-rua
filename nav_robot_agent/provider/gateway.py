"""Local Responses gateway that proxies to OpenAI-compatible Chat Completions."""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response

from nav_robot_agent.provider.chat_bridge import (
    decode_response,
    encode_request,
    encode_sse_response,
    target_url,
)

logger = logging.getLogger(__name__)

_TRUE_ENV_VALUES = {"1", "true", "yes", "on"}

_TOOL_CALL_INTENT_MARKERS = (
    "i'll",
    "i’ll",
    "i am going to",
    "i'm going to",
    "i’m going to",
    "let me",
    "i will",
    "retrieve",
    "fetch",
    "gathering",
    "initialize",
    "inspect",
)


def _should_retry_missing_tool_call(
    chat_body: dict[str, Any],
    chat_json: dict[str, Any],
    responses_json: dict[str, Any],
) -> bool:
    if not (isinstance(chat_body.get("tools"), list) and chat_body["tools"]):
        return False
    if chat_body.get("tool_choice") == "required":
        return False
    ch0 = (chat_json.get("choices") or [{}])[0]
    m0 = ch0.get("message") or {}
    if ch0.get("finish_reason") != "stop":
        return False
    if m0.get("tool_calls"):
        return False
    out_items = responses_json.get("output") or []
    if any(item.get("type") == "function_call" for item in out_items):
        return False
    if not any(item.get("type") == "message" for item in out_items):
        return True
    messages = chat_body.get("messages") or []
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            norm = content.replace('\\"', '"')
            if '"done":true' in norm or '"done": true' in norm:
                return False
    if len(messages) <= 10:
        return True
    text = m0.get("content")
    if isinstance(text, list):
        text = " ".join(
            str(part.get("text") or "")
            for part in text
            if isinstance(part, dict)
        )
    if not isinstance(text, str):
        text = ""
    lowered = text.lower()
    return any(marker in lowered for marker in _TOOL_CALL_INTENT_MARKERS)


class ProviderGateway:
    """Expose /v1/responses locally and forward as /chat/completions upstream."""

    def __init__(
        self,
        upstream_base_url: str,
        *,
        api_key: str = "nav-robot",
        host: str = "127.0.0.1",
        port: int = 0,
        timeout_s: float = 600.0,
        tool_call_format: str = "auto",
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        hoist_tool_images: bool = True,
        max_history_images: int | None = None,
        metrics_path: Path | None = None,
        request_guard: Callable[[], bool] | None = None,
    ) -> None:
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.api_key = api_key
        self.host = host
        self.timeout_s = timeout_s
        self.tool_call_format = tool_call_format
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self.hoist_tool_images = hoist_tool_images
        self.max_history_images = max_history_images
        self._metrics_path = metrics_path
        self.request_guard = request_guard
        self._metrics_lock = threading.Lock()
        self._app = FastAPI()
        self._app.add_api_route("/v1/responses", self._handle_responses, methods=["POST"])
        self._app.add_api_route("/health", self._health, methods=["GET"])

        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((host, port))
        self._bound_port = self._socket.getsockname()[1]
        self._endpoint = f"http://{host}:{self._bound_port}/v1"

        config = uvicorn.Config(
            self._app,
            host=host,
            port=self._bound_port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._thread: threading.Thread | None = None
        self._failure: BaseException | None = None

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def start(self) -> str:
        if self._thread is not None:
            return self.endpoint

        def _run() -> None:
            try:
                self._server.run(sockets=[self._socket])
            except BaseException as exc:  # noqa: BLE001
                self._failure = exc
            finally:
                try:
                    self._socket.close()
                except OSError:
                    pass

        thread = threading.Thread(target=_run, name="provider-gateway", daemon=True)
        self._thread = thread
        thread.start()
        deadline = time.monotonic() + 15
        while not self._server.started:
            if not thread.is_alive():
                raise RuntimeError("ProviderGateway failed to start") from self._failure
            if time.monotonic() >= deadline:
                self._server.should_exit = True
                raise TimeoutError("ProviderGateway startup timed out")
            time.sleep(0.01)
        logger.info(
            "ProviderGateway listening at %s -> %s (tool_call_format=%s)",
            self._endpoint,
            self.upstream_base_url,
            self.tool_call_format,
        )
        return self.endpoint

    def stop(self) -> None:
        self._server.should_exit = True
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        try:
            self._socket.close()
        except OSError:
            pass


    def _record_metrics(
        self,
        payload: dict[str, Any],
        chat_body: dict[str, Any],
        chat_json: dict[str, Any] | None,
        *,
        started_at: float,
        elapsed_s: float,
        status: int,
        error: str | None = None,
    ) -> None:
        if self._metrics_path is None:
            return
        chat_json = chat_json or {}
        messages = chat_body.get("messages") or []
        image_count = 0
        image_base64_chars = 0
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "image_url":
                    continue
                image_count += 1
                image_url = part.get("image_url") or {}
                image_base64_chars += len(str(image_url.get("url") or ""))
        record = {
            "timestamp": started_at,
            "elapsed_s": elapsed_s,
            "status": status,
            "error": error,
            "requested_model": payload.get("model"),
            "served_model": chat_json.get("model"),
            "request_messages": len(messages),
            "request_images": image_count,
            "request_image_base64_chars": image_base64_chars,
            "request_parameters": {
                key: value
                for key, value in chat_body.items()
                if key not in {"messages", "tools"}
            },
            "response_parameters": {
                key: value
                for key, value in payload.items()
                if key not in {"input", "tools", "instructions"}
            },
            "usage": chat_json.get("usage") or {},
        }
        try:
            self._metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with self._metrics_lock, self._metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.exception("Failed to record provider call metrics")

    async def _health(self) -> dict[str, str]:
        return {"status": "ok"}

    async def _handle_responses(self, request: Request) -> Response:
        payload = await request.json()
        want_stream = bool(payload.get("stream"))
        # Upstream Chat Completions is fetched non-streaming, then optionally
        # synthesized into Responses SSE (Codex requires response.completed).
        chat_body, routes = encode_request(
            payload,
            enable_thinking=self.enable_thinking,
            reasoning_effort=self.reasoning_effort,
            hoist_tool_images=self.hoist_tool_images,
            max_history_images=self.max_history_images,
        )
        filter_codex_builtins = (
            os.environ.get("NAV_ROBOT_FILTER_CODEX_BUILTINS", "0").strip().lower()
            in _TRUE_ENV_VALUES
        )
        retry_empty_tc = (
            os.environ.get("NAV_ROBOT_RETRY_EMPTY_TC", "1").strip().lower()
            in _TRUE_ENV_VALUES
        )
        env_temp = os.environ.get("NAV_ROBOT_TEMPERATURE", "").strip()
        if env_temp:
            chat_body["temperature"] = float(env_temp)
        if filter_codex_builtins and isinstance(chat_body.get("tools"), list):
            kept_tools = [
                t
                for t in chat_body["tools"]
                if str((t.get("function") or {}).get("name") or "").startswith("mcp__")
            ]
            if kept_tools:
                chat_body["tools"] = kept_tools
        if self.request_guard is not None and not self.request_guard():
            return Response(
                content=json.dumps({"error": {"message": "model call limit reached", "type": "model_call_limit"}}).encode(),
                status_code=409,
                media_type="application/json",
            )
        started = time.monotonic()
        timestamp = time.time()
        url = target_url(self.upstream_base_url, "/v1/responses")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                upstream = await client.post(url, json=chat_body, headers=headers)
        except httpx.HTTPError as exc:
            self._record_metrics(
                payload,
                chat_body,
                None,
                started_at=timestamp,
                elapsed_s=time.monotonic() - started,
                status=502,
                error=type(exc).__name__,
            )
            error_payload = {
                "error": {
                    "message": f"upstream request failed: {exc}",
                    "type": type(exc).__name__,
                }
            }
            return Response(
                content=json.dumps(error_payload).encode(),
                status_code=502,
                media_type="application/json",
            )
        if upstream.status_code >= 400:
            self._record_metrics(
                payload,
                chat_body,
                None,
                started_at=timestamp,
                elapsed_s=time.monotonic() - started,
                status=upstream.status_code,
                error=f"upstream_http_{upstream.status_code}",
            )
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
            )
        try:
            chat_json: dict[str, Any] = upstream.json()
            responses_json = decode_response(
                chat_json,
                routes=routes,
                tool_call_format=self.tool_call_format,
            )
            dump_path = os.environ.get("NAV_ROBOT_DUMP_BODY")
            if dump_path and len(chat_body.get("messages", [])) == 5:
                Path(dump_path).write_text(
                    json.dumps(
                        {"chat_body": chat_body, "choice": (chat_json.get("choices") or [{}])[0], "usage": chat_json.get("usage")},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
        except Exception as exc:  # noqa: BLE001
            self._record_metrics(
                payload,
                chat_body,
                locals().get("chat_json"),
                started_at=timestamp,
                elapsed_s=time.monotonic() - started,
                status=502,
                error="response_conversion_failed",
            )
            error_payload = {
                "error": {
                    "message": f"response conversion failed: {exc}",
                    "type": type(exc).__name__,
                }
            }
            return Response(
                content=json.dumps(error_payload).encode(),
                status_code=502,
                media_type="application/json",
            )
        if (
            filter_codex_builtins
            and retry_empty_tc
            and _should_retry_missing_tool_call(chat_body, chat_json, responses_json)
        ):
            logger.warning(
                "retrying missing tool_calls with tool_choice=required (n_msgs=%d)",
                len(chat_body.get("messages", [])),
            )
            retry_body = {**chat_body, "tool_choice": "required"}
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as retry_client:
                    retry_upstream = await retry_client.post(url, json=retry_body, headers=headers)
                if retry_upstream.status_code == 200:
                    retry_chat_json = retry_upstream.json()
                    retry_responses_json = decode_response(
                        retry_chat_json,
                        routes=routes,
                        tool_call_format=self.tool_call_format,
                    )
                    if any(
                        item.get("type") == "function_call"
                        for item in (retry_responses_json.get("output") or [])
                    ):
                        chat_json = retry_chat_json
                        responses_json = retry_responses_json
                        chat_body = retry_body
                    else:
                        logger.warning(
                            "retry with tool_choice=required returned no function_call; "
                            "keeping original response"
                        )
                else:
                    logger.warning(
                        "retry with tool_choice=required failed with HTTP %s; "
                        "keeping original response",
                        retry_upstream.status_code,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "retry with tool_choice=required failed: %s; keeping original response",
                    exc,
                )
        self._record_metrics(
            payload,
            chat_body,
            chat_json,
            started_at=timestamp,
            elapsed_s=time.monotonic() - started,
            status=upstream.status_code,
        )
        if want_stream:
            return Response(
                content=encode_sse_response(responses_json),
                status_code=200,
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        return Response(
            content=json.dumps(responses_json, ensure_ascii=False).encode(),
            status_code=200,
            media_type="application/json",
        )
