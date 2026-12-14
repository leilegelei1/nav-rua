"""Keyframe VLM client parsing and request shape."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from tools.map.memory.vlm_client import (
    KeyframeVLM,
    VlmConfig,
    bgr_to_jpeg_bytes,
    parse_analysis,
)
from tools.map.memory.vlm_fifo import jpeg_bytes_to_bgr, make_vlm_client


def test_parse_analysis_reads_json_object() -> None:
    result = parse_analysis(
        '{"room":"客厅","key_pois":["电视","沙发"],"description":"客厅里有电视和沙发"}'
    )
    assert result.room == "客厅"
    assert result.key_pois == ("电视", "沙发")
    assert result.description == "客厅里有电视和沙发"


def test_parse_analysis_reads_fenced_json_and_string_pois() -> None:
    result = parse_analysis(
        '```json\n{"room":"厨房","key_pois":"水槽, 冰箱","description":"厨房台面"}\n```'
    )
    assert result.room == "厨房"
    assert result.key_pois == ("水槽", "冰箱")
    assert result.description == "厨房台面"


def test_parse_analysis_falls_back_to_raw_text() -> None:
    result = parse_analysis("画面里有一张床")
    assert result.room == "未知"
    assert result.key_pois == ()
    assert result.description == "画面里有一张床"


def test_jpeg_roundtrip_preserves_shape() -> None:
    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    bgr = rgb[:, :, ::-1].copy()
    jpeg = bgr_to_jpeg_bytes(bgr)
    decoded = jpeg_bytes_to_bgr(jpeg)
    assert decoded.shape == bgr.shape
    image = Image.open(io.BytesIO(jpeg))
    assert image.size == (8, 6)


def test_make_vlm_client_does_not_need_robot_memory() -> None:
    client = make_vlm_client(
        host="https://api.example.com/v1",
        model="demo-vlm",
        api_key="test-key",
    )
    assert isinstance(client, KeyframeVLM)
    assert client._url == "https://api.example.com/v1/chat/completions"


def test_analyze_posts_image_and_parses_reply(monkeypatch) -> None:
    captured: dict = {}

    class _Response:
        status_code = 200
        text = ""

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"room":"卧室","key_pois":["床"],"description":"卧室里有一张床"}'
                        }
                    }
                ]
            }

    class _Client:
        def __init__(self, timeout: float) -> None:
            captured["timeout"] = timeout

        def __enter__(self) -> "_Client":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def post(self, url: str, json: dict, headers: dict) -> _Response:
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return _Response()

    monkeypatch.setattr("tools.map.memory.vlm_client.httpx.Client", _Client)
    client = KeyframeVLM(
        VlmConfig(
            host="https://api.deepseek.com/v1",
            model="deepseek-flash",
            api_key="secret",
            timeout_sec=9.0,
        )
    )
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    result = client.analyze(image, ())
    assert result.room == "卧室"
    assert result.key_pois == ("床",)
    assert result.description == "卧室里有一张床"
    assert captured["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret"
    content = captured["json"]["messages"][0]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert captured["json"]["model"] == "deepseek-flash"
