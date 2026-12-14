"""OpenAI-compatible vision client for keyframe room / POI / description."""

from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
from PIL import Image

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

ANALYZE_PROMPT = """You are writing a visual memory of one indoor robot keyframe. Use only what is visible. Do not invent objects.

Return one JSON object and nothing else. No markdown.
{
  "room": "living room",
  "key_pois": ["tv", "cabinet", "sofa", "side table", "chair", "keys"],
  "content": "This is a living room and the camera faces the left wall. A black flat-screen tv hangs on the left wall, with a low wooden cabinet directly under it. A gray three-seat sofa is to the right of the tv, separated from the cabinet by a walkway. A small side table touches the sofa's right arm, and a wooden dining chair is to the right of that table. The chair is not a sofa. A set of metal keys lies on the side table. The floor is wood, and a closed door is on the far right."
}

room: one of living room, bedroom, kitchen, bathroom, hallway, dining room, balcony, study. Use "unknown" if you cannot tell.

key_pois: a list of short object names for lookup. Names only. No color, count, position, or full sentences. Keep one name per object type. Include common furniture and fixtures when visible, for example tv, chair, sofa, stool, bench, cushion, table, drawer, counter, cabinet, bed, picture, plant, sink, toilet, towel, shower, bathtub, fireplace, gym equipment, clothes. Also look for small objects, for example keys, remote, phone, glasses, cup, bottle, book, wallet, watch, shoes. Skip anything you cannot see. Do not merge categories: a chair is not a sofa, a stool is not a chair, a cushion is not the furniture under it.

content: a detailed description of this view. Name the objects, their color, and their type, then describe where each one is relative to the others: left, right, in front, behind, above, below, beside, across, between, against the wall, or blocking the way. Also describe the floor, doors, windows, and open space. If two instances of the same type are visible, describe them separately here.
"""


@dataclass
class VlmConfig:
    host: str
    model: str
    api_key: str
    provider: str = "openai"
    temperature: float = 0.2
    timeout_sec: float = 120.0
    think: bool = False


@dataclass
class VlmAnalysis:
    room: str = "未知"
    key_pois: tuple[str, ...] = ()
    description: str = ""


def bgr_to_jpeg_bytes(image: np.ndarray, *, quality: int = 85) -> bytes:
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError("empty keyframe image for VLM")
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("keyframe image must be a BGR array")
    rgb = array[:, :, :3][:, :, ::-1]
    pil = Image.fromarray(np.ascontiguousarray(rgb))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def _message_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"VLM response has no choices: {payload!r}"[:500])
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
        text = "".join(parts).strip()
    else:
        text = str(content or "").strip()
    if not text:
        text = str(message.get("reasoning_content") or "").strip()
    if not text:
        raise RuntimeError("VLM response content is empty")
    return text


def parse_analysis(text: str) -> VlmAnalysis:
    raw = (text or "").strip()
    raw = _FENCE_RE.sub("", raw).strip()
    data: Any = None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = _JSON_OBJECT_RE.search(raw)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = None
    if not isinstance(data, dict):
        return VlmAnalysis(room="未知", key_pois=(), description=raw)

    room = str(data.get("room") or "未知").strip() or "未知"
    pois_raw = data.get("key_pois") or data.get("pois") or []
    if isinstance(pois_raw, str):
        pois_iter = [part.strip() for part in re.split(r"[,，、;/|]", pois_raw)]
    elif isinstance(pois_raw, (list, tuple)):
        pois_iter = [str(item).strip() for item in pois_raw]
    else:
        pois_iter = []
    pois = tuple(dict.fromkeys(item for item in pois_iter if item))
    description = str(
        data.get("content")
        or data.get("contents")
        or data.get("description")
        or data.get("summary")
        or ""
    ).strip()
    if not description:
        description = raw
    return VlmAnalysis(room=room, key_pois=pois, description=description)


class KeyframeVLM:
    """Call POST {host}/chat/completions with one keyframe image."""

    def __init__(self, config: VlmConfig) -> None:
        self.config = config
        host = (config.host or "").rstrip("/")
        if not host:
            raise ValueError("vlm host/base_url is empty")
        if not (config.model or "").strip():
            raise ValueError("vlm model is empty")
        self._url = f"{host}/chat/completions"

    def analyze(self, image: np.ndarray, yolo_labels: Any = ()) -> VlmAnalysis:
        del yolo_labels
        jpeg = bgr_to_jpeg_bytes(image)
        b64 = base64.b64encode(jpeg).decode("ascii")
        body: dict[str, Any] = {
            "model": self.config.model,
            "temperature": float(self.config.temperature),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ANALYZE_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
        }
        if self.config.think:
            body["thinking"] = {"type": "enabled"}
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        with httpx.Client(timeout=float(self.config.timeout_sec)) as client:
            response = client.post(self._url, json=body, headers=headers)
        if response.status_code >= 400:
            detail = (response.text or "")[:400]
            raise RuntimeError(f"VLM HTTP {response.status_code}: {detail}")
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("VLM response is not a JSON object")
        return parse_analysis(_message_text(payload))
