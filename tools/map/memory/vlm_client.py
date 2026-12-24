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

ANALYZE_PROMPT = """You are building a searchable spatiotemporal visual memory from one indoor robot camera frame. Record only what is clearly visible—never guess or invent unseen items.

Output a single raw JSON object (no markdown fences, no extra commentary):
{
  "room": "lounge",
  "key_pois": ["remote", "cup", "glasses", "sofa", "coffee table", "armchair", "stool", "tv", "cabinet"],
  "content": "View facing the north side of a lounge. A black TV remote, a white ceramic cup, and metal-framed glasses rest on a low walnut coffee table in the center. Directly behind the table is a beige sofa with two gray cushions; a dark leather armchair sits to its left across a narrow walkway, and a round wooden stool stands to its right. A wall-mounted TV hangs above a closed wood cabinet along the far wall. Distinct signage reads 'BAR' above a recessed counter on the far right, with an open passage leading toward the pool area."
}

Field rules:
- room: choose the best concise indoor label from living room, bedroom, kitchen, bathroom, hallway, dining room, balcony, study, office, entryway, lounge, bar, stairs, gym, storage room. Only use "bathroom" when clear bathroom fixtures (toilet, shower, bathtub, or vanity sink) are visible; do not confuse a bar/wet bar sink with a bathroom. Use "unknown" when uncertain.
- key_pois: short, lookup-friendly noun phrases (names only; no colors, counts, positions, or sentences; deduplicated by type).
  1) Prioritize small, portable, or frequently misplaced objects whenever visible—such as keys, remote, phone, wallet, glasses, earbuds, watch, charger, cup, bottle, umbrella, medicine box, bag, hat, pen, book, shoes, slippers—so large furniture does not crowd them out.
  2) Include visible furniture, fixtures, and landmarks (e.g., tv, monitor, chair, sofa, stool, bench, cushion, table, desk, chest of drawers, counter, cabinet, bed, sink, toilet, towel, shower, bathtub, fireplace, gym equipment, picture, plant, clothes, pool table).
  3) Keep category boundaries strict: chair != sofa, stool != chair, bench != sofa, cushion != the seat beneath it.
  4) Omit generic floor, wall, or ceiling entries and anything not visibly confirmed.
- content: one factual, information-dense paragraph for downstream retrieval and localization. State the room and facing direction, then anchor each notable object with its color/material and spatial relationship (on, beside, left/right of, behind, above, below, between, across the walkway, against the wall). Call out small items and where they sit, distinguish multiple instances of the same type separately, note readable text/signs if present, and mention open passages, doorways, or stairs. Skip bland wall/floor/ceiling descriptions unless distinctive.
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
