"""Thin HTTP client for the py36 VLNCE server."""

from __future__ import annotations

import base64
import os
from typing import Any

import httpx
import numpy as np

DEFAULT_SERVER_URL = os.environ.get("VLNCE_SERVER_URL", "http://127.0.0.1:18765")


class VlnceClient:
    def __init__(self, base_url: str | None = None, timeout_s: float = 120.0) -> None:
        self.base_url = (base_url or DEFAULT_SERVER_URL).rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_s)

    def close(self) -> None:
        self._client.close()

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def reset(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post("/reset", payload)

    def instruction(self) -> dict[str, Any]:
        return self._get("/instruction")

    def episode_info(self) -> dict[str, Any]:
        return self._get("/episode_info")

    def observation(self) -> dict[str, Any]:
        return self._get("/observation")

    def full_observation(self) -> dict[str, Any]:
        return self._get("/full_observation")

    def depth(self) -> dict[str, Any]:
        return self._get("/depth")

    def status(self) -> dict[str, Any]:
        return self._get("/status")

    def step(self, *, actions: list[str] | None = None, action: str | None = None, repeat: int = 1) -> dict[str, Any]:
        if actions is not None:
            body: dict[str, Any] = {"actions": actions}
        elif action is not None:
            body = {"action": action, "repeat": repeat}
        else:
            raise ValueError("actions or action is required")
        return self._post("/step", body)

    def _get(self, path: str) -> dict[str, Any]:
        response = self._client.get(path)
        return self._parse(response)

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._client.post(path, json=payload)
        return self._parse(response)

    @staticmethod
    def _parse(response: httpx.Response) -> dict[str, Any]:
        try:
            data = response.json()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"VLNCE server returned non-JSON ({response.status_code}): {response.text[:200]}"
            ) from exc
        if response.status_code >= 400 or not data.get("ok", True):
            raise RuntimeError(data.get("error") or f"HTTP {response.status_code}")
        return data


def decode_rgb_jpeg(payload: dict[str, Any]) -> bytes:
    raw = payload.get("rgb_base64")
    if not raw:
        raise RuntimeError("observation missing rgb_base64")
    return base64.b64decode(raw)


def decode_depth_float32(payload: dict[str, Any]) -> np.ndarray:
    """Decode metric depth as little-endian float32 HxW."""
    raw = payload.get("depth_base64")
    if not raw:
        raise RuntimeError("observation missing depth_base64")
    width = int(payload["width"])
    height = int(payload["height"])
    buf = base64.b64decode(raw)
    expected = width * height * 4
    if len(buf) != expected:
        raise RuntimeError(
            f"depth bytes length {len(buf)} != expected {expected} for {height}x{width}"
        )
    return np.frombuffer(buf, dtype="<f4").reshape((height, width)).astype(np.float32)
