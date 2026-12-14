"""Async VLM enrichment FIFO — keyframe insert stays sync; only VLM is off-thread."""

from __future__ import annotations

import io
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Optional

import numpy as np
from PIL import Image

from tools.map.memory.index import SpatialMemoryIndex
from tools.map.memory.store import MemoryStore, build_abstract
from tools.map.memory.vlm_client import KeyframeVLM, VlmConfig


def resolve_vlm_api_key(api_key: str | None = None) -> str:
    key = (api_key or "").strip()
    if key:
        return key
    return (
        os.environ.get("NAV_ROBOT_VLM_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    )


def _ensure_openai_v1_base(host: str) -> str:
    """OpenAI-compatible bases need a trailing /v1 for chat.completions."""
    base = (host or "").rstrip("/")
    if not base:
        raise ValueError("vlm host/base_url is empty")
    if base.endswith("/v1"):
        return base
    return f"{base}/v1"


def make_vlm_client(
    *,
    host: str,
    model: str,
    api_key: str = "",
    provider: str = "openai",
    temperature: float = 0.2,
    timeout_sec: float = 120.0,
    think: bool = False,
):
    """Build the in-repo keyframe VLM client from mapping endpoint settings."""
    resolved = resolve_vlm_api_key(api_key)
    if not resolved:
        raise RuntimeError(
            "VLM api_key missing. Pass MapperConfig.vlm_api_key / --vlm-api-key, "
            "or set NAV_ROBOT_VLM_API_KEY (or DEEPSEEK_API_KEY / OPENAI_API_KEY)."
        )
    cfg = VlmConfig(
        host=_ensure_openai_v1_base(host),
        model=model,
        api_key=resolved,
        provider=provider,
        temperature=float(temperature),
        timeout_sec=float(timeout_sec),
        think=bool(think),
    )
    return KeyframeVLM(cfg)


def jpeg_bytes_to_bgr(image_jpeg: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(image_jpeg)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise ValueError("failed to decode keyframe JPEG for VLM") from exc
    rgb = np.asarray(img)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("failed to decode keyframe JPEG for VLM")
    return rgb[:, :, ::-1].copy()


@dataclass
class VlmFifo:
    """Bounded FIFO with minimum push interval (robot_memory FrameFIFO style)."""

    capacity: int = 64
    ingest_interval_sec: float = 1.0

    def __post_init__(self) -> None:
        self._queue: Deque[int] = deque(maxlen=max(1, int(self.capacity)))
        self._lock = threading.Lock()
        self._last_push_mono: float = 0.0
        self._dropped_interval = 0
        self._dropped_full = 0
        self._pushed = 0

    def try_push(self, record_id: int, *, force: bool = False) -> bool:
        now = time.monotonic()
        with self._lock:
            if (
                not force
                and now - self._last_push_mono < float(self.ingest_interval_sec)
            ):
                self._dropped_interval += 1
                return False
            was_full = len(self._queue) == self._queue.maxlen
            self._queue.append(int(record_id))
            self._last_push_mono = now
            self._pushed += 1
            if was_full:
                self._dropped_full += 1
            return True

    def pop(self) -> Optional[int]:
        with self._lock:
            if not self._queue:
                return None
            return self._queue.popleft()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "queued": len(self._queue),
                "pushed": self._pushed,
                "dropped_interval": self._dropped_interval,
                "dropped_full": self._dropped_full,
            }


class VlmFifoWorker:
    """
    Consumer: pop keyframe id → decode JPEG → VLM → update SQLite.

    Keyframe rows are inserted synchronously by ExploreMapper; this only enriches
    them with room / key_pois / content / abstract.
    """

    def __init__(
        self,
        *,
        store: MemoryStore,
        index: SpatialMemoryIndex,
        capacity: int = 64,
        ingest_interval_sec: float = 1.0,
        vlm_host: str = "",
        vlm_model: str = "",
        vlm_api_key: str = "",
        vlm_provider: str = "openai",
        vlm_temperature: float = 0.2,
        vlm_timeout_sec: float = 120.0,
        vlm_think: bool = False,
        vlm_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.store = store
        self.index = index
        self.fifo = VlmFifo(
            capacity=capacity, ingest_interval_sec=ingest_interval_sec
        )
        self._vlm_kwargs = dict(
            host=vlm_host,
            model=vlm_model,
            api_key=vlm_api_key,
            provider=vlm_provider,
            temperature=vlm_temperature,
            timeout_sec=vlm_timeout_sec,
            think=vlm_think,
        )
        self._vlm_factory = vlm_factory
        self._vlm = None
        self._stop = threading.Event()
        self._processed = 0
        self._failed = 0
        self._inflight = 0
        self._state_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run,
            name="vlm-memory-fifo",
            daemon=True,
        )
        self._thread.start()

    def enqueue(self, record_id: int, *, force: bool = False) -> bool:
        """Non-blocking; drops on interval / full queue unless ``force``."""
        if self._stop.is_set():
            return False
        return self.fifo.try_push(int(record_id), force=bool(force))

    def flush(self, timeout_s: float = 120.0) -> None:
        """Wait until queue is empty and no in-flight VLM job remains."""
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        while time.monotonic() < deadline:
            queued = self.fifo.stats()["queued"]
            with self._state_lock:
                inflight = self._inflight
            if queued == 0 and inflight == 0:
                return
            time.sleep(0.05)

    def idle(self) -> bool:
        queued = self.fifo.stats()["queued"]
        with self._state_lock:
            inflight = self._inflight
        return queued == 0 and inflight == 0

    def close(self, timeout_s: float = 120.0) -> None:
        self.flush(timeout_s=timeout_s)
        self._stop.set()
        self._thread.join(timeout=max(0.1, float(timeout_s)))

    @property
    def stats(self) -> dict[str, int]:
        out = self.fifo.stats()
        with self._state_lock:
            out["processed"] = int(self._processed)
            out["failed"] = int(self._failed)
            out["inflight"] = int(self._inflight)
        return out

    def _ensure_vlm(self):
        if self._vlm is not None:
            return self._vlm
        if self._vlm_factory is not None:
            self._vlm = self._vlm_factory()
            return self._vlm
        self._vlm = make_vlm_client(**self._vlm_kwargs)
        return self._vlm

    def _run(self) -> None:
        while not self._stop.is_set():
            record_id = self.fifo.pop()
            if record_id is None:
                self._stop.wait(0.05)
                continue
            with self._state_lock:
                self._inflight += 1
            try:
                self._process_one(record_id)
                with self._state_lock:
                    self._processed += 1
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    self._failed += 1
                print(f"[vlm-fifo] failed id={record_id}: {exc}", flush=True)
            finally:
                with self._state_lock:
                    self._inflight = max(0, self._inflight - 1)

    def _process_one(self, record_id: int) -> None:
        rec = self.store.get_by_id(record_id)
        if rec is None:
            return
        if rec.vlm_done:
            return
        image = jpeg_bytes_to_bgr(rec.image)
        vlm = self._ensure_vlm()
        result = vlm.analyze(image, ())
        room = getattr(result, "room", "未知") or "未知"
        pois = tuple(getattr(result, "key_pois", ()) or ())
        content = str(getattr(result, "description", "") or "")
        abstract = build_abstract(pois, room=room)
        updated = self.store.update_vlm(
            record_id,
            room=room,
            key_pois=pois,
            content=content,
            abstract=abstract,
        )
        if updated is not None:
            self.index.upsert(updated)
            print(
                f"[vlm-fifo] id={record_id} room={room!r} "
                f"pois={list(pois)[:5]} abstract={abstract[:60]!r}",
                flush=True,
            )
