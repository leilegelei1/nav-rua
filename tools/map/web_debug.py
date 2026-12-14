"""Lightweight HTTP debug UI for live explore / MapService state."""

from __future__ import annotations

import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

import numpy as np

from tools.map.io import render_grid_debug
from tools.map.types import Frontier, OccupancyGrid, PoseXZYaw

_INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Explore Map Debug</title>
  <style>
    :root {
      --bg: #f3f0ea;
      --ink: #1c1a17;
      --muted: #6a645c;
      --panel: #fffdf8;
      --line: #d9d2c5;
      --accent: #0f6e56;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "IBM Plex Sans", "Noto Sans SC", sans-serif;
      background:
        radial-gradient(1200px 600px at 10% -10%, #efe6d6 0%, transparent 60%),
        var(--bg);
      color: var(--ink);
    }
    header {
      padding: 1rem 1.25rem 0.5rem;
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem 1.25rem;
      align-items: baseline;
      border-bottom: 1px solid var(--line);
    }
    h1 {
      margin: 0;
      font-size: 1.25rem;
      letter-spacing: 0.02em;
    }
    .meta { color: var(--muted); font-size: 0.92rem; }
    .meta strong { color: var(--accent); font-weight: 600; }
    main {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1rem;
      padding: 1rem 1.25rem 1.5rem;
    }
    @media (max-width: 960px) {
      main { grid-template-columns: 1fr; }
    }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 0.75rem;
      min-height: 280px;
    }
    section h2 {
      margin: 0 0 0.6rem;
      font-size: 0.95rem;
      font-weight: 600;
      color: var(--muted);
    }
    img {
      display: block;
      width: 100%;
      height: auto;
      background: #ddd;
      border-radius: 6px;
      image-rendering: pixelated;
    }
    .empty {
      color: var(--muted);
      padding: 2rem 0.5rem;
      text-align: center;
    }
  </style>
</head>
<body>
  <header>
    <h1>Explore Map Debug</h1>
    <div class="meta" id="status">connecting…</div>
  </header>
  <main>
    <section>
      <h2>RGB</h2>
      <div id="rgb-wrap" class="empty">waiting for frame</div>
    </section>
    <section>
      <h2>Occupancy + GVD</h2>
      <div class="meta" style="margin:0 0 0.5rem;font-size:0.82rem">
        青=当前位置 · 橙=目标 · 红=规划路径 · 蓝→红=历史轨迹（蓝早、红晚） · 绿=frontier · 品红=frontier目标
      </div>
      <div id="occ-wrap" class="empty">waiting for map</div>
    </section>
  </main>
  <script>
    const statusEl = document.getElementById("status");
    const rgbWrap = document.getElementById("rgb-wrap");
    const occWrap = document.getElementById("occ-wrap");
    let lastSeq = -1;

    function ensureImg(wrap, id) {
      let img = document.getElementById(id);
      if (!img) {
        wrap.className = "";
        wrap.innerHTML = "";
        img = document.createElement("img");
        img.id = id;
        img.alt = id;
        wrap.appendChild(img);
      }
      return img;
    }

    async function tick() {
      try {
        const res = await fetch("/api/state", { cache: "no-store" });
        const st = await res.json();
        const goal = st.goal;
        const pathN = st.path_count || 0;
        statusEl.innerHTML =
          `<strong>${st.title || "idle"}</strong>` +
          ` · seq ${st.seq}` +
          ` · frontiers ${st.frontiers}` +
          ` · known ${st.known_cells}` +
          (st.pose
            ? ` · pose (${st.pose.x.toFixed(2)}, ${st.pose.z.toFixed(2)}, yaw=${st.pose.yaw_deg.toFixed(1)})`
            : "") +
          (goal
            ? ` · goal (${Number(goal.x).toFixed(2)}, ${Number(goal.z).toFixed(2)})`
            : "") +
          (pathN ? ` · path ${pathN} wp` : "");
        if (st.seq !== lastSeq) {
          lastSeq = st.seq;
          if (st.has_rgb) {
            ensureImg(rgbWrap, "rgb-img").src = "/rgb.jpg?t=" + st.seq;
          }
          if (st.has_occ) {
            ensureImg(occWrap, "occ-img").src = "/occ.png?t=" + st.seq;
          }
        }
      } catch (err) {
        statusEl.textContent = "disconnected: " + err;
      }
    }
    tick();
    setInterval(tick, 400);
  </script>
</body>
</html>
"""


class MapDebugServer:
    """Background HTTP server showing the latest RGB + occupancy debug frames."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8768,
        viz_scale: int = 2,
        on_configure_vlm: Callable[..., dict[str, Any]] | None = None,
        get_vlm_config: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.viz_scale = max(1, int(viz_scale))
        self._on_configure_vlm = on_configure_vlm
        self._get_vlm_config = get_vlm_config
        self._lock = threading.RLock()
        self._seq = 0
        self._title = "idle"
        self._rgb_jpeg: bytes | None = None
        self._occ_png: bytes | None = None
        self._nav_pick_jpeg: bytes | None = None
        self._nav_pick_meta: dict[str, Any] | None = None
        self._pose: dict[str, float] | None = None
        self._goal: dict[str, float] | None = None
        self._path_count: int = 0
        self._frontiers = 0
        self._known_cells = 0
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def start(self) -> str:
        if self._thread is not None:
            return self.url
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
                return

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path in ("/", "/index.html"):
                    body = _INDEX_HTML.encode("utf-8")
                    self._send(200, "text/html; charset=utf-8", body)
                    return
                if path == "/api/state":
                    payload = json.dumps(server.snapshot(), ensure_ascii=False).encode(
                        "utf-8"
                    )
                    self._send(200, "application/json; charset=utf-8", payload)
                    return
                if path == "/api/vlm":
                    if server._get_vlm_config is None:  # noqa: SLF001
                        self._send_json(404, {"success": False, "error": "vlm config unavailable"})
                        return
                    try:
                        self._send_json(200, server._get_vlm_config())  # noqa: SLF001
                    except Exception as exc:  # noqa: BLE001
                        self._send_json(500, {"success": False, "error": str(exc)})
                    return
                if path == "/rgb.jpg":
                    data = server.rgb_jpeg()
                    if data is None:
                        self.send_error(404, "no rgb yet")
                        return
                    self._send(200, "image/jpeg", data)
                    return
                if path == "/occ.png":
                    data = server.occ_png()
                    if data is None:
                        self.send_error(404, "no occupancy yet")
                        return
                    self._send(200, "image/png", data)
                    return
                if path == "/nav_pick.jpg":
                    data = server.nav_pick_jpeg()
                    if data is None:
                        self.send_error(404, "no nav pick yet")
                        return
                    self._send(200, "image/jpeg", data)
                    return
                self.send_error(404, "not found")

            def do_POST(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path != "/api/vlm":
                    self.send_error(404, "not found")
                    return
                if server._on_configure_vlm is None:  # noqa: SLF001
                    self._send_json(404, {"success": False, "error": "vlm configure unavailable"})
                    return
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8") or "{}")
                    if not isinstance(payload, dict):
                        raise ValueError("JSON object required")
                    result = server._on_configure_vlm(  # noqa: SLF001
                        model=payload.get("model") or payload.get("vlm_model"),
                        host=payload.get("host")
                        or payload.get("vlm_host")
                        or payload.get("provider_url"),
                        api_key=payload.get("api_key") or payload.get("vlm_api_key"),
                        provider_url=payload.get("provider_url"),
                    )
                    self._send_json(200, result)
                except Exception as exc:  # noqa: BLE001
                    self._send_json(400, {"success": False, "error": str(exc)})

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send(code, "application/json; charset=utf-8", body)

            def _send(self, code: int, content_type: str, body: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        # If port=0, pick ephemeral and remember it.
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="map-debug-http",
            daemon=True,
        )
        self._thread.start()
        return self.url

    def close(self) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "seq": self._seq,
                "title": self._title,
                "has_rgb": self._rgb_jpeg is not None,
                "has_occ": self._occ_png is not None,
                "has_nav_pick": self._nav_pick_jpeg is not None,
                "nav_pick": self._nav_pick_meta,
                "pose": self._pose,
                "goal": self._goal,
                "path_count": self._path_count,
                "frontiers": self._frontiers,
                "known_cells": self._known_cells,
                "updated_at": time.time(),
            }

    def rgb_jpeg(self) -> bytes | None:
        with self._lock:
            return self._rgb_jpeg

    def occ_png(self) -> bytes | None:
        with self._lock:
            return self._occ_png

    def nav_pick_jpeg(self) -> bytes | None:
        with self._lock:
            return self._nav_pick_jpeg

    def publish_nav_pick(
        self,
        jpeg: bytes,
        *,
        meta: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._seq += 1
            self._nav_pick_jpeg = bytes(jpeg)
            self._nav_pick_meta = dict(meta) if meta else None

    def publish(
        self,
        *,
        rgb_jpeg: bytes | None = None,
        occ: OccupancyGrid | None = None,
        gvd_mask: np.ndarray | None = None,
        gvd_nodes: np.ndarray | None = None,
        frontiers: list[Frontier] | None = None,
        pose: PoseXZYaw | None = None,
        target: Frontier | None = None,
        goal: tuple[float, float] | None = None,
        path: Sequence[tuple[float, float]] | None = None,
        history: Sequence[tuple[float, float]] | None = None,
        title: str | None = None,
        **_ignored: Any,
    ) -> None:
        """Same payload shape as ExploreRosPublisher.publish for easy swap."""
        occ_png = None
        known = 0
        if occ is not None:
            known = int(((occ.grid == 0) | (occ.grid == 1)).sum())
            img = render_grid_debug(
                occ,
                gvd_mask=gvd_mask,
                gvd_nodes=gvd_nodes,
                frontiers=frontiers,
                pose=pose,
                target=target,
                goal=goal,
                path=path,
                history=history,
                scale=self.viz_scale,
                title=title,
            )
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            occ_png = buf.getvalue()

        with self._lock:
            self._seq += 1
            if title:
                self._title = title
            if rgb_jpeg:
                self._rgb_jpeg = bytes(rgb_jpeg)
            if occ_png is not None:
                self._occ_png = occ_png
                self._known_cells = known
            if frontiers is not None:
                self._frontiers = len(frontiers)
            if pose is not None:
                self._pose = pose.as_dict()
            if goal is not None:
                self._goal = {"x": float(goal[0]), "z": float(goal[1])}
            if path is not None:
                self._path_count = len(path)
