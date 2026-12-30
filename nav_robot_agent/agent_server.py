"""Experiment lab: episode setup + agent chat + RGB/map debug panels."""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from nav_robot_agent.agents.codex import CodexAgent, McpServerSpec
from nav_robot_agent.agents.codex.vln_prompt import (
    ALL_NAV_SKILLS,
    BASE_SYSTEM_PROMPT,
    skill_specs_for_paths,
    system_prompt_for_mode,
)
from nav_robot_agent.config import make_run_dir
from nav_robot_agent.objectnav_batch import ObjectNavBatchRunner, load_objectnav_episodes
from nav_robot_agent.opennav_batch import OpenNavBatchRunner, load_opennav_episodes
from nav_robot_agent.run_store import RunStore
from nav_robot_agent.runner import recorded_session, run_agent_turn, write_run_result
from nav_robot_agent.provider import ProviderGateway
from mcp_vlnce.pose import StartFrame
from tools.map.io import render_grid_debug
from tools.map.service import MapService, default_map_root

logger = logging.getLogger(__name__)


def _world_pose_to_map(
    start: StartFrame | None,
    position: list[float] | None,
    rotation_xyzw: list[float] | None = None,
) -> dict[str, float] | None:
    """Convert a world pose into map/start_baselink using ``start`` as origin."""
    if start is None or not position or len(position) < 3:
        return None
    try:
        if rotation_xyzw is None or len(rotation_xyzw) < 4:
            # Points (e.g. episode goal) have no heading — borrow map-origin yaw.
            rotation_xyzw = start.rotation.as_quat().tolist()
        pose = start.relative(
            [float(position[0]), float(position[1]), float(position[2])],
            [float(x) for x in rotation_xyzw],
        )
        return pose.as_dict()
    except Exception:  # noqa: BLE001
        logger.debug("world→map convert failed", exc_info=True)
        return None


def _load_map_start_frame(
    map_root: str | Path, scene_id: str | None
) -> StartFrame | None:
    if not scene_id:
        return None
    try:
        if not MapService.exists(map_root, scene_id):
            return None
        svc = MapService.open_scene(scene_id, map_root=map_root)
        raw = svc.meta().get("start_frame")
        if not isinstance(raw, dict):
            return None
        return StartFrame.from_dict(raw)
    except Exception:  # noqa: BLE001
        logger.debug("load map start_frame failed", exc_info=True)
        return None

STATIC = Path(__file__).resolve().parent / "ui" / "agent_lab" / "static"


class EpisodeResetRequest(BaseModel):
    episode_id: str = Field(min_length=1)
    scene_id: str | None = None


class GoRequest(BaseModel):
    instruction: str = Field(min_length=1)


class OpenNavStartRequest(BaseModel):
    timeout_s: float = Field(default=600.0, ge=30.0, le=3600.0)
    limit: int | None = Field(default=None, ge=1, le=1000)


class ObjectNavStartRequest(BaseModel):
    timeout_s: float = Field(default=900.0, ge=30.0, le=3600.0)
    clear_maps: bool = True


@dataclass
class AgentLabConfig:
    model: str
    provider_url: str
    api_key: str
    output_dir: Path = Path("runs")
    host: str = "127.0.0.1"
    port: int = 8765
    vlnce_url: str = "http://127.0.0.1:18765"
    mcp_url: str = "http://127.0.0.1:8767/mcp"
    map_debug_url: str = "http://127.0.0.1:8768"
    map_root: str = "maps"
    reasoning_effort: str = "low"
    max_turns: int = 0
    tool_call_format: str = "auto"
    agent_mode: str = "mcp"
    episodes_json: str | None = None
    scenes_dir: str | None = None
    objectnav_episodes_json: str | None = None
    enable_thinking: bool | None = None
    hoist_tool_images: bool = True
    max_history_images: int | None = None


@dataclass
class AgentLabService:
    config: AgentLabConfig
    gateway: ProviderGateway
    _lock: threading.Lock = field(default_factory=threading.Lock)
    busy: bool = False
    episode_id: str | None = None
    scene_id: str | None = None
    episode_instruction: str = ""
    current_run_id: str | None = None
    run_store: RunStore = field(default_factory=RunStore)
    _episode_start_position: list[float] | None = None
    _episode_start_rotation: list[float] | None = None
    _episode_goal_position: list[float] | None = None
    _episode_success_radius: float | None = None
    _episode_start_frame: StartFrame | None = None
    opennav: OpenNavBatchRunner | None = None
    objectnav: ObjectNavBatchRunner | None = None

    def _batch_running(self) -> bool:
        if self.opennav is not None and self.opennav.status().get("running"):
            return True
        if self.objectnav is not None and self.objectnav.status().get("running"):
            return True
        return False

    def status(self) -> dict[str, Any]:
        batch = self.opennav_status()
        object_batch = self.objectnav_status()
        live_run_id = (
            batch.get("current_run_id")
            or object_batch.get("current_run_id")
            or self.current_run_id
        )
        return {
            "busy": self.busy or bool(batch.get("running")) or bool(object_batch.get("running")),
            "model": self.config.model,
            "provider_url": self.config.provider_url,
            "vlnce_url": self.config.vlnce_url,
            "mcp_url": self.config.mcp_url,
            "agent_mode": self.config.agent_mode,
            "map_debug_url": self.config.map_debug_url,
            "map_root": self.config.map_root,
            "episode_id": self.episode_id,
            "scene_id": self.scene_id,
            "episode_instruction": self.episode_instruction
            or batch.get("current_instruction")
            or object_batch.get("current_instruction")
            or "",
            "current_run_id": live_run_id,
            "opennav": batch,
            "objectnav": object_batch,
        }

    def _ensure_opennav(self) -> OpenNavBatchRunner:
        if self.opennav is None:
            env_ep = os.environ.get("NAV_ROBOT_OPENNAV_EPISODES_FILE", "").strip()
            extra_kwargs: dict[str, Any] = {}
            if env_ep:
                extra_kwargs["episodes_file"] = Path(env_ep)
            self.opennav = OpenNavBatchRunner(
                model=self.config.model,
                provider_url=self.config.provider_url,
                api_key=self.config.api_key,
                model_endpoint=self.gateway.endpoint,
                vlnce_url=self.config.vlnce_url,
                mcp_url=self.config.mcp_url,
                map_root=self.config.map_root,
                output_dir=Path(self.config.output_dir),
                episodes_json=self.config.episodes_json,
                **extra_kwargs,
                scenes_dir=self.config.scenes_dir,
                timeout_s=600.0,
                reasoning_effort=self.config.reasoning_effort,
                max_turns=self.config.max_turns,
                agent_mode=self.config.agent_mode,
                run_store=self.run_store,
                on_episode_begin=self._on_opennav_episode_begin,
                on_live_run=self._on_opennav_live_run,
            )
        else:
            self.opennav.model_endpoint = self.gateway.endpoint
            self.opennav.map_root = self.config.map_root
            self.opennav.mcp_url = self.config.mcp_url
            self.opennav.vlnce_url = self.config.vlnce_url
            self.opennav.agent_mode = self.config.agent_mode
            self.opennav.run_store = self.run_store
            self.opennav.on_live_run = self._on_opennav_live_run
            self.opennav.on_episode_begin = self._on_opennav_episode_begin
        return self.opennav

    def _on_opennav_episode_begin(self, info: dict[str, Any]) -> None:
        """Keep lab header / debug panels aligned with the active batch episode."""
        self.episode_id = str(info.get("episode_id") or "") or None
        self.scene_id = str(info.get("map_scene_id") or "") or None
        instr = info.get("instruction")
        if isinstance(instr, str):
            self.episode_instruction = instr

    def _on_opennav_live_run(self, info: dict[str, Any]) -> None:
        """Mirror batch agent turns into the same RunStore stream the Go button uses."""
        if info.get("event") != "run_start":
            return
        run_id = info.get("run_id")
        self.current_run_id = str(run_id) if run_id else None
        if isinstance(info.get("instruction"), str):
            self.episode_instruction = info["instruction"]
        if info.get("episode_id"):
            self.episode_id = str(info["episode_id"])
        if info.get("map_scene_id"):
            self.scene_id = str(info["map_scene_id"])

    def opennav_status(self) -> dict[str, Any]:
        runner = self._ensure_opennav()
        st = runner.status()
        try:
            st["catalog_n"] = len(load_opennav_episodes())
        except Exception:  # noqa: BLE001
            st["catalog_n"] = st.get("total") or 0
        return st

    def opennav_start(
        self, timeout_s: float = 600.0, limit: int | None = None
    ) -> dict[str, Any]:
        if self.busy:
            raise RuntimeError("agent chat is busy; wait or stop it first")
        if self.objectnav is not None and self.objectnav.status().get("running"):
            raise RuntimeError("objnav-100找物正在运行，请先停止")
        runner = self._ensure_opennav()
        return runner.start(timeout_s=timeout_s, limit=limit)

    def opennav_next(self) -> dict[str, Any]:
        return self._ensure_opennav().next_episode()

    def opennav_restart(self, timeout_s: float = 600.0) -> dict[str, Any]:
        if self.busy and not (self.opennav and self.opennav.status().get("running")):
            raise RuntimeError("agent chat is busy; wait or stop it first")
        if self.objectnav is not None and self.objectnav.status().get("running"):
            raise RuntimeError("objnav-100找物正在运行，请先停止")
        return self._ensure_opennav().restart(timeout_s=timeout_s)

    def _ensure_objectnav(self) -> ObjectNavBatchRunner:
        if self.objectnav is None:
            episodes_file = (
                Path(self.config.objectnav_episodes_json)
                if self.config.objectnav_episodes_json
                else None
            )
            kwargs: dict[str, Any] = {}
            if episodes_file is not None:
                kwargs["episodes_file"] = episodes_file
            self.objectnav = ObjectNavBatchRunner(
                model=self.config.model,
                provider_url=self.config.provider_url,
                api_key=self.config.api_key,
                model_endpoint=self.gateway.endpoint,
                vlnce_url=self.config.vlnce_url,
                mcp_url=self.config.mcp_url,
                map_root=self.config.map_root,
                output_dir=Path(self.config.output_dir),
                scenes_dir=self.config.scenes_dir,
                timeout_s=900.0,
                reasoning_effort=self.config.reasoning_effort,
                max_turns=self.config.max_turns,
                agent_mode=self.config.agent_mode,
                run_store=self.run_store,
                on_episode_begin=self._on_opennav_episode_begin,
                on_live_run=self._on_opennav_live_run,
                **kwargs,
            )
        else:
            self.objectnav.model_endpoint = self.gateway.endpoint
            self.objectnav.map_root = self.config.map_root
            self.objectnav.mcp_url = self.config.mcp_url
            self.objectnav.vlnce_url = self.config.vlnce_url
            self.objectnav.agent_mode = self.config.agent_mode
            self.objectnav.run_store = self.run_store
            self.objectnav.on_live_run = self._on_opennav_live_run
            self.objectnav.on_episode_begin = self._on_opennav_episode_begin
        return self.objectnav

    def objectnav_status(self) -> dict[str, Any]:
        runner = self._ensure_objectnav()
        st = runner.status()
        try:
            st["catalog_n"] = len(load_objectnav_episodes(runner.episodes_file))
        except Exception:  # noqa: BLE001
            st["catalog_n"] = st.get("total") or 0
        st["episodes_file"] = str(runner.episodes_file)
        return st

    def objectnav_start(
        self,
        timeout_s: float = 900.0,
        clear_maps: bool = True,
    ) -> dict[str, Any]:
        if self.busy:
            raise RuntimeError("agent chat is busy; wait or stop it first")
        if self.opennav is not None and self.opennav.status().get("running"):
            raise RuntimeError("OpenNav-100 batch is running; stop it first")
        return self._ensure_objectnav().start(
            timeout_s=timeout_s,
            clear_maps=clear_maps,
        )

    def objectnav_next(self) -> dict[str, Any]:
        return self._ensure_objectnav().next_episode()

    def objectnav_restart(
        self,
        timeout_s: float = 900.0,
        clear_maps: bool | None = None,
    ) -> dict[str, Any]:
        if self.busy and not (self.objectnav and self.objectnav.status().get("running")):
            raise RuntimeError("agent chat is busy; wait or stop it first")
        if self.opennav is not None and self.opennav.status().get("running"):
            raise RuntimeError("OpenNav-100 batch is running; stop it first")
        return self._ensure_objectnav().restart(
            timeout_s=timeout_s,
            clear_maps=clear_maps,
        )

    def objectnav_stop(self) -> dict[str, Any]:
        return self._ensure_objectnav().stop()

    def opennav_stop(self) -> dict[str, Any]:
        return self._ensure_opennav().stop()

    def reset_episode(self, episode_id: str, scene_id: str | None = None) -> dict[str, Any]:
        if self.busy:
            raise RuntimeError("agent is busy")
        if self._batch_running():
            raise RuntimeError("a batch evaluation is running; stop it first")
        eid = episode_id.strip()
        dump_dir = Path(self.config.output_dir) / "vlnce_dump" / eid
        dump_dir.mkdir(parents=True, exist_ok=True)
        body: dict[str, Any] = {
            "episode_id": eid,
            "dump_dir": str(dump_dir),
            "dump": True,
        }
        if self.config.episodes_json:
            body["episodes_json"] = self.config.episodes_json
        if self.config.scenes_dir:
            body["scenes_dir"] = self.config.scenes_dir

        with httpx.Client(timeout=180.0) as client:
            health = client.get(f"{self.config.vlnce_url.rstrip('/')}/health")
            if health.status_code >= 400:
                raise RuntimeError(f"VLNCE unhealthy: HTTP {health.status_code}")
            reset = client.post(f"{self.config.vlnce_url.rstrip('/')}/reset", json=body)
            try:
                reset_payload = reset.json()
            except Exception:
                reset_payload = {}
            if reset.status_code >= 400 or not reset_payload.get("ok", True):
                detail = ""
                if isinstance(reset_payload, dict):
                    detail = str(reset_payload.get("error") or reset_payload.get("detail") or "")
                raise RuntimeError(detail or f"reset failed: HTTP {reset.status_code}")
            # Prefer /episode_info; fall back to /instruction for older servers.
            info_payload: dict[str, Any] = {}
            info = client.get(f"{self.config.vlnce_url.rstrip('/')}/episode_info")
            if info.status_code < 400:
                info_payload = info.json()
            else:
                instr = client.get(f"{self.config.vlnce_url.rstrip('/')}/instruction")
                instr.raise_for_status()
                info_payload = instr.json()

        instruction = str(info_payload.get("instruction") or "")
        sid = (
            (scene_id or "").strip()
            or str(info_payload.get("map_scene_id") or "").strip()
            or str(reset_payload.get("map_scene_id") or "").strip()
            or str(info_payload.get("scene_id") or "").strip()
            or eid
        )
        start_pos = (
            info_payload.get("start_position")
            or reset_payload.get("position")
        )
        start_rot = (
            info_payload.get("start_rotation")
            or reset_payload.get("rotation")
        )
        goal_pos = info_payload.get("goal_position")
        success_radius = info_payload.get("success_radius")
        self.episode_id = eid
        self.scene_id = sid
        self.episode_instruction = instruction
        self._episode_start_position = (
            [float(x) for x in start_pos] if isinstance(start_pos, (list, tuple)) else None
        )
        self._episode_start_rotation = (
            [float(x) for x in start_rot] if isinstance(start_rot, (list, tuple)) else None
        )
        self._episode_goal_position = (
            [float(x) for x in goal_pos] if isinstance(goal_pos, (list, tuple)) else None
        )
        try:
            self._episode_success_radius = (
                float(success_radius) if success_radius is not None else None
            )
        except (TypeError, ValueError):
            self._episode_success_radius = None
        self._episode_start_frame = None
        if self._episode_start_position and self._episode_start_rotation:
            try:
                self._episode_start_frame = StartFrame.from_world(
                    self._episode_start_position,
                    self._episode_start_rotation,
                )
            except Exception:  # noqa: BLE001
                logger.debug("build episode StartFrame failed", exc_info=True)
        return {
            "success": True,
            "episode_id": eid,
            "scene_id": sid,
            "dataset_scene_id": info_payload.get("scene_id"),
            "map_scene_id": info_payload.get("map_scene_id") or sid,
            "trajectory_id": info_payload.get("trajectory_id"),
            "instruction": instruction,
            "goal_position": self._episode_goal_position,
            "success_radius": self._episode_success_radius,
            "reset": {
                "dump_dir": reset_payload.get("dump_dir"),
                "episode_id": reset_payload.get("episode_id", eid),
                "scene_id": reset_payload.get("scene_id"),
                "map_scene_id": reset_payload.get("map_scene_id"),
            },
            "map_exists": MapService.exists(self.config.map_root, sid),
            "map_db": str(MapService.scene_db_path(self.config.map_root, sid)),
        }

    def start_go(self, instruction: str) -> dict[str, Any]:
        if not self.episode_id:
            raise RuntimeError("confirm an episode first")
        if self._batch_running():
            raise RuntimeError("a batch evaluation is running; stop it first")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("agent is already running")
        self.busy = True
        try:
            # Make scene_id explicit so the agent does not invent apartment_001.
            sid = self.scene_id or self.episode_id
            wrapped = (
                f"{instruction.strip()}\n\n"
                f"[context] episode_id={self.episode_id}; "
                f"scene_id={sid} (use this scene_id for map tools)."
            )
            run_dir = make_run_dir(self.config.output_dir)
            run_id = self.run_store.create(run_dir, instruction=wrapped)
            self.current_run_id = run_id
            threading.Thread(
                target=self._run_turn,
                args=(wrapped, run_dir, run_id),
                name=f"agent-lab-{run_id}",
                daemon=True,
            ).start()
            return {"run_id": run_id, "run_dir": str(run_dir)}
        except Exception:
            self.busy = False
            self.current_run_id = None
            self._lock.release()
            raise

    def _run_turn(self, instruction: str, run_dir: Path, run_id: str) -> None:
        with recorded_session(run_dir) as recorder:
            agent = CodexAgent(
                model=self.config.model,
                api_key=self.config.api_key,
                reasoning_effort=self.config.reasoning_effort,
                cwd=str(Path.cwd()),
                mcp_servers=[McpServerSpec(name="vlnce", url=self.config.mcp_url)],
                system_prompt=system_prompt_for_mode(
                    BASE_SYSTEM_PROMPT, self.config.agent_mode
                ),
                skills=skill_specs_for_paths(ALL_NAV_SKILLS),
                lightweight=True,
            )
            result: dict[str, Any] = {
                "run_dir": str(run_dir),
                "instruction": instruction,
                "episode_id": self.episode_id,
                "scene_id": self.scene_id,
                "model": self.config.model,
            }
            run_agent_turn(
                agent=agent,
                instruction=instruction,
                run_dir=run_dir,
                model_endpoint=self.gateway.endpoint,
                max_turns=self.config.max_turns,
                result=result,
                recorder=recorder,
                failure_label="Agent lab turn",
            )
            write_run_result(run_dir, result)
            self.run_store.finish(run_id, result)
            self.busy = False
            self.current_run_id = None
            self._lock.release()

    def run_state(self, run_id: str) -> dict[str, Any]:
        return self.run_store.state(run_id)

    def debug_rgb(self) -> bytes | None:
        try:
            with httpx.Client(timeout=30.0) as client:
                res = client.get(f"{self.config.vlnce_url.rstrip('/')}/observation")
                res.raise_for_status()
                payload = res.json()
            raw = payload.get("rgb_base64")
            if not raw:
                return None
            import base64

            return base64.b64decode(raw)
        except Exception:  # noqa: BLE001
            logger.debug("debug rgb fetch failed", exc_info=True)
            return None

    def debug_nav_pick_jpeg(self) -> bytes | None:
        try:
            with httpx.Client(timeout=5.0) as client:
                res = client.get(f"{self.config.map_debug_url.rstrip('/')}/nav_pick.jpg")
                if res.status_code == 200 and res.content:
                    return res.content
        except Exception:  # noqa: BLE001
            pass
        return None

    def debug_map_png(self) -> bytes | None:
        # Prefer MCP-side MapDebugServer (online mapping live view).
        try:
            with httpx.Client(timeout=5.0) as client:
                res = client.get(f"{self.config.map_debug_url.rstrip('/')}/occ.png")
                if res.status_code == 200 and res.content:
                    return res.content
        except Exception:  # noqa: BLE001
            pass

        # Fallback: render persisted scene map if present.
        sid = self.scene_id or self.episode_id
        if not sid:
            return None
        try:
            if not MapService.exists(self.config.map_root, sid):
                return None
            svc = MapService.open_scene(sid, map_root=self.config.map_root)
            img = render_grid_debug(
                svc.occ,
                gvd_mask=svc.gvd_mask,
                gvd_nodes=svc.gvd_nodes,
                scale=2,
                title=f"scene={sid}",
            )
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception:  # noqa: BLE001
            logger.debug("debug map render failed", exc_info=True)
            return None

    def debug_state(self) -> dict[str, Any]:
        has_rgb = False
        has_map = False
        map_hint = "waiting for map (load_map / start_mapping)"
        map_pose = None
        map_nav_goal = None
        has_nav_pick = False
        nav_pick_meta = None
        vln_status: dict[str, Any] = {}
        sid = self.scene_id or self.episode_id

        # Always express poses in the persisted map frame when available.
        map_start = _load_map_start_frame(self.config.map_root, sid)
        if map_start is None:
            map_start = self._episode_start_frame

        try:
            with httpx.Client(timeout=3.0) as client:
                st = client.get(f"{self.config.vlnce_url.rstrip('/')}/status")
                if st.status_code == 200:
                    vln_status = st.json() or {}
                    if self._episode_goal_position is None:
                        gp = vln_status.get("goal_position")
                        if isinstance(gp, (list, tuple)) and len(gp) >= 3:
                            self._episode_goal_position = [float(x) for x in gp[:3]]
                    if self._episode_success_radius is None and vln_status.get(
                        "success_radius"
                    ) is not None:
                        try:
                            self._episode_success_radius = float(
                                vln_status["success_radius"]
                            )
                        except (TypeError, ValueError):
                            pass
                    has_rgb = bool(self.episode_id)

                md = client.get(f"{self.config.map_debug_url.rstrip('/')}/api/state")
                if md.status_code == 200:
                    payload = md.json() or {}
                    has_map = bool(payload.get("has_occ"))
                    if has_map:
                        map_hint = payload.get("title") or "mcp map debug"
                    map_pose = payload.get("pose")
                    map_nav_goal = payload.get("goal")
                    has_nav_pick = bool(payload.get("has_nav_pick"))
                    nav_pick_meta = payload.get("nav_pick")
        except Exception:  # noqa: BLE001
            pass

        if not has_rgb and self.episode_id:
            has_rgb = True

        if not has_map:
            if sid and MapService.exists(self.config.map_root, sid):
                has_map = True
                map_hint = f"persisted map for scene={sid}"
            elif sid:
                map_hint = f"no map yet for scene={sid}"

        # Current / target: both in map/start_baselink.
        current_map = map_pose
        if current_map is None and isinstance(vln_status.get("position"), list):
            current_map = _world_pose_to_map(
                map_start,
                vln_status.get("position"),
                vln_status.get("rotation")
                if isinstance(vln_status.get("rotation"), list)
                else None,
            )
        target_map = _world_pose_to_map(
            map_start,
            self._episode_goal_position,
            None,
        )

        return {
            "has_rgb": has_rgb,
            "has_map": has_map,
            "map_hint": map_hint,
            "episode_id": self.episode_id,
            "scene_id": self.scene_id,
            "ts": time.time(),
            "steps": vln_status.get("steps"),
            "done": vln_status.get("done"),
            "success": vln_status.get("success"),
            "euclidean_to_goal": vln_status.get("euclidean_to_goal"),
            "geodesic_to_goal": vln_status.get("geodesic_to_goal"),
            "success_radius": self._episode_success_radius
            if self._episode_success_radius is not None
            else vln_status.get("success_radius"),
            "current_pose": current_map,
            "target_pose": target_map,
            "nav_goal_map": map_nav_goal,
            "pose_frame": "map/start_baselink",
            "has_nav_pick": has_nav_pick,
            "nav_pick": nav_pick_meta,
        }


def create_app(service: AgentLabService) -> FastAPI:
    app = FastAPI(title="nav-robot-agent lab")
    app.state.service = service

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return service.status()

    @app.post("/api/episode/reset")
    def episode_reset(body: EpisodeResetRequest) -> dict[str, Any]:
        try:
            return service.reset_episode(body.episode_id, body.scene_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/chat/go")
    def chat_go(body: GoRequest) -> dict[str, Any]:
        try:
            return service.start_go(body.instruction.strip())
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/opennav/status")
    def opennav_status() -> dict[str, Any]:
        return service.opennav_status()

    @app.post("/api/opennav/start")
    def opennav_start(body: OpenNavStartRequest | None = None) -> dict[str, Any]:
        try:
            timeout_s = 600.0 if body is None else float(body.timeout_s)
            limit = None if body is None else body.limit
            return service.opennav_start(timeout_s=timeout_s, limit=limit)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/opennav/next")
    def opennav_next() -> dict[str, Any]:
        try:
            return service.opennav_next()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/opennav/restart")
    def opennav_restart(body: OpenNavStartRequest | None = None) -> dict[str, Any]:
        try:
            timeout_s = 600.0 if body is None else float(body.timeout_s)
            return service.opennav_restart(timeout_s=timeout_s)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/opennav/stop")
    def opennav_stop() -> dict[str, Any]:
        try:
            return service.opennav_stop()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/objectnav/status")
    def objectnav_status() -> dict[str, Any]:
        return service.objectnav_status()

    @app.post("/api/objectnav/start")
    def objectnav_start(body: ObjectNavStartRequest | None = None) -> dict[str, Any]:
        try:
            timeout_s = 900.0 if body is None else float(body.timeout_s)
            clear_maps = True if body is None else bool(body.clear_maps)
            return service.objectnav_start(timeout_s=timeout_s, clear_maps=clear_maps)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/objectnav/next")
    def objectnav_next() -> dict[str, Any]:
        try:
            return service.objectnav_next()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/objectnav/restart")
    def objectnav_restart(body: ObjectNavStartRequest | None = None) -> dict[str, Any]:
        try:
            timeout_s = 900.0 if body is None else float(body.timeout_s)
            clear_maps = None if body is None else bool(body.clear_maps)
            return service.objectnav_restart(timeout_s=timeout_s, clear_maps=clear_maps)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/objectnav/stop")
    def objectnav_stop() -> dict[str, Any]:
        try:
            return service.objectnav_stop()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/state")
    def run_state(run_id: str) -> dict[str, Any]:
        try:
            return service.run_state(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="unknown run") from exc

    @app.get("/api/debug/state")
    def debug_state() -> dict[str, Any]:
        return service.debug_state()

    @app.get("/api/debug/rgb")
    def debug_rgb() -> Response:
        data = service.debug_rgb()
        if not data:
            raise HTTPException(status_code=404, detail="no rgb")
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/debug/map")
    def debug_map() -> Response:
        data = service.debug_map_png()
        if not data:
            raise HTTPException(status_code=404, detail="no map")
        return Response(content=data, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/debug/nav_pick")
    def debug_nav_pick() -> Response:
        data = service.debug_nav_pick_jpeg()
        if not data:
            raise HTTPException(status_code=404, detail="no nav pick")
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def push_mapping_vlm_config(config: AgentLabConfig, *, retries: int = 8) -> dict[str, Any] | None:
    """Push agent-server model/provider/api_key to mcp_vlnce map-debug /api/vlm."""
    base = (config.map_debug_url or "").rstrip("/")
    if not base:
        logger.warning("map_debug_url empty; skip mapping VLM push")
        return None
    url = f"{base}/api/vlm"
    payload = {
        "model": config.model,
        "host": config.provider_url,
        "provider_url": config.provider_url,
        "api_key": config.api_key,
    }
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            with httpx.Client(timeout=3.0) as client:
                res = client.post(url, json=payload)
                data = res.json() if res.content else {}
                if res.is_success and data.get("success", True) is not False:
                    return data if isinstance(data, dict) else {"raw": data}
                last_err = RuntimeError(f"HTTP {res.status_code}: {data}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.4 * (attempt + 1))
    logger.warning(
        "failed to push mapping VLM config to %s: %s "
        "(start nav stack / mcp_vlnce first, or call configure_mapping_vlm)",
        url,
        last_err,
    )
    return None


def run_agent_server(config: AgentLabConfig) -> None:
    map_root = os.environ.get("NAV_ROBOT_MAP_ROOT", config.map_root)
    config.map_root = str(default_map_root() if not map_root else Path(map_root).expanduser())
    gateway = ProviderGateway(
        config.provider_url,
        api_key=config.api_key,
        tool_call_format=config.tool_call_format,
        enable_thinking=config.enable_thinking,
        hoist_tool_images=config.hoist_tool_images,
        max_history_images=config.max_history_images,
    )
    gateway.start()
    service = AgentLabService(config=config, gateway=gateway)
    app = create_app(service)
    print(f"[agent-server] web       http://{config.host}:{config.port}", flush=True)
    print(f"[agent-server] vlnce     {config.vlnce_url}", flush=True)
    print(f"[agent-server] mcp       {config.mcp_url}", flush=True)
    print(f"[agent-server] map-debug {config.map_debug_url}", flush=True)
    print(f"[agent-server] map-root  {config.map_root}", flush=True)
    print(
        f"[agent-server] mapping-vlm model={config.model} host={config.provider_url}",
        flush=True,
    )
    vlm = push_mapping_vlm_config(config)
    if vlm:
        print(
            "[agent-server] mapping-vlm pushed "
            f"model={vlm.get('vlm_model')} host={vlm.get('vlm_host')}",
            flush=True,
        )
    else:
        print(
            "[agent-server] mapping-vlm push failed "
            f"(is map-debug up at {config.map_debug_url}?)",
            flush=True,
        )
    try:
        uvicorn.run(app, host=config.host, port=config.port, log_level="info")
    finally:
        try:
            gateway.stop()
        except Exception:
            logger.exception("failed to stop gateway")
