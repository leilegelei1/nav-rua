"""OpenNav-100 batch runner for the agent lab UI."""

from __future__ import annotations

import json
import logging
import math
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import httpx

from nav_robot_agent.agents.codex import CodexAgent, McpServerSpec
from nav_robot_agent.agents.codex.vln_prompt import (
    BASE_SYSTEM_PROMPT,
    OMNI_SYSTEM_PROMPT,
    VLN_INSTRUCTION_NAV_SKILL,
    build_vln_omni_prompt,
    build_vln_user_prompt,
    prompt_style_from_env,
    skill_specs_for_paths,
    system_prompt_for_mode,
)
from nav_robot_agent.config import make_run_dir
from nav_robot_agent.run_store import RunStore
from nav_robot_agent.runner import recorded_session, run_agent_turn, write_run_result
from tools.map.service import sanitize_scene_id

logger = logging.getLogger(__name__)

DEFAULT_EPISODES = (
    Path(__file__).resolve().parents[1] / "data" / "opennav_r2r_ce_100.json"
)


def load_opennav_episodes(path: Path | None = None) -> list[dict[str, Any]]:
    src = path or DEFAULT_EPISODES
    payload = json.loads(Path(src).read_text(encoding="utf-8"))
    episodes = payload.get("episodes") if isinstance(payload, dict) else payload
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"no episodes in {src}")
    out: list[dict[str, Any]] = []
    for item in episodes:
        if isinstance(item, dict):
            info = item.get("info") if isinstance(item.get("info"), dict) else {}
            geo = item.get("geodesic_distance")
            if geo is None:
                geo = info.get("geodesic_distance")
            out.append(
                {
                    "episode_id": str(item["episode_id"]),
                    "map_scene_id": item.get("map_scene_id"),
                    "trajectory_id": item.get("trajectory_id"),
                    "geodesic_distance": geo,
                    "scene_id": item.get("scene_id"),
                }
            )
        else:
            out.append({"episode_id": str(item)})
    return out


def clear_maps_folder(map_root: str | Path) -> dict[str, Any]:
    """Delete everything under map_root (keeps the root directory)."""
    root = Path(map_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    removed: list[str] = []
    for child in list(root.iterdir()):
        try:
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
            removed.append(str(child))
        except Exception as exc:  # noqa: BLE001
            logger.warning("failed to remove %s: %s", child, exc)
    return {"map_root": str(root), "removed": removed, "n_removed": len(removed)}


def _path_length_m(dump_dir: str | None) -> float | None:
    if not dump_dir:
        return None
    traj = Path(dump_dir) / "trajectory.jsonl"
    if not traj.exists():
        return None
    positions: list[list[float]] = []
    for line in traj.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("skipped"):
            continue
        pos = rec.get("position")
        if isinstance(pos, list) and len(pos) >= 3:
            positions.append([float(x) for x in pos[:3]])
    if len(positions) < 2:
        return 0.0
    return float(sum(math.dist(a, b) for a, b in zip(positions, positions[1:])))


def _oracle_success(dump_dir: str | None, success_radius: float = 3.0) -> bool | None:
    if not dump_dir:
        return None
    traj = Path(dump_dir) / "trajectory.jsonl"
    if not traj.exists():
        return None
    best = None
    for line in traj.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("success") is True:
            return True
        geo = rec.get("geodesic_to_goal")
        euc = rec.get("euclidean_to_goal")
        dist = geo if geo is not None else euc
        if dist is None:
            continue
        best = float(dist) if best is None else min(best, float(dist))
    if best is None:
        return None
    return best < float(success_radius)


def _spl(success: bool, path_len: float | None, geodesic: float | None) -> float | None:
    if not success:
        return 0.0
    if path_len is None or geodesic is None:
        return None
    if path_len <= 0:
        return 0.0
    return float(geodesic) / max(float(path_len), float(geodesic))


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    finished = [r for r in rows if r.get("finished")]
    n = len(finished)
    if n == 0:
        return {
            "n": 0,
            "sr": 0.0,
            "osr": None,
            "ne_m": None,
            "spl": None,
            "timed_out": 0,
            "skipped": 0,
            "errors": 0,
            "success_count": 0,
        }
    succ = [bool(r.get("success")) for r in finished]
    ne_vals = [
        float(r["ne_m"])
        for r in finished
        if r.get("ne_m") is not None and math.isfinite(float(r["ne_m"]))
    ]
    osr_vals = [bool(r.get("osr")) for r in finished if r.get("osr") is not None]
    spl_vals = [
        float(r["spl"])
        for r in finished
        if r.get("spl") is not None and math.isfinite(float(r["spl"]))
    ]
    return {
        "n": n,
        "success_count": sum(succ),
        "sr": 100.0 * sum(succ) / n,
        "osr": (100.0 * sum(osr_vals) / len(osr_vals)) if osr_vals else None,
        "ne_m": (sum(ne_vals) / len(ne_vals)) if ne_vals else None,
        "spl": (100.0 * sum(spl_vals) / len(spl_vals)) if spl_vals else None,
        "timed_out": sum(1 for r in finished if r.get("stop_reason") == "wall_time_limit"),
        "skipped": sum(1 for r in finished if r.get("skipped")),
        "errors": sum(1 for r in finished if r.get("error")),
    }


@dataclass
class OpenNavBatchRunner:
    """Sequential OpenNav-100 eval with skip / restart controls."""

    model: str
    provider_url: str
    api_key: str
    model_endpoint: str
    vlnce_url: str
    mcp_url: str
    map_root: str
    output_dir: Path
    episodes_json: str | None = None
    scenes_dir: str | None = None
    timeout_s: float = 600.0
    reasoning_effort: str = "low"
    max_turns: int = 0
    max_continuations: int = 3
    agent_mode: str = "mcp"
    episodes_file: Path = DEFAULT_EPISODES
    run_store: RunStore | None = None
    on_episode_begin: Callable[[dict[str, Any]], None] | None = None
    on_live_run: Callable[[dict[str, Any]], None] | None = None
    task_label: str = "OpenNav-100"
    output_subdir: str = "opennav100_lab"
    thread_name: str = "opennav100-batch"
    always_pass_episodes_file: bool = False
    oracle_success_radius: float = 3.0

    _lock: threading.RLock = field(default_factory=threading.RLock)
    _thread: threading.Thread | None = field(default=None, init=False)
    _agent: CodexAgent | None = field(default=None, init=False)
    _running: bool = field(default=False, init=False)
    _stop_batch: bool = field(default=False, init=False)
    _skip_current: bool = field(default=False, init=False)
    _restart_requested: bool = field(default=False, init=False)
    _phase: str = field(default="idle", init=False)
    _message: str = field(default="", init=False)
    _index: int = field(default=0, init=False)
    _episodes: list[dict[str, Any]] = field(default_factory=list, init=False)
    _results: list[dict[str, Any]] = field(default_factory=list, init=False)
    _run_root: Path | None = field(default=None, init=False)
    _current_episode_id: str | None = field(default=None, init=False)
    _current_map_scene_id: str | None = field(default=None, init=False)
    _current_instruction: str | None = field(default=None, init=False)
    _current_run_id: str | None = field(default=None, init=False)
    _episode_started_at: float | None = field(default=None, init=False)
    _batch_started_at: float | None = field(default=None, init=False)

    def status(self) -> dict[str, Any]:
        with self._lock:
            rows = list(self._results)
            summary = summarize_rows(rows)
            return {
                "running": self._running,
                "phase": self._phase,
                "message": self._message,
                "index": self._index,
                "total": len(self._episodes),
                "current_episode_id": self._current_episode_id,
                "current_map_scene_id": self._current_map_scene_id,
                "current_instruction": self._current_instruction,
                "current_run_id": self._current_run_id,
                "timeout_s": self.timeout_s,
                "run_root": str(self._run_root) if self._run_root else None,
                "episode_started_at": self._episode_started_at,
                "batch_started_at": self._batch_started_at,
                "elapsed_episode_s": (
                    None
                    if self._episode_started_at is None
                    else round(time.time() - self._episode_started_at, 1)
                ),
                "summary": summary,
                "results": rows,
                "recent": rows[-8:],
            }

    def _emit_live(self, payload: dict[str, Any]) -> None:
        if self.on_live_run is None:
            return
        try:
            self.on_live_run(payload)
        except Exception:  # noqa: BLE001
            logger.exception("on_live_run failed")

    def prepare_maps(self) -> dict[str, Any]:
        return clear_maps_folder(self.map_root)

    def maps_clear_policy(self) -> str:
        return "entire_folder_each_episode"

    def load_episodes(self) -> list[dict[str, Any]]:
        return load_opennav_episodes(self.episodes_file)

    def _use_omni_prompt(self) -> bool:
        if type(self).build_prompt is not OpenNavBatchRunner.build_prompt:
            return False
        return prompt_style_from_env() == "omni"

    def system_prompt(self) -> str:
        base = OMNI_SYSTEM_PROMPT if self._use_omni_prompt() else BASE_SYSTEM_PROMPT
        return system_prompt_for_mode(base, self.agent_mode)

    def skill_paths(self) -> tuple[Any, ...]:
        if self._use_omni_prompt():
            return ()
        return (VLN_INSTRUCTION_NAV_SKILL,)

    def build_prompt(
        self,
        instruction: str,
        episode_id: str,
        map_scene_id: str | None,
        ep: dict[str, Any],
    ) -> str:
        if self._use_omni_prompt():
            prompt = build_vln_omni_prompt(instruction)
        else:
            prompt = build_vln_user_prompt(instruction).replace(
                "ensure_mapping(map_scene_id) 一次；",
                "ensure_mapping(map_scene_id, force_new=True) 一次（本局必须清空并新建地图）；",
            )
        prompt += (
            f"\n\n[context] episode_id={episode_id}; "
            f"scene_id={map_scene_id} (use this scene_id for map tools)."
        )
        return prompt

    def start(
        self, *, timeout_s: float | None = None, limit: int | None = None
    ) -> dict[str, Any]:
        with self._lock:
            if self._running:
                raise RuntimeError(f"{self.task_label} batch already running")
            if timeout_s is not None:
                self.timeout_s = float(timeout_s)
            self._episodes = self.load_episodes()
            limit_applied: int | None = None
            if limit is not None and int(limit) > 0:
                limit_applied = int(limit)
                self._episodes = self._episodes[:limit_applied]
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._run_root = Path(self.output_dir) / self.output_subdir / f"eval_{stamp}"
            self._run_root.mkdir(parents=True, exist_ok=True)
            self._results = []
            self._index = 0
            self._stop_batch = False
            self._skip_current = False
            self._restart_requested = False
            self._phase = "starting"
            self._message = f"starting {self.task_label}"
            self._running = True
            self._batch_started_at = time.time()
            self._current_episode_id = None
            self._current_map_scene_id = None
            self._current_instruction = None
            self._current_run_id = None
            self._episode_started_at = None
            (self._run_root / "config.json").write_text(
                json.dumps(
                    {
                        "model": self.model,
                        "provider_url": self.provider_url,
                        "timeout_s": self.timeout_s,
                        "n": len(self._episodes),
                        "map_root": self.map_root,
                        "task": self.task_label,
                        "episodes_file": str(self.episodes_file),
                        "clear_maps": self.maps_clear_policy(),
                        **({"limit": limit_applied} if limit_applied is not None else {}),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            self._thread = threading.Thread(
                target=self._loop,
                name=self.thread_name,
                daemon=True,
            )
            self._thread.start()
            return self.status()

    def next_episode(self) -> dict[str, Any]:
        with self._lock:
            if not self._running:
                raise RuntimeError("batch is not running")
            self._skip_current = True
            self._message = "skip requested"
            agent = self._agent
        if agent is not None:
            try:
                agent.cancel("skipped")
            except Exception:  # noqa: BLE001
                logger.exception("cancel agent for skip failed")
        return self.status()

    def restart(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        with self._lock:
            if timeout_s is not None:
                self.timeout_s = float(timeout_s)
            if self._running:
                self._restart_requested = True
                self._skip_current = True
                self._message = "restart requested"
                agent = self._agent
            else:
                return self.start(timeout_s=timeout_s)
        if agent is not None:
            try:
                agent.cancel("restart")
            except Exception:  # noqa: BLE001
                logger.exception("cancel agent for restart failed")
        return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if not self._running:
                return self.status()
            self._stop_batch = True
            self._skip_current = True
            self._message = "stop requested"
            agent = self._agent
        if agent is not None:
            try:
                agent.cancel("stopped")
            except Exception:  # noqa: BLE001
                logger.exception("cancel agent for stop failed")
        return self.status()

    def _persist(self) -> None:
        if self._run_root is None:
            return
        rows = list(self._results)
        results_path = self._run_root / "results.jsonl"
        with results_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "summary": summarize_rows(rows),
            "episodes": rows,
        }
        (self._run_root / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _fetch_eval(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=10.0) as client:
                res = client.get(f"{self.vlnce_url.rstrip('/')}/status")
                data = res.json()
                if res.status_code >= 400 or not data.get("ok", True):
                    return {}
                return data
        except Exception:  # noqa: BLE001
            return {}

    def _reset_episode(self, episode_id: str, dump_dir: Path) -> dict[str, Any]:
        dump_dir.mkdir(parents=True, exist_ok=True)
        body: dict[str, Any] = {
            "episode_id": str(episode_id),
            "dump_dir": str(dump_dir),
            "dump": True,
        }
        if self.always_pass_episodes_file:
            body["episodes_json"] = str(Path(self.episodes_file).resolve())
        elif self.episodes_json:
            body["episodes_json"] = self.episodes_json
        if self.scenes_dir:
            body["scenes_dir"] = self.scenes_dir
        with httpx.Client(timeout=180.0) as client:
            res = client.post(f"{self.vlnce_url.rstrip('/')}/reset", json=body)
            data = res.json()
            if res.status_code >= 400 or not data.get("ok", True):
                raise RuntimeError(data.get("error") or f"reset failed HTTP {res.status_code}")
            instr = client.get(f"{self.vlnce_url.rstrip('/')}/instruction")
            info = instr.json() if instr.status_code < 400 else {}
        return {
            "reset": data,
            "instruction": str(info.get("instruction") or data.get("instruction") or ""),
            "map_scene_id": info.get("map_scene_id") or data.get("map_scene_id"),
            "dump_dir": data.get("dump_dir") or str(dump_dir),
        }

    def _run_one(self, ep: dict[str, Any]) -> dict[str, Any]:
        episode_id = str(ep["episode_id"])
        map_scene_id = ep.get("map_scene_id")
        if map_scene_id:
            map_scene_id = sanitize_scene_id(str(map_scene_id))
        assert self._run_root is not None
        ep_out = self._run_root / "episodes" / f"ep_{episode_id}"
        ep_out.mkdir(parents=True, exist_ok=True)
        dump_dir = ep_out / "vlnce_dump"

        with self._lock:
            self._phase = "clear_maps"
            self._message = f"clearing maps before episode {episode_id}"
            self._current_episode_id = episode_id
            self._current_map_scene_id = map_scene_id
            self._episode_started_at = time.time()
            self._skip_current = False
        cleared = self.prepare_maps()

        with self._lock:
            if self._stop_batch:
                return self._row(
                    episode_id,
                    map_scene_id,
                    cleared,
                    skipped=True,
                    stop_reason="stopped",
                    elapsed=0.0,
                )
            if self._restart_requested:
                return self._row(
                    episode_id,
                    map_scene_id,
                    cleared,
                    skipped=True,
                    stop_reason="restart",
                    elapsed=0.0,
                )
            if self._skip_current:
                return self._row(
                    episode_id,
                    map_scene_id,
                    cleared,
                    skipped=True,
                    stop_reason="skipped",
                    elapsed=0.0,
                )
            self._phase = "reset"
            self._message = f"resetting episode {episode_id}"

        t0 = time.time()
        try:
            reset_info = self._reset_episode(episode_id, dump_dir)
        except Exception as exc:  # noqa: BLE001
            return self._row(
                episode_id,
                map_scene_id,
                cleared,
                error=f"{type(exc).__name__}: {exc}",
                elapsed=time.time() - t0,
            )

        instruction = reset_info["instruction"]
        map_scene_id = reset_info.get("map_scene_id") or map_scene_id
        dump_dir_s = reset_info.get("dump_dir")
        with self._lock:
            self._current_instruction = instruction
            self._current_map_scene_id = map_scene_id
        if self.on_episode_begin is not None:
            try:
                self.on_episode_begin(
                    {
                        "episode_id": episode_id,
                        "map_scene_id": map_scene_id,
                        "instruction": instruction,
                        "cleared_maps": cleared,
                    }
                )
            except Exception:  # noqa: BLE001
                logger.exception("on_episode_begin failed")

        prompt = self.build_prompt(instruction, episode_id, map_scene_id, ep)

        with self._lock:
            if self._skip_current or self._stop_batch or self._restart_requested:
                reason = (
                    "stopped"
                    if self._stop_batch
                    else ("restart" if self._restart_requested else "skipped")
                )
                return self._row(
                    episode_id,
                    map_scene_id,
                    cleared,
                    skipped=True,
                    stop_reason=reason,
                    elapsed=time.time() - t0,
                    dump_dir=dump_dir_s,
                    instruction=instruction,
                )
            self._phase = "navigating"
            self._message = f"navigating episode {episode_id}"

        run_dir = make_run_dir(ep_out)
        result: dict[str, Any] = {
            "run_dir": str(run_dir),
            "episode_id": episode_id,
            "scene_id": map_scene_id,
            "model": self.model,
            "instruction": instruction,
        }
        run_id: str | None = None
        if self.run_store is not None:
            run_id = self.run_store.create(run_dir, instruction=prompt)
            with self._lock:
                self._current_run_id = run_id
            self._emit_live(
                {
                    "event": "run_start",
                    "run_id": run_id,
                    "episode_id": episode_id,
                    "map_scene_id": map_scene_id,
                    "instruction": instruction,
                    "prompt": prompt,
                    "run_dir": str(run_dir),
                }
            )
        agent = CodexAgent(
            model=self.model,
            api_key=self.api_key,
            reasoning_effort=self.reasoning_effort,
            cwd=str(Path.cwd()),
            mcp_servers=[McpServerSpec(name="vlnce", url=self.mcp_url)],
            system_prompt=self.system_prompt(),
            skills=skill_specs_for_paths(self.skill_paths()),
            lightweight=True,
            max_continuations=self.max_continuations,
        )
        with self._lock:
            self._agent = agent
            if self._skip_current or self._stop_batch or self._restart_requested:
                try:
                    agent.cancel(
                        "stopped"
                        if self._stop_batch
                        else ("restart" if self._restart_requested else "skipped")
                    )
                except Exception:  # noqa: BLE001
                    pass

        try:
            with recorded_session(run_dir) as recorder:
                run_agent_turn(
                    agent=agent,
                    instruction=prompt,
                    run_dir=run_dir,
                    model_endpoint=self.model_endpoint,
                    max_turns=self.max_turns,
                    timeout_s=float(self.timeout_s),
                    result=result,
                    recorder=recorder,
                    failure_label=f"{self.task_label} episode",
                )
        finally:
            with self._lock:
                self._agent = None
            if run_id is not None and self.run_store is not None:
                try:
                    self.run_store.finish(run_id, result)
                except Exception:  # noqa: BLE001
                    logger.exception("run_store.finish failed")
            with self._lock:
                if self._current_run_id == run_id:
                    self._current_run_id = None
            self._emit_live(
                {
                    "event": "run_end",
                    "run_id": run_id,
                    "episode_id": episode_id,
                    "result": result,
                }
            )

        write_run_result(run_dir, result)
        elapsed = time.time() - t0
        status = self._fetch_eval()
        success = bool(status.get("success")) and bool(status.get("done"))
        ne = status.get("euclidean_to_goal")
        if ne is None:
            ne = status.get("geodesic_to_goal")
        path_len = _path_length_m(dump_dir_s)
        geo = ep.get("geodesic_distance")
        if geo is not None:
            geo = float(geo)
        radius = ep.get("success_radius")
        if radius is None:
            radius = self.oracle_success_radius
        osr = _oracle_success(dump_dir_s, success_radius=float(radius))
        if osr is None:
            osr = bool(status.get("success")) or success
        stop_reason = result.get("stop_reason")
        skipped = stop_reason in {"skipped", "restart", "stopped"}
        return {
            "finished": True,
            "episode_id": episode_id,
            "map_scene_id": map_scene_id,
            "success": success and not skipped,
            "osr": bool(osr) if osr is not None else None,
            "ne_m": None if ne is None else float(ne),
            "spl": _spl(success and not skipped, path_len, geo),
            "path_length_m": path_len,
            "geodesic_distance_m": geo,
            "steps": status.get("steps"),
            "done": status.get("done"),
            "within_goal_radius": status.get("success"),
            "stop_reason": stop_reason,
            "skipped": skipped,
            "model_calls": result.get("model_calls"),
            "elapsed_s": round(elapsed, 2),
            "timeout_s": float(self.timeout_s),
            "cleared_maps": cleared,
            "run_dir": str(run_dir),
            "dump_dir": dump_dir_s,
            "error": result.get("error"),
            "instruction": instruction,
            "object_category": ep.get("object_category"),
        }

    def _row(
        self,
        episode_id: str,
        map_scene_id: str | None,
        cleared: dict[str, Any] | None,
        *,
        skipped: bool = False,
        stop_reason: str | None = None,
        error: str | None = None,
        elapsed: float = 0.0,
        dump_dir: str | None = None,
        instruction: str | None = None,
    ) -> dict[str, Any]:
        return {
            "finished": True,
            "episode_id": str(episode_id),
            "map_scene_id": map_scene_id,
            "success": False,
            "osr": False if skipped else None,
            "ne_m": None,
            "spl": 0.0,
            "path_length_m": None,
            "geodesic_distance_m": None,
            "steps": None,
            "done": False,
            "within_goal_radius": False,
            "stop_reason": stop_reason,
            "skipped": skipped,
            "model_calls": None,
            "elapsed_s": round(elapsed, 2),
            "timeout_s": float(self.timeout_s),
            "cleared_maps": cleared,
            "run_dir": None,
            "dump_dir": dump_dir,
            "error": error,
            "instruction": instruction,
        }

    def _loop(self) -> None:
        try:
            while True:
                with self._lock:
                    self._restart_requested = False
                    self._stop_batch = False
                    self._skip_current = False
                    self._index = 0
                    self._results = []
                    self._persist()
                    episodes = list(self._episodes)
                    total = len(episodes)

                i = 0
                while i < total:
                    with self._lock:
                        if self._stop_batch:
                            self._phase = "stopped"
                            self._message = "batch stopped"
                            break
                        if self._restart_requested:
                            self._phase = "restarting"
                            self._message = "restarting from episode 1"
                            self._results = []
                            self._persist()
                            break
                        self._index = i
                        ep = episodes[i]

                    row = self._run_one(ep)
                    with self._lock:
                        if self._restart_requested and row.get("stop_reason") == "restart":
                            # Drop the aborted episode and restart the whole list.
                            self._results = []
                            self._persist()
                            break
                        self._results.append(row)
                        self._persist()
                        self._message = (
                            f"finished {row.get('episode_id')} "
                            f"success={row.get('success')} "
                            f"({len(self._results)}/{total})"
                        )
                        if self._stop_batch:
                            self._phase = "stopped"
                            break
                        if self._restart_requested:
                            break
                    i += 1
                else:
                    with self._lock:
                        self._phase = "done"
                        self._message = f"{self.task_label} finished"
                        self._current_episode_id = None
                        self._episode_started_at = None
                    break

                with self._lock:
                    if self._stop_batch:
                        break
                    if self._restart_requested:
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        self._run_root = (
                            Path(self.output_dir) / self.output_subdir / f"eval_{stamp}"
                        )
                        self._run_root.mkdir(parents=True, exist_ok=True)
                        self._batch_started_at = time.time()
                        self._results = []
                        continue
                    break
        except Exception as exc:  # noqa: BLE001
            logger.exception("%s batch crashed", self.task_label)
            with self._lock:
                self._phase = "error"
                self._message = f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                self._running = False
                self._agent = None
                if self._phase not in {"done", "stopped", "error"}:
                    self._phase = "idle"
                self._persist()
