"""Persistent bubblewrap-sandboxed Python kernel manager for coding mode.

Keeps one long-lived Python worker process per ``session_id`` inside ``bwrap``
so variables, imports, and workspace files persist across multiple turns while
blocking network access, host writes outside the workspace, and host env leaks.
"""

from __future__ import annotations

import json
import logging
import os
import re
import select
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_WORKER_SCRIPT = Path(__file__).resolve().with_name("_kernel_worker.py")
_SESSION_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_FORBIDDEN_AUTO_BINDS = frozenset({"/", "/home", "/root", "/etc", "/var", "/tmp", "/proc", "/dev"})


def sanitize_session_id(session_id: str | None) -> str:
    cleaned = _SESSION_RE.sub("_", str(session_id or "").strip()).strip("_")
    return (cleaned or "default")[:64]


def default_coding_workspace_root() -> Path:
    raw = os.environ.get("NAV_ROBOT_CODING_WORKSPACE_ROOT", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (Path.cwd() / ".nav_stack" / "coding_workspaces").resolve()


@dataclass
class SandboxConfig:
    workspace_root: Path = field(default_factory=default_coding_workspace_root)
    python_executable: str = field(default_factory=lambda: sys.executable)
    bwrap_path: str = field(default_factory=lambda: shutil.which("bwrap") or "bwrap")
    default_timeout_s: float = 30.0
    max_timeout_s: float = 120.0
    startup_timeout_s: float = 15.0
    memory_mb: int = 1024
    idle_ttl_s: float = 600.0
    max_sessions: int = 8
    max_output_chars: int = 64_000
    ro_binds: tuple[tuple[str, str], ...] = ()


def _extra_python_prefixes(python_executable: str) -> list[str]:
    """Return non-/usr prefixes needed so conda/venv interpreters run in bwrap."""
    candidates: list[str] = []
    exe_resolved = os.path.realpath(python_executable)
    if exe_resolved == os.path.realpath(sys.executable):
        candidates.extend([sys.prefix, sys.base_prefix])
    else:
        candidates.append(str(Path(python_executable).resolve().parent.parent))
    out: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        if not raw:
            continue
        p = str(Path(raw).resolve())
        if p in seen or p in _FORBIDDEN_AUTO_BINDS:
            continue
        if p == "/usr" or p.startswith("/usr/"):
            continue
        if os.path.isdir(p):
            seen.add(p)
            out.append(p)
    return out


def build_bwrap_command(
    config: SandboxConfig,
    workspace_dir: Path,
    *,
    worker_script: Path = _WORKER_SCRIPT,
) -> list[str]:
    """Build the ``bwrap`` invocation wrapping the persistent Python kernel."""
    bwrap = config.bwrap_path
    if not bwrap or not (os.path.isfile(bwrap) and os.access(bwrap, os.X_OK)):
        resolved = shutil.which(bwrap or "bwrap")
        if not resolved:
            raise RuntimeError(
                "bubblewrap (bwrap) is required for coding mode but was not found on PATH."
            )
        bwrap = resolved

    cmd: list[str] = [
        bwrap,
        "--die-with-parent",
        "--new-session",
        "--unshare-all",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/local/bin:/usr/bin:/bin",
        "--setenv",
        "HOME",
        "/workspace",
        "--setenv",
        "TMPDIR",
        "/tmp",
        "--setenv",
        "PYTHONUNBUFFERED",
        "1",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "PYTHONNOUSERSITE",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "MKL_NUM_THREADS",
        "1",
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    for sys_path in ("/bin", "/lib", "/lib64", "/sbin"):
        if os.path.islink(sys_path):
            cmd.extend(["--symlink", os.readlink(sys_path), sys_path])
        elif os.path.exists(sys_path):
            cmd.extend(["--ro-bind", sys_path, sys_path])
    if os.path.isfile("/etc/ld.so.cache"):
        cmd.extend(["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"])
    for prefix in _extra_python_prefixes(config.python_executable):
        cmd.extend(["--ro-bind", prefix, prefix])
    for src, dst in config.ro_binds:
        if os.path.exists(src):
            cmd.extend(["--ro-bind", str(src), str(dst)])

    cmd.extend(
        [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(workspace_dir.resolve()),
            "/workspace",
            "--ro-bind",
            str(worker_script.resolve()),
            "/sandbox_worker.py",
            "--chdir",
            "/workspace",
            "--",
            config.python_executable,
            "-u",
            "-B",
            "/sandbox_worker.py",
            "--workspace",
            "/workspace",
            "--memory-mb",
            str(int(config.memory_mb)),
            "--max-output-chars",
            str(int(config.max_output_chars)),
        ]
    )
    return cmd


class _KernelSession:
    """One persistent worker process bound to a single workspace directory."""

    def __init__(self, session_id: str, workspace_dir: Path, config: SandboxConfig) -> None:
        self.session_id = session_id
        self.workspace_dir = workspace_dir
        self.config = config
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[bytes] | None = None
        self.stderr_tail: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self._stdout_buf = bytearray()
        self.last_used = time.monotonic()
        self.exec_count = 0
        self.next_id = 1

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for raw in iter(pipe.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip("\n")
                self.stderr_tail.append(line)
                if len(self.stderr_tail) > 40:
                    del self.stderr_tail[:-40]
        except Exception:  # noqa: BLE001
            pass

    def _read_json_line(self, timeout_s: float) -> dict[str, Any]:
        if self.proc is None or self.proc.stdout is None:
            raise RuntimeError("kernel process is not running")
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        while True:
            nl = self._stdout_buf.find(b"\n")
            if nl >= 0:
                line = bytes(self._stdout_buf[:nl])
                del self._stdout_buf[: nl + 1]
                if not line.strip():
                    continue
                return json.loads(line.decode("utf-8", errors="replace"))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Execution timed out after {timeout_s:.1f}s")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise TimeoutError(f"Execution timed out after {timeout_s:.1f}s")
            chunk = os.read(fd, 65536)
            if not chunk:
                detail = "\n".join(self.stderr_tail[-10:]).strip()
                msg = "sandbox worker exited unexpectedly"
                if detail:
                    msg = f"{msg}: {detail}"
                raise RuntimeError(msg)
            self._stdout_buf.extend(chunk)

    def start(self, command_builder: Callable[[SandboxConfig, Path], list[str]]) -> None:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        cmd = command_builder(self.config, self.workspace_dir)
        self.stderr_tail.clear()
        self._stdout_buf.clear()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(self.proc.stderr,),
            daemon=True,
        )
        self._stderr_thread.start()
        try:
            ready = self._read_json_line(self.config.startup_timeout_s)
        except Exception:
            # Give stderr reader a brief moment so bwrap errors are captured.
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.3)
            detail = "\n".join(self.stderr_tail[-10:]).strip()
            self.kill()
            if detail:
                raise RuntimeError(f"Failed to start Python sandbox: {detail}") from None
            raise
        if not ready.get("ready"):
            self.kill()
            raise RuntimeError(f"Unexpected sandbox handshake: {ready!r}")
        self.exec_count = 0
        self.last_used = time.monotonic()

    def kill(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=3.0)
        except Exception:  # noqa: BLE001
            pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:  # noqa: BLE001
                pass
        self._stdout_buf.clear()

    def execute(
        self,
        code: str,
        timeout_s: float,
        command_builder: Callable[[SandboxConfig, Path], list[str]],
        *,
        reset_before: bool = False,
    ) -> dict[str, Any]:
        restarted = False
        if reset_before and self.is_alive():
            self.kill()
            restarted = True

        if not self.is_alive():
            self.start(command_builder)
            restarted = restarted or self.exec_count > 0

        assert self.proc is not None and self.proc.stdin is not None
        req_id = self.next_id
        self.next_id += 1
        payload = json.dumps({"id": req_id, "op": "exec", "code": code}) + "\n"
        try:
            self.proc.stdin.write(payload.encode("utf-8"))
            self.proc.stdin.flush()
            resp = self._read_json_line(timeout_s)
        except TimeoutError as exc:
            self.kill()
            self.last_used = time.monotonic()
            return {
                "success": False,
                "session_id": self.session_id,
                "stdout": "",
                "stderr": "",
                "result": None,
                "error": str(exc),
                "restarted": True,
                "workspace_files_preserved": True,
                "hint": (
                    "Kernel exceeded timeout and was killed. The next call will "
                    "start a fresh Python kernel; files in /workspace remain intact."
                ),
            }
        except Exception as exc:  # noqa: BLE001
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.2)
            self.kill()
            self.last_used = time.monotonic()
            return {
                "success": False,
                "session_id": self.session_id,
                "stdout": "",
                "stderr": "\n".join(self.stderr_tail[-10:]),
                "result": None,
                "error": str(exc),
                "restarted": True,
                "workspace_files_preserved": True,
                "hint": (
                    "Kernel exited unexpectedly and was reset. The next call will "
                    "start a fresh Python kernel; files in /workspace remain intact."
                ),
            }

        self.exec_count += 1
        self.last_used = time.monotonic()
        return {
            "success": bool(resp.get("ok")),
            "session_id": self.session_id,
            "exec_count": self.exec_count,
            "stdout": str(resp.get("stdout") or ""),
            "stderr": str(resp.get("stderr") or ""),
            "result": resp.get("result"),
            "error": resp.get("error"),
            "truncated": bool(resp.get("truncated")),
            "restarted": restarted,
            "workspace": "/workspace",
        }


class PersistentPythonSandboxManager:
    """Manages per-session persistent ``bwrap`` Python kernels."""

    def __init__(
        self,
        config: SandboxConfig | None = None,
        *,
        command_builder: Callable[[SandboxConfig, Path], list[str]] | None = None,
    ) -> None:
        self.config = config or SandboxConfig()
        self._command_builder = command_builder or build_bwrap_command
        self._lock = threading.Lock()
        self._sessions: dict[str, _KernelSession] = {}

    def _workspace_for(self, session_id: str) -> Path:
        return self.config.workspace_root / session_id

    def _reap_locked(self, now: float) -> list[_KernelSession]:
        to_kill: list[_KernelSession] = []
        if self.config.idle_ttl_s > 0:
            expired = [
                sid
                for sid, sess in self._sessions.items()
                if now - sess.last_used > self.config.idle_ttl_s
            ]
            for sid in expired:
                to_kill.append(self._sessions.pop(sid))
        while len(self._sessions) > max(1, int(self.config.max_sessions)):
            oldest_sid = min(self._sessions, key=lambda k: self._sessions[k].last_used)
            to_kill.append(self._sessions.pop(oldest_sid))
        return to_kill

    def _get_session(self, session_id: str) -> _KernelSession:
        sid = sanitize_session_id(session_id)
        now = time.monotonic()
        with self._lock:
            to_kill = self._reap_locked(now)
            sess = self._sessions.get(sid)
            if sess is None:
                sess = _KernelSession(sid, self._workspace_for(sid), self.config)
                self._sessions[sid] = sess
                to_kill.extend(self._reap_locked(now))
        for dead in to_kill:
            with dead.lock:
                dead.kill()
        return sess

    def run(
        self,
        code: str,
        *,
        session_id: str = "default",
        timeout_s: float | None = None,
        reset: bool = False,
    ) -> dict[str, Any]:
        if not str(code or "").strip():
            return {"success": False, "error": "code must be non-empty"}
        limit = self.config.default_timeout_s if timeout_s is None else float(timeout_s)
        limit = max(0.5, min(limit, self.config.max_timeout_s))
        sess = self._get_session(session_id)
        with sess.lock:
            try:
                return sess.execute(
                    code,
                    limit,
                    self._command_builder,
                    reset_before=bool(reset),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Python sandbox startup failed: %s", exc)
                return {
                    "success": False,
                    "session_id": sess.session_id,
                    "error": str(exc),
                }

    def reset(
        self,
        *,
        session_id: str = "default",
        clear_files: bool = False,
    ) -> dict[str, Any]:
        sid = sanitize_session_id(session_id)
        with self._lock:
            sess = self._sessions.pop(sid, None)
        if sess is not None:
            with sess.lock:
                sess.kill()
        ws = self._workspace_for(sid)
        removed_files = 0
        if clear_files and ws.exists():
            ws_root = ws.resolve()
            for child in list(ws.iterdir()):
                try:
                    if child.is_symlink() or child.is_file():
                        child.unlink()
                        removed_files += 1
                    elif child.is_dir() and ws_root in child.resolve().parents:
                        shutil.rmtree(child)
                        removed_files += 1
                except OSError:
                    pass
        return {
            "success": True,
            "session_id": sid,
            "kernel_reset": True,
            "cleared_files": bool(clear_files),
            "removed_entries": removed_files,
        }

    def list_files(self, *, session_id: str = "default") -> dict[str, Any]:
        sid = sanitize_session_id(session_id)
        ws = self._workspace_for(sid)
        if not ws.exists():
            return {"success": True, "session_id": sid, "workspace": "/workspace", "files": []}
        ws_root = ws.resolve()
        files: list[dict[str, Any]] = []
        for root, dirs, names in os.walk(ws_root):
            dirs.sort()
            for name in sorted(names):
                full = Path(root) / name
                if full.is_symlink():
                    continue
                try:
                    resolved = full.resolve()
                    if ws_root not in resolved.parents:
                        continue
                    rel = resolved.relative_to(ws_root).as_posix()
                    files.append({"path": rel, "size_bytes": resolved.stat().st_size})
                except OSError:
                    continue
        return {
            "success": True,
            "session_id": sid,
            "workspace": "/workspace",
            "files": files,
        }

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in sessions:
            with sess.lock:
                sess.kill()
