"""Persistent Python kernel worker executed inside a bubblewrap (bwrap) sandbox.

Communicates over newline-delimited JSON on stdin and the original stdout fd.
Fd 1 is redirected to /dev/null during user code execution so accidental writes
from C extensions cannot corrupt the protocol stream.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import os
import sys
import traceback
from typing import Any


class _BoundedBuffer(io.TextIOBase):
    """In-memory text buffer capped at ``max_chars`` to prevent runaway prints."""

    def __init__(self, max_chars: int) -> None:
        self._max = max(256, int(max_chars))
        self._parts: list[str] = []
        self._len = 0
        self.truncated = False

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            s = str(s)
        total = len(s)
        remaining = self._max - self._len
        if remaining > 0:
            chunk = s[:remaining]
            self._parts.append(chunk)
            self._len += len(chunk)
        if total > remaining:
            self.truncated = True
        return total

    def getvalue(self) -> str:
        return "".join(self._parts)


def _apply_memory_limit(memory_mb: int) -> None:
    if memory_mb <= 0:
        return
    try:
        import resource

        limit = int(memory_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, OSError, ValueError):
        # Best-effort inside sandbox; host manager still enforces timeout/kills.
        pass


def _format_value(value: Any, max_chars: int) -> tuple[str | None, bool]:
    if value is None:
        return None, False
    try:
        text = repr(value)
    except Exception as exc:  # noqa: BLE001
        text = f"<unrepresentable {type(value).__name__}: {exc}>"
    if len(text) > max_chars:
        return text[:max_chars], True
    return text, False


def _exec_code(
    code: str,
    namespace: dict[str, Any],
    max_output_chars: int,
) -> dict[str, Any]:
    out_buf = _BoundedBuffer(max_output_chars)
    err_buf = _BoundedBuffer(max_output_chars)
    result_text: str | None = None
    result_truncated = False
    error_text: str | None = None
    ok = True

    try:
        tree = ast.parse(code, "<run_python>", "exec")
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = tree.body.pop()
                if tree.body:
                    exec_obj = compile(tree, "<run_python>", "exec")
                    exec(exec_obj, namespace)
                expr_mod = ast.Expression(body=last_expr.value)
                ast.fix_missing_locations(expr_mod)
                eval_obj = compile(expr_mod, "<run_python>", "eval")
                value = eval(eval_obj, namespace)
                namespace["_"] = value
                result_text, result_truncated = _format_value(value, max_output_chars)
            else:
                exec_obj = compile(tree, "<run_python>", "exec")
                exec(exec_obj, namespace)
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        ok = False
        error_text = traceback.format_exc()
        if len(error_text) > max_output_chars:
            error_text = error_text[:max_output_chars] + "\n...[truncated]"

    return {
        "ok": ok,
        "stdout": out_buf.getvalue(),
        "stderr": err_buf.getvalue(),
        "result": result_text,
        "error": error_text,
        "truncated": bool(out_buf.truncated or err_buf.truncated or result_truncated),
    }


def _open_protocol_streams() -> tuple[io.TextIOBase, io.TextIOBase]:
    proto_in_fd = os.dup(0)
    proto_out_fd = os.dup(1)
    devnull_fd = os.open(os.devnull, os.O_RDWR)
    try:
        os.dup2(devnull_fd, 0)
        os.dup2(devnull_fd, 1)
    finally:
        os.close(devnull_fd)
    proto_in = os.fdopen(proto_in_fd, "r", encoding="utf-8", errors="replace")
    proto_out = os.fdopen(proto_out_fd, "w", encoding="utf-8", buffering=1)
    return proto_in, proto_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--memory-mb", type=int, default=1024)
    parser.add_argument("--max-output-chars", type=int, default=64000)
    args = parser.parse_args(argv)

    workspace = os.path.abspath(args.workspace)
    os.makedirs(workspace, exist_ok=True)
    os.chdir(workspace)
    if workspace not in sys.path:
        sys.path.insert(0, workspace)

    _apply_memory_limit(args.memory_mb)

    proto_in, proto_out = _open_protocol_streams()
    namespace: dict[str, Any] = {"__name__": "__main__", "__doc__": None}

    # Signal readiness so the parent knows bwrap + Python initialized cleanly.
    proto_out.write(json.dumps({"ready": True, "cwd": workspace}) + "\n")
    proto_out.flush()

    for line in proto_in:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            op = req.get("op", "exec")
            if op == "ping":
                resp: dict[str, Any] = {"id": req_id, "ok": True, "op": "ping"}
            elif op == "shutdown":
                resp = {"id": req_id, "ok": True, "op": "shutdown"}
                proto_out.write(json.dumps(resp) + "\n")
                proto_out.flush()
                return 0
            else:
                code = str(req.get("code", ""))
                resp = _exec_code(code, namespace, args.max_output_chars)
                resp["id"] = req_id
        except Exception as exc:  # noqa: BLE001
            resp = {
                "id": req_id,
                "ok": False,
                "stdout": "",
                "stderr": "",
                "result": None,
                "error": f"kernel protocol error: {exc}",
                "truncated": False,
            }
        proto_out.write(json.dumps(resp, ensure_ascii=False) + "\n")
        proto_out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
