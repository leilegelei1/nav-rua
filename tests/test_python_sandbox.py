"""Tests for persistent bwrap Python sandbox and mcp/coding mode configuration."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mcp.server.fastmcp import FastMCP

from mcp_vlnce.python_sandbox import (
    _WORKER_SCRIPT,
    PersistentPythonSandboxManager,
    SandboxConfig,
    build_bwrap_command,
    sanitize_session_id,
)
from mcp_vlnce.server import (
    build_parser as build_mcp_parser,
    mcp as default_mcp,
    register_coding_tools,
)
from nav_robot_agent.agents.codex.vln_prompt import (
    BASE_SYSTEM_PROMPT,
    system_prompt_for_mode,
)
from nav_robot_agent.config import env_agent_mode, normalize_agent_mode


def _direct_worker_cmd(cfg: SandboxConfig, workspace_dir: Path) -> list[str]:
    """Test seam: run the worker script directly when nested bwrap userns is disabled."""
    return [
        cfg.python_executable,
        "-u",
        "-B",
        str(_WORKER_SCRIPT),
        "--workspace",
        str(workspace_dir),
        "--memory-mb",
        "0",
        "--max-output-chars",
        str(cfg.max_output_chars),
    ]


class PythonSandboxTests(unittest.TestCase):
    def test_sanitize_session_id(self) -> None:
        self.assertEqual(sanitize_session_id(""), "default")
        self.assertEqual(sanitize_session_id("../../etc/passwd"), "etc_passwd")
        self.assertEqual(sanitize_session_id("ep-42_run 1"), "ep-42_run_1")
        self.assertEqual(len(sanitize_session_id("a" * 100)), 64)

    def test_build_bwrap_command_isolation_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            ro_dir = Path(tmp) / "data"
            ro_dir.mkdir()
            cfg = SandboxConfig(
                workspace_root=Path(tmp),
                bwrap_path="/usr/bin/bwrap",
                ro_binds=((str(ro_dir), "/data_ro"),),
                memory_mb=512,
                max_output_chars=8000,
            )
            with mock.patch.dict(os.environ, {"NAV_ROBOT_API_KEY": "TOP_SECRET_KEY"}):
                cmd = build_bwrap_command(cfg, ws)

            joined = " ".join(cmd)
            self.assertIn("--unshare-all", cmd)
            self.assertIn("--clearenv", cmd)
            self.assertIn("--die-with-parent", cmd)
            self.assertIn("--new-session", cmd)
            self.assertIn("--proc", cmd)
            self.assertIn("--dev", cmd)
            self.assertIn("/tmp", cmd)
            self.assertIn(str(ws.resolve()), cmd)
            self.assertIn("/workspace", cmd)
            self.assertIn("/sandbox_worker.py", cmd)
            self.assertIn(str(ro_dir), cmd)
            self.assertIn("/data_ro", cmd)
            self.assertNotIn("TOP_SECRET_KEY", joined)
            self.assertNotIn("NAV_ROBOT_API_KEY", joined)

    def test_persistent_kernel_state_files_isolation_and_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SandboxConfig(
                workspace_root=Path(tmp),
                default_timeout_s=5.0,
                max_output_chars=1000,
            )
            mgr = PersistentPythonSandboxManager(cfg, command_builder=_direct_worker_cmd)
            try:
                # Multi-turn variable, function, and expression result persistence
                r1 = mgr.run(
                    "def add(a, b):\n    return a + b\nx = 40\nprint('init')\n",
                    session_id="s1",
                )
                self.assertTrue(r1["success"], r1)
                self.assertEqual(r1["stdout"], "init\n")
                self.assertEqual(r1["exec_count"], 1)

                r2 = mgr.run("add(x, 2)", session_id="s1")
                self.assertTrue(r2["success"], r2)
                self.assertEqual(r2["result"], "42")
                self.assertEqual(r2["exec_count"], 2)
                self.assertFalse(r2["restarted"])

                # C-level fd 1 write must not corrupt the JSON protocol
                r_fd = mgr.run(
                    "import os; os.write(1, b'raw-fd-noise\\n'); 'clean'",
                    session_id="s1",
                )
                self.assertTrue(r_fd["success"], r_fd)
                self.assertEqual(r_fd["result"], "'clean'")

                # Separate session is completely isolated
                r_other = mgr.run("x", session_id="s2")
                self.assertFalse(r_other["success"])
                self.assertIn("NameError", r_other["error"])

                # Persist a file in session workspace
                r_file = mgr.run(
                    "from pathlib import Path\nPath('note.txt').write_text('hello')\n",
                    session_id="s1",
                )
                self.assertTrue(r_file["success"], r_file)
                listed = mgr.list_files(session_id="s1")
                self.assertEqual([f["path"] for f in listed["files"]], ["note.txt"])

                # Timeout kills kernel, signals restart, preserves workspace files
                r_to = mgr.run("import time; time.sleep(5)", session_id="s1", timeout_s=0.5)
                self.assertFalse(r_to["success"])
                self.assertTrue(r_to["restarted"])
                self.assertTrue(r_to["workspace_files_preserved"])

                # After restart, memory variable x is gone but note.txt remains
                r_mem = mgr.run("x", session_id="s1")
                self.assertFalse(r_mem["success"])
                self.assertIn("NameError", r_mem["error"])

                r_read = mgr.run(
                    "from pathlib import Path; Path('note.txt').read_text()",
                    session_id="s1",
                )
                self.assertTrue(r_read["success"], r_read)
                self.assertEqual(r_read["result"], "'hello'")

                # Output truncation cap
                r_trunc = mgr.run("print('A' * 5000)", session_id="s1")
                self.assertTrue(r_trunc["success"])
                self.assertTrue(r_trunc["truncated"])
                self.assertLessEqual(len(r_trunc["stdout"]), 1000)

                # Reset with clear_files=True clears workspace
                rst = mgr.reset(session_id="s1", clear_files=True)
                self.assertTrue(rst["success"])
                self.assertEqual(rst["removed_entries"], 1)
                self.assertEqual(mgr.list_files(session_id="s1")["files"], [])
            finally:
                mgr.close_all()

    def test_mode_configuration_and_tool_registration(self) -> None:
        # Config helpers
        self.assertEqual(normalize_agent_mode(None), "mcp")
        self.assertEqual(normalize_agent_mode("CODING"), "coding")
        with self.assertRaises(ValueError):
            normalize_agent_mode("shell")
        with mock.patch.dict(os.environ, {"NAV_ROBOT_AGENT_MODE": "coding"}):
            self.assertEqual(env_agent_mode(), "coding")
            self.assertTrue(build_mcp_parser().parse_args([]).enable_coding)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NAV_ROBOT_AGENT_MODE", None)
            os.environ.pop("NAV_ROBOT_ENABLE_CODING", None)
            self.assertEqual(env_agent_mode(), "mcp")
            self.assertFalse(build_mcp_parser().parse_args([]).enable_coding)
            self.assertTrue(build_mcp_parser().parse_args(["--enable-coding"]).enable_coding)

        # CLI flag parsing (requires fastapi via provider package)
        try:
            from nav_robot_agent.cli import build_parser as build_cli_parser
        except ModuleNotFoundError as exc:
            if exc.name == "fastapi":
                pass
            else:
                raise
        else:
            cli_args = build_cli_parser().parse_args(
                ["agent-server", "-m", "m", "--provider-url", "http://127.0.0.1:9/v1", "--agent-mode", "coding"]
            )
            self.assertEqual(cli_args.agent_mode, "coding")

        # System prompt only adds coding instructions in coding mode
        self.assertEqual(system_prompt_for_mode(BASE_SYSTEM_PROMPT, "mcp"), BASE_SYSTEM_PROMPT)
        coding_prompt = system_prompt_for_mode(BASE_SYSTEM_PROMPT, "coding")
        self.assertIn("run_python", coding_prompt)
        self.assertIn("reset_python", coding_prompt)
        self.assertIn("list_workspace_files", coding_prompt)

        # Default global MCP server runs in pure MCP mode (no coding tools)
        default_names = {
            getattr(t, "name", "")
            for t in default_mcp._tool_manager.list_tools()  # noqa: SLF001
        }
        self.assertNotIn("run_python", default_names)
        self.assertNotIn("reset_python", default_names)
        self.assertNotIn("list_workspace_files", default_names)

        # Coding mode registration is idempotent and callable
        with tempfile.TemporaryDirectory() as tmp:
            mgr = PersistentPythonSandboxManager(
                SandboxConfig(workspace_root=Path(tmp)),
                command_builder=_direct_worker_cmd,
            )
            try:
                coding_mcp = FastMCP("coding-test")
                register_coding_tools(coding_mcp, mgr)
                register_coding_tools(coding_mcp, mgr)  # idempotent
                names = {
                    getattr(t, "name", "")
                    for t in coding_mcp._tool_manager.list_tools()  # noqa: SLF001
                }
                self.assertEqual(
                    names, {"run_python", "reset_python", "list_workspace_files"}
                )
            finally:
                mgr.close_all()

    def test_real_bwrap_execution_if_supported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = PersistentPythonSandboxManager(SandboxConfig(workspace_root=Path(tmp)))
            try:
                res = mgr.run("v = 21\nv * 2", session_id="bwrap_check")
                if not res.get("success") and any(
                    hint in str(res.get("error", ""))
                    for hint in (
                        "Creating new namespace failed",
                        "Operation not permitted",
                        "Function not implemented",
                        "not found on PATH",
                    )
                ):
                    self.skipTest(f"bwrap unavailable in this runtime: {res['error']}")
                self.assertTrue(res["success"], res)
                self.assertEqual(res["result"], "42")
                res2 = mgr.run("v + 1", session_id="bwrap_check")
                self.assertTrue(res2["success"], res2)
                self.assertEqual(res2["result"], "22")
            finally:
                mgr.close_all()


if __name__ == "__main__":
    unittest.main()
