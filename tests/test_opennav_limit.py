"""Tests for OpenNav batch limit, thinking/hoist flags, and CLI wiring."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

# mcp_vlnce lives under mcps/; make it importable when running from a worktree.
_MCPS_DIR = str(Path(__file__).resolve().parents[1] / "mcps")
if _MCPS_DIR not in sys.path:
    sys.path.insert(0, _MCPS_DIR)

from nav_robot_agent import cli
from nav_robot_agent.agent_server import OpenNavStartRequest
from nav_robot_agent.opennav_batch import OpenNavBatchRunner


class TestOpenNavStartRequestLimit:
    def test_limit_defaults_to_none(self) -> None:
        assert OpenNavStartRequest().limit is None

    def test_limit_accepts_valid_values(self) -> None:
        assert OpenNavStartRequest(limit=1).limit == 1
        assert OpenNavStartRequest(limit=1000).limit == 1000

    @pytest.mark.parametrize("bad", [0, -1, 1001])
    def test_limit_rejects_out_of_range(self, bad: int) -> None:
        with pytest.raises(ValidationError):
            OpenNavStartRequest(limit=bad)


class TestCliArgs:
    def test_enable_thinking_default_auto(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NAV_ROBOT_ENABLE_THINKING", raising=False)
        args = cli.build_parser().parse_args(["agent-server", "-m", "model"])
        assert args.enable_thinking == "auto"
        assert args.no_hoist_tool_images is False

    def test_enable_thinking_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NAV_ROBOT_ENABLE_THINKING", "false")
        args = cli.build_parser().parse_args(["agent-server", "-m", "model"])
        assert args.enable_thinking == "false"

    @pytest.mark.parametrize("value", ["true", "false", "auto"])
    def test_enable_thinking_accepts_choices(self, value: str) -> None:
        args = cli.build_parser().parse_args(
            ["agent-server", "-m", "model", "--enable-thinking", value]
        )
        assert args.enable_thinking == value

    def test_enable_thinking_rejects_invalid(self) -> None:
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(
                ["agent-server", "-m", "model", "--enable-thinking", "maybe"]
            )

    def test_no_hoist_tool_images_flag(self) -> None:
        args = cli.build_parser().parse_args(
            ["agent-server", "-m", "model", "--no-hoist-tool-images"]
        )
        assert args.no_hoist_tool_images is True

    def test_parse_enable_thinking_mapping(self) -> None:
        assert cli.parse_enable_thinking("auto") is None
        assert cli.parse_enable_thinking("true") is True
        assert cli.parse_enable_thinking("false") is False


class _DummyThread:
    def __init__(self, *, target=None, name=None, daemon=None, **_kwargs):
        self.target = target
        self.name = name
        self.daemon = daemon
        self.started = False

    def start(self) -> None:
        self.started = True

    def is_alive(self) -> bool:
        return False

    def join(self, timeout=None) -> None:
        return None


def _make_runner(tmp_path: Path, episodes: int = 5) -> OpenNavBatchRunner:
    runner = OpenNavBatchRunner(
        model="m",
        provider_url="http://provider",
        api_key="k",
        model_endpoint="http://endpoint",
        vlnce_url="http://vlnce",
        mcp_url="http://mcp",
        map_root=str(tmp_path / "maps"),
        output_dir=tmp_path / "runs",
    )
    runner.load_episodes = lambda: [
        {"episode_id": f"ep{i}"} for i in range(episodes)
    ]
    return runner


def test_start_slices_episodes_and_records_limit(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path, episodes=5)
    with patch("nav_robot_agent.opennav_batch.threading.Thread", _DummyThread):
        status = runner.start(limit=2)
    assert status["total"] == 2
    assert [ep["episode_id"] for ep in runner._episodes] == ["ep0", "ep1"]
    config = json.loads((runner._run_root / "config.json").read_text(encoding="utf-8"))
    assert config["limit"] == 2
    assert config["n"] == 2


def test_start_without_limit_keeps_all_episodes(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path, episodes=3)
    with patch("nav_robot_agent.opennav_batch.threading.Thread", _DummyThread):
        status = runner.start()
    assert status["total"] == 3
    assert len(runner._episodes) == 3
    config = json.loads((runner._run_root / "config.json").read_text(encoding="utf-8"))
    assert "limit" not in config


def test_start_with_zero_limit_keeps_all_episodes(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path, episodes=3)
    with patch("nav_robot_agent.opennav_batch.threading.Thread", _DummyThread):
        status = runner.start(limit=0)
    assert status["total"] == 3
    config = json.loads((runner._run_root / "config.json").read_text(encoding="utf-8"))
    assert "limit" not in config
