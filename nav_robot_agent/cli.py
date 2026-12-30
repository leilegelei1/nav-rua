"""CLI entry: experiment lab."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from nav_robot_agent.config import (
    AGENT_MODES,
    env_agent_mode,
    env_api_key,
    env_provider_url,
    env_tool_call_format,
)
from nav_robot_agent.provider.chat_bridge import TOOL_CALL_FORMATS


def add_tool_call_format_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tool-call-format",
        default=env_tool_call_format(),
        choices=list(TOOL_CALL_FORMATS),
        help=(
            "How to decode model tool calls: auto (structured, else Qwen/Hermes XML), "
            "openai (structured only), qwen_xml (force XML parse). "
            "Env: NAV_ROBOT_TOOL_CALL_FORMAT"
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nav-robot-agent")
    sub = parser.add_subparsers(dest="command", required=True)

    lab = sub.add_parser(
        "agent-server",
        help="Experiment lab UI: episode setup + agent chat + RGB/map debug",
    )
    lab.add_argument("--model", "-m", required=True, help="Upstream VLM / model name")
    lab.add_argument(
        "--provider-url",
        default=env_provider_url(),
        help="OpenAI-compatible base URL, e.g. http://127.0.0.1:30000/v1",
    )
    lab.add_argument("--api-key", default=env_api_key())
    lab.add_argument("--output-dir", default="runs")
    lab.add_argument("--reasoning-effort", default="low")
    lab.add_argument("--max-turns", type=int, default=0)
    lab.add_argument("--host", default="127.0.0.1")
    lab.add_argument("--port", type=int, default=8765)
    lab.add_argument(
        "--vlnce-url",
        default=os.environ.get("VLNCE_SERVER_URL", "http://127.0.0.1:18765"),
    )
    lab.add_argument(
        "--mcp-url",
        default=os.environ.get("NAV_ROBOT_MCP_URL", "http://127.0.0.1:8767/mcp"),
    )
    lab.add_argument(
        "--map-debug-url",
        default=os.environ.get("NAV_ROBOT_MAP_DEBUG_URL", "http://127.0.0.1:8768"),
    )
    lab.add_argument(
        "--map-root",
        default=os.environ.get("NAV_ROBOT_MAP_ROOT", "maps"),
    )
    lab.add_argument("--episodes-json", default=None)
    lab.add_argument("--scenes-dir", default=None)
    lab.add_argument(
        "--objectnav-episodes-json",
        default=None,
        help="ObjectNav episode file for objnav-100 object-goal eval "
        "(default: data/objectnav_mp3d_val_100.json)",
    )
    lab.add_argument(
        "--agent-mode",
        default=env_agent_mode(),
        choices=list(AGENT_MODES),
        help=(
            "Execution mode: mcp (pure MCP tools only, default) or coding "
            "(also enable persistent bwrap-sandboxed Python MCP tools). "
            "Env: NAV_ROBOT_AGENT_MODE"
        ),
    )
    lab.add_argument(
        "--enable-thinking",
        default=os.environ.get("NAV_ROBOT_ENABLE_THINKING", "auto"),
        choices=["auto", "true", "false"],
        help=(
            "Enable model thinking: auto (provider default), true, or false. "
            "Env: NAV_ROBOT_ENABLE_THINKING"
        ),
    )
    lab.add_argument(
        "--no-hoist-tool-images",
        action="store_true",
        help="Disable hoisting tool-returned images to the user message",
    )
    lab.add_argument(
        "--max-history-images",
        type=int,
        default=int(os.environ.get("NAV_ROBOT_MAX_HISTORY_IMAGES") or 0),
        help=(
            "Keep only the last N observation images in history; older images "
            "are replaced with text placeholders. 0 means unlimited (default). "
            "Env: NAV_ROBOT_MAX_HISTORY_IMAGES"
        ),
    )
    add_tool_call_format_arg(lab)

    return parser


def parse_enable_thinking(value: str) -> bool | None:
    mapping = {"auto": None, "true": True, "false": False}
    return mapping[value]


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "agent-server":
        if not args.provider_url:
            parser.error("--provider-url or NAV_ROBOT_PROVIDER_URL is required")
        from nav_robot_agent.agent_server import AgentLabConfig, run_agent_server

        run_agent_server(
            AgentLabConfig(
                model=args.model,
                provider_url=args.provider_url,
                api_key=args.api_key,
                output_dir=Path(args.output_dir),
                host=args.host,
                port=args.port,
                vlnce_url=args.vlnce_url,
                mcp_url=args.mcp_url,
                map_debug_url=args.map_debug_url,
                map_root=args.map_root,
                reasoning_effort=args.reasoning_effort,
                max_turns=args.max_turns,
                tool_call_format=args.tool_call_format,
                agent_mode=args.agent_mode,
                episodes_json=args.episodes_json,
                scenes_dir=args.scenes_dir,
                objectnav_episodes_json=args.objectnav_episodes_json,
                enable_thinking=parse_enable_thinking(args.enable_thinking),
                hoist_tool_images=not args.no_hoist_tool_images,
                max_history_images=(
                    args.max_history_images if args.max_history_images > 0 else None
                ),
            )
        )
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
