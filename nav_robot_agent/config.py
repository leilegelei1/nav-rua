"""Runtime configuration helpers."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path


def env_api_key(default: str = "nav-robot") -> str:
    return os.environ.get("NAV_ROBOT_API_KEY") or default


def env_provider_url(default: str | None = None) -> str | None:
    return os.environ.get("NAV_ROBOT_PROVIDER_URL") or default


def env_tool_call_format(default: str = "auto") -> str:
    return os.environ.get("NAV_ROBOT_TOOL_CALL_FORMAT") or default


def make_run_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for suffix in range(1000):
        name = f"run_{stamp}" if suffix == 0 else f"run_{stamp}_{suffix:03d}"
        run_dir = output_dir / name
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not allocate a unique run directory in {output_dir}")
