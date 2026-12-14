"""In-memory run registry shared by the experiment lab."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nav_robot_agent.ui.web.server import RunReader


class RunStore:
    def __init__(self) -> None:
        self._readers: dict[str, RunReader] = {}
        self._metadata: dict[str, dict[str, Any]] = {}

    @property
    def metadata(self) -> dict[str, dict[str, Any]]:
        return self._metadata

    @property
    def readers(self) -> dict[str, RunReader]:
        return self._readers

    def create(self, run_dir: Path, *, instruction: str) -> str:
        reader = RunReader(run_dir)
        run_id = reader.run_id
        self._readers[run_id] = reader
        self._metadata[run_id] = {
            "id": run_id,
            "name": run_dir.name,
            "run_dir": str(run_dir),
            "instruction": instruction,
            "running": True,
            "success": None,
        }
        return run_id

    def finish(self, run_id: str, result: dict[str, Any]) -> None:
        meta = self._metadata.get(run_id)
        if meta is not None:
            meta.update(
                running=False,
                success=result.get("success"),
                result=result,
            )

    def state(self, run_id: str) -> dict[str, Any]:
        reader = self._readers.get(run_id)
        meta = self._metadata.get(run_id)
        if reader is None or meta is None:
            raise KeyError(run_id)
        state = reader.poll()
        state.update(
            run_id=run_id,
            running=bool(meta.get("running")),
            success=meta.get("success"),
            instruction=meta.get("instruction") or state.get("instruction"),
        )
        return state
