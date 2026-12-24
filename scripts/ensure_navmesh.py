#!/usr/bin/env python
"""Check and extract Habitat-Sim .navmesh files for R2R/VLN-CE GLB scenes.

Intended to run with ``VLNCE_PYTHON`` (Python 3.6 + Habitat-Sim 0.1.7).
``--check-only`` works on any Python version without Habitat-Sim.

Examples:
  # Check/extract all scenes referenced by data/opennav_r2r_ce_100.json
  "$VLNCE_PYTHON" scripts/ensure_navmesh.py

  # Custom episodes JSON and scenes directory
  "$VLNCE_PYTHON" scripts/ensure_navmesh.py \
      --episodes-json data/opennav_r2r_ce_100.json \
      --scenes-dir /data/MatterPort3D

  # Extract specific GLB(s) or scan a whole directory
  "$VLNCE_PYTHON" scripts/ensure_navmesh.py --scene /path/to/scene.glb
  "$VLNCE_PYTHON" scripts/ensure_navmesh.py --scan-dir /data/MatterPort3D/mp3d

  # Check only without modifying disk (exit code 1 if any navmesh is missing)
  python3 scripts/ensure_navmesh.py --check-only
"""

import argparse
import logging
import os
import sys
from typing import Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vlnce.dataset import DEFAULT_EPISODES_JSON, DEFAULT_SCENES_DIR  # noqa: E402
from vlnce.navmesh import (  # noqa: E402
    default_navmesh_cache_dir,
    ensure_navmeshes_for_episodes,
)


def build_parser():
    # type: () -> argparse.ArgumentParser
    parser = argparse.ArgumentParser(
        description="Check and extract Habitat-Sim .navmesh files for GLB scenes."
    )
    parser.add_argument(
        "--episodes-json",
        action="append",
        default=None,
        help="Episodes JSON to inspect (repeatable; default: {}).".format(
            DEFAULT_EPISODES_JSON
        ),
    )
    parser.add_argument(
        "--scenes-dir",
        default=os.environ.get("VLNCE_SCENES_DIR", DEFAULT_SCENES_DIR),
        help="Matterport3D root directory (default: {}).".format(DEFAULT_SCENES_DIR),
    )
    parser.add_argument(
        "--scene",
        action="append",
        default=None,
        help="Explicit GLB scene path to check/extract (repeatable).",
    )
    parser.add_argument(
        "--scan-dir",
        action="append",
        default=None,
        help="Directory to recursively scan for *.glb files (repeatable).",
    )
    parser.add_argument(
        "--cache-dir",
        default=default_navmesh_cache_dir(),
        help="Fallback directory when a scene directory is read-only (default: env VLNCE_NAVMESH_CACHE_DIR or .nav_stack/navmeshes).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild .navmesh even if one already exists.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check for missing .navmesh files; exit 1 if any are missing.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail with non-zero exit code if any referenced GLB file is missing.",
    )
    parser.add_argument("--agent-height", type=float, default=None)
    parser.add_argument("--agent-radius", type=float, default=None)
    parser.add_argument("--agent-max-climb", type=float, default=None)
    parser.add_argument("--agent-max-slope", type=float, default=None)
    parser.add_argument("--cell-size", type=float, default=None)
    parser.add_argument("--cell-height", type=float, default=None)
    parser.add_argument(
        "--include-static-objects",
        action="store_true",
        default=None,
        help="Include static rigid objects when computing navmesh.",
    )
    return parser


def _split_episodes_args(values):
    # type: (Optional[List[str]]) -> Optional[List[str]]
    if not values:
        return None
    out = []  # type: List[str]
    for item in values:
        for part in str(item).split(os.pathsep):
            part = part.strip()
            if part:
                out.append(part)
    return out or None


def _settings_overrides(args):
    # type: (argparse.Namespace) -> Dict[str, object]
    overrides = {}  # type: Dict[str, object]
    for key in (
        "agent_height",
        "agent_radius",
        "agent_max_climb",
        "agent_max_slope",
        "cell_size",
        "cell_height",
        "include_static_objects",
    ):
        val = getattr(args, key, None)
        if val is not None:
            overrides[key] = val
    return overrides


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    episodes_jsons = _split_episodes_args(args.episodes_json)
    if episodes_jsons is None and not args.scene and not args.scan_dir:
        episodes_jsons = [DEFAULT_EPISODES_JSON]

    result = ensure_navmeshes_for_episodes(
        episodes_jsons=episodes_jsons,
        scenes_dir=args.scenes_dir,
        scene_paths=args.scene,
        scan_dirs=args.scan_dir,
        cache_dir=args.cache_dir,
        force=args.force,
        check_only=args.check_only,
        skip_missing=not args.strict,
        settings_overrides=_settings_overrides(args),
    )

    if result["missing_scenes"]:
        logging.warning(
            "Skipped %d missing scene GLB(s): %s",
            len(result["missing_scenes"]),
            ", ".join(result["missing_scenes"]),
        )
    if result["missing_navmesh"]:
        logging.warning(
            "Missing navmesh for %d scene(s):\n  - %s",
            len(result["missing_navmesh"]),
            "\n  - ".join(result["missing_navmesh"]),
        )
    logging.info(
        "[navmesh] checked=%d existing=%d extracted=%d missing_navmesh=%d missing_scenes=%d",
        len(result["scenes"]),
        len(result["existing"]),
        len(result["extracted"]),
        len(result["missing_navmesh"]),
        len(result["missing_scenes"]),
    )
    if args.check_only and result["missing_navmesh"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
