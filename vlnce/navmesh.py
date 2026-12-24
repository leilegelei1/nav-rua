"""NavMesh discovery, extraction, and caching helpers (Python 3.6+ compatible)."""

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .dataset import DEFAULT_EPISODES_JSON, DEFAULT_SCENES_DIR, _resolve_scene_path, load_episodes_index

logger = logging.getLogger(__name__)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_navmesh_cache_dir():
    # type: () -> str
    """Return writable fallback dir for navmeshes when scene dir is read-only."""
    override = os.environ.get("VLNCE_NAVMESH_CACHE_DIR", "").strip()
    if override:
        return override
    return os.path.join(_REPO_ROOT, ".nav_stack", "navmeshes")


def navmesh_path_for_scene(scene_path):
    # type: (str) -> str
    """Return Habitat-Sim's default sibling .navmesh path for a .glb scene."""
    if scene_path.lower().endswith(".glb"):
        return scene_path[:-4] + ".navmesh"
    return scene_path + ".navmesh"


def cached_navmesh_path(scene_path, cache_dir):
    # type: (str, str) -> str
    """Return fallback cached .navmesh path under ``cache_dir``."""
    return os.path.join(cache_dir, os.path.basename(navmesh_path_for_scene(scene_path)))


def is_valid_navmesh(path):
    # type: (Optional[str]) -> bool
    """Return True if ``path`` exists and is a non-empty file."""
    if not path:
        return False
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def find_existing_navmesh(scene_path, cache_dir=None):
    # type: (str, Optional[str]) -> Optional[str]
    """Find an existing .navmesh next to ``scene_path`` or inside ``cache_dir``."""
    primary = navmesh_path_for_scene(scene_path)
    if is_valid_navmesh(primary):
        return primary
    if cache_dir:
        fallback = cached_navmesh_path(scene_path, cache_dir)
        if is_valid_navmesh(fallback):
            return fallback
    return None


def _require_habitat_sim():
    # type: () -> Any
    try:
        import habitat_sim
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "habitat_sim is not available in this Python. "
            "Run with VLNCE_PYTHON (the vlnce conda env).\n"
            "Original import error: {}".format(exc)
        )
    return habitat_sim


def build_navmesh_settings(habitat_sim_mod, overrides=None):
    # type: (Any, Optional[Dict[str, Any]]) -> Any
    """Create NavMeshSettings using Habitat defaults plus optional overrides."""
    if hasattr(habitat_sim_mod, "NavMeshSettings"):
        settings = habitat_sim_mod.NavMeshSettings()
    else:
        settings = habitat_sim_mod.nav.NavMeshSettings()
    settings.set_defaults()
    for key, value in (overrides or {}).items():
        if value is None:
            continue
        if not hasattr(settings, key):
            raise ValueError("Unsupported NavMeshSettings attribute: {}".format(key))
        setattr(settings, key, value)
    return settings


def make_headless_navmesh_sim_config(habitat_sim_mod, scene_path):
    # type: (Any, str) -> Any
    """Build a minimal renderer-free SimulatorConfiguration for navmesh baking."""
    sim_cfg = habitat_sim_mod.SimulatorConfiguration()
    sim_cfg.scene_id = scene_path
    if hasattr(sim_cfg, "create_renderer"):
        sim_cfg.create_renderer = False
    if hasattr(sim_cfg, "enable_physics"):
        sim_cfg.enable_physics = False
    agent_cfg = habitat_sim_mod.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = []
    return habitat_sim_mod.Configuration(sim_cfg, [agent_cfg])


def _save_navmesh_atomic(pathfinder, target_path):
    # type: (Any, str) -> Tuple[bool, Optional[str]]
    parent = os.path.dirname(os.path.abspath(target_path))
    stem = os.path.basename(target_path)
    if stem.lower().endswith(".navmesh"):
        stem = stem[:-8]
    tmp_path = os.path.join(parent, ".{}.{}.tmp.navmesh".format(stem, os.getpid()))
    try:
        os.makedirs(parent, exist_ok=True)
        ok = pathfinder.save_nav_mesh(tmp_path)
        if ok is False or not is_valid_navmesh(tmp_path):
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            return False, "save_nav_mesh returned {} for {}".format(ok, target_path)
        os.replace(tmp_path, target_path)
        return True, None
    except Exception as exc:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        return False, str(exc)


def save_navmesh_with_fallback(pathfinder, scene_path, cache_dir=None):
    # type: (Any, str, Optional[str]) -> str
    """Save ``pathfinder`` navmesh next to ``scene_path``, falling back to ``cache_dir``."""
    primary = navmesh_path_for_scene(scene_path)
    ok, primary_err = _save_navmesh_atomic(pathfinder, primary)
    if ok:
        return primary

    if cache_dir:
        fallback = cached_navmesh_path(scene_path, cache_dir)
        logger.warning(
            "Could not write navmesh next to scene (%s: %s); falling back to cache %s",
            primary,
            primary_err,
            fallback,
        )
        ok_fb, fb_err = _save_navmesh_atomic(pathfinder, fallback)
        if ok_fb:
            return fallback
        raise RuntimeError(
            "Failed to save navmesh for {} (primary {}: {}; fallback {}: {})".format(
                scene_path, primary, primary_err, fallback, fb_err
            )
        )

    raise RuntimeError(
        "Failed to save navmesh for {} at {}: {}".format(scene_path, primary, primary_err)
    )


def _compute_navmesh_on_sim(sim, scene_path, habitat_sim_mod, overrides=None):
    # type: (Any, str, Any, Optional[Dict[str, Any]]) -> None
    settings = build_navmesh_settings(habitat_sim_mod, overrides=overrides)
    ok = sim.recompute_navmesh(sim.pathfinder, settings)
    if not ok or not sim.pathfinder.is_loaded:
        raise RuntimeError("Failed to compute navmesh for {}".format(scene_path))


def extract_navmesh_for_scene(
    scene_path,
    cache_dir=None,
    force=False,
    settings_overrides=None,
    habitat_sim_mod=None,
):
    # type: (str, Optional[str], bool, Optional[Dict[str, Any]], Optional[Any]) -> Dict[str, Any]
    """Ensure ``scene_path`` has a saved .navmesh, computing it if missing or ``force=True``."""
    if not os.path.isfile(scene_path):
        raise FileNotFoundError("Scene GLB not found: {}".format(scene_path))

    if cache_dir is None:
        cache_dir = default_navmesh_cache_dir()

    if not force:
        existing = find_existing_navmesh(scene_path, cache_dir=cache_dir)
        if existing:
            return {
                "scene_path": scene_path,
                "navmesh_path": existing,
                "status": "exists",
            }

    hs = habitat_sim_mod if habitat_sim_mod is not None else _require_habitat_sim()
    cfg = make_headless_navmesh_sim_config(hs, scene_path)
    sim = hs.Simulator(cfg)
    try:
        logger.info("Extracting navmesh for %s ...", scene_path)
        _compute_navmesh_on_sim(sim, scene_path, hs, overrides=settings_overrides)
        saved_path = save_navmesh_with_fallback(
            sim.pathfinder, scene_path, cache_dir=cache_dir
        )
        logger.info("Saved navmesh: %s", saved_path)
        return {
            "scene_path": scene_path,
            "navmesh_path": saved_path,
            "status": "extracted",
        }
    finally:
        sim.close()


def ensure_sim_navmesh(
    sim,
    scene_path,
    cache_dir=None,
    settings_overrides=None,
    habitat_sim_mod=None,
):
    # type: (Any, str, Optional[str], Optional[Dict[str, Any]], Optional[Any]) -> Optional[str]
    """Ensure an open ``habitat_sim.Simulator`` has a valid .navmesh on disk and loaded.

    Called from ``VLNCEEnv.__init__`` so direct Python / HTTP ``/reset`` usage
    also checks and extracts missing navmeshes for any scene GLB.
    """
    if cache_dir is None:
        cache_dir = default_navmesh_cache_dir()

    primary = navmesh_path_for_scene(scene_path)
    if is_valid_navmesh(primary):
        if not sim.pathfinder.is_loaded:
            loaded = sim.pathfinder.load_nav_mesh(primary)
            if loaded is False or not sim.pathfinder.is_loaded:
                logger.warning("Existing navmesh failed to load (%s); rebuilding.", primary)
            else:
                return primary
        else:
            return primary
    elif cache_dir:
        fallback = cached_navmesh_path(scene_path, cache_dir)
        if is_valid_navmesh(fallback):
            loaded = sim.pathfinder.load_nav_mesh(fallback)
            if loaded is False or not sim.pathfinder.is_loaded:
                logger.warning("Cached navmesh failed to load (%s); rebuilding.", fallback)
            else:
                logger.info("Loaded cached navmesh: %s", fallback)
                return fallback

    hs = habitat_sim_mod if habitat_sim_mod is not None else _require_habitat_sim()
    logger.info("Navmesh missing for %s; extracting ...", scene_path)
    _compute_navmesh_on_sim(sim, scene_path, hs, overrides=settings_overrides)
    try:
        saved_path = save_navmesh_with_fallback(
            sim.pathfinder, scene_path, cache_dir=cache_dir
        )
        logger.info("Saved navmesh: %s", saved_path)
        return saved_path
    except Exception as exc:
        logger.warning(
            "Computed in-memory navmesh for %s but failed to persist it: %s",
            scene_path,
            exc,
        )
        return None


def collect_scene_paths(
    episodes_jsons=None,
    scenes_dir=DEFAULT_SCENES_DIR,
    scene_paths=None,
    scan_dirs=None,
):
    # type: (Optional[Sequence[str]], str, Optional[Sequence[str]], Optional[Sequence[str]]) -> Tuple[List[str], List[str]]
    """Collect deduplicated GLB paths and missing scene identifiers."""
    seen = set()
    resolved = []  # type: List[str]
    missing = []  # type: List[str]
    missing_seen = set()

    def _add(path):
        # type: (str) -> None
        norm = os.path.abspath(path)
        if norm not in seen:
            seen.add(norm)
            resolved.append(norm)

    def _add_missing(label):
        # type: (str) -> None
        if label not in missing_seen:
            missing_seen.add(label)
            missing.append(label)

    for raw_path in scene_paths or []:
        if os.path.isfile(raw_path):
            _add(raw_path)
        else:
            _add_missing(raw_path)

    for scan_dir in scan_dirs or []:
        if not os.path.isdir(scan_dir):
            _add_missing(scan_dir)
            continue
        for root, _dirs, files in os.walk(scan_dir):
            for name in sorted(files):
                if name.lower().endswith(".glb"):
                    _add(os.path.join(root, name))

    for episodes_json in episodes_jsons or []:
        if not episodes_json:
            continue
        index = load_episodes_index(episodes_json)
        for ep in index.values():
            scene_id = ep.get("scene_id")
            if not scene_id:
                continue
            try:
                path = _resolve_scene_path(str(scene_id), scenes_dir)
            except FileNotFoundError:
                _add_missing(str(scene_id))
                continue
            _add(path)

    return resolved, missing


def ensure_navmeshes_for_episodes(
    episodes_jsons=None,
    scenes_dir=DEFAULT_SCENES_DIR,
    scene_paths=None,
    scan_dirs=None,
    cache_dir=None,
    force=False,
    check_only=False,
    skip_missing=True,
    settings_overrides=None,
    habitat_sim_mod=None,
):
    # type: (Optional[Sequence[str]], str, Optional[Sequence[str]], Optional[Sequence[str]], Optional[str], bool, bool, bool, Optional[Dict[str, Any]], Optional[Any]) -> Dict[str, Any]
    """Check and optionally extract navmeshes for all resolved scenes."""
    if episodes_jsons is None and not scene_paths and not scan_dirs:
        episodes_jsons = [DEFAULT_EPISODES_JSON]
    if cache_dir is None:
        cache_dir = default_navmesh_cache_dir()

    resolved, missing_scenes = collect_scene_paths(
        episodes_jsons=episodes_jsons,
        scenes_dir=scenes_dir,
        scene_paths=scene_paths,
        scan_dirs=scan_dirs,
    )
    if missing_scenes and not skip_missing:
        raise FileNotFoundError(
            "Missing scene GLB(s): {}".format(", ".join(missing_scenes))
        )

    existing = []  # type: List[str]
    extracted = []  # type: List[str]
    missing_navmesh = []  # type: List[str]

    for scene_path in resolved:
        found = None if force else find_existing_navmesh(scene_path, cache_dir=cache_dir)
        if found:
            existing.append(found)
            continue
        if check_only:
            missing_navmesh.append(scene_path)
            continue
        res = extract_navmesh_for_scene(
            scene_path,
            cache_dir=cache_dir,
            force=force,
            settings_overrides=settings_overrides,
            habitat_sim_mod=habitat_sim_mod,
        )
        if res["status"] == "extracted":
            extracted.append(res["navmesh_path"])
        else:
            existing.append(res["navmesh_path"])

    return {
        "scenes": resolved,
        "existing": existing,
        "extracted": extracted,
        "missing_navmesh": missing_navmesh,
        "missing_scenes": missing_scenes,
    }
