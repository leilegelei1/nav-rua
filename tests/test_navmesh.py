"""Tests for R2R/VLN-CE navmesh discovery, extraction, fallback caching, and CLI."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts import ensure_navmesh as ensure_navmesh_cli
from vlnce.navmesh import (
    cached_navmesh_path,
    collect_scene_paths,
    ensure_navmeshes_for_episodes,
    ensure_sim_navmesh,
    extract_navmesh_for_scene,
    find_existing_navmesh,
    navmesh_path_for_scene,
)


class _FakeNavMeshSettings:
    def __init__(self):
        self.defaults_called = False
        self.agent_height = None
        self.agent_radius = None
        self.cell_size = None

    def set_defaults(self):
        self.defaults_called = True
        self.agent_height = 1.5
        self.agent_radius = 0.1
        self.cell_size = 0.05


class _FakePathfinder:
    def __init__(self, loaded=False, load_ok=True, fail_save_dirs=()):
        self.is_loaded = loaded
        self.load_ok = load_ok
        self.fail_save_dirs = tuple(str(Path(d).resolve()) for d in fail_save_dirs)
        self.loaded_paths = []
        self.saved_paths = []

    def load_nav_mesh(self, path):
        self.loaded_paths.append(path)
        if self.load_ok and Path(path).is_file():
            self.is_loaded = True
            return True
        return False

    def save_nav_mesh(self, path):
        target = Path(path).resolve()
        self.saved_paths.append(str(target))
        if any(str(target).startswith(d) for d in self.fail_save_dirs):
            raise PermissionError("read-only directory: {}".format(target.parent))
        target.write_bytes(b"NAVMESH_DATA")
        return True


class _FakeSim:
    def __init__(self, cfg, pathfinder=None, recompute_ok=True):
        self.cfg = cfg
        self.pathfinder = pathfinder if pathfinder is not None else _FakePathfinder()
        self.recompute_ok = recompute_ok
        self.recompute_calls = []
        self.closed = False

    def recompute_navmesh(self, pathfinder, settings):
        self.recompute_calls.append(settings)
        if self.recompute_ok:
            pathfinder.is_loaded = True
            return True
        return False

    def close(self):
        self.closed = True


def _make_fake_habitat_sim(sims_out, pathfinder_factory=None):
    class _SimConfig:
        def __init__(self):
            self.scene_id = None
            self.create_renderer = True
            self.enable_physics = True

    class _AgentConfig:
        def __init__(self):
            self.sensor_specifications = ["default"]

    def _sim_factory(cfg):
        pf = pathfinder_factory() if pathfinder_factory else _FakePathfinder()
        sim = _FakeSim(cfg, pathfinder=pf)
        sims_out.append(sim)
        return sim

    return SimpleNamespace(
        NavMeshSettings=_FakeNavMeshSettings,
        SimulatorConfiguration=_SimConfig,
        Configuration=lambda sim_cfg, agents: SimpleNamespace(
            sim_cfg=sim_cfg, agents=agents
        ),
        agent=SimpleNamespace(AgentConfiguration=_AgentConfig),
        Simulator=_sim_factory,
    )


class NavMeshTests(unittest.TestCase):
    def test_navmesh_path_and_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene_dir = Path(tmp) / "mp3d" / "scanA"
            cache_dir = Path(tmp) / "cache"
            scene_dir.mkdir(parents=True)
            cache_dir.mkdir(parents=True)
            glb = scene_dir / "scanA.glb"
            glb.write_bytes(b"GLB")

            sibling = Path(navmesh_path_for_scene(str(glb)))
            self.assertEqual(sibling, scene_dir / "scanA.navmesh")
            self.assertIsNone(find_existing_navmesh(str(glb), cache_dir=str(cache_dir)))

            # Empty sibling file should be ignored
            sibling.write_bytes(b"")
            self.assertIsNone(find_existing_navmesh(str(glb), cache_dir=str(cache_dir)))

            # Valid fallback cache should be picked up
            cached = Path(cached_navmesh_path(str(glb), str(cache_dir)))
            cached.write_bytes(b"cached")
            self.assertEqual(
                find_existing_navmesh(str(glb), cache_dir=str(cache_dir)),
                str(cached),
            )

            # Valid sibling takes priority over fallback cache
            sibling.write_bytes(b"primary")
            self.assertEqual(
                find_existing_navmesh(str(glb), cache_dir=str(cache_dir)),
                str(sibling),
            )

    def test_collect_scene_paths_dedups_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            scenes_dir = Path(tmp) / "MatterPort3D"
            scan_a = scenes_dir / "mp3d" / "scanA"
            scan_a.mkdir(parents=True)
            glb_a = scan_a / "scanA.glb"
            glb_a.write_bytes(b"GLB")

            episodes_json = Path(tmp) / "episodes.json"
            episodes_json.write_text(
                json.dumps(
                    {
                        "episodes": [
                            {"episode_id": "1", "scene_id": "mp3d/scanA/scanA.glb"},
                            {"episode_id": "2", "scene_id": "mp3d/scanA/scanA.glb"},
                            {"episode_id": "3", "scene_id": "mp3d/missing/missing.glb"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            resolved, missing = collect_scene_paths(
                episodes_jsons=[str(episodes_json)],
                scenes_dir=str(scenes_dir),
            )
            self.assertEqual(resolved, [os.path.abspath(str(glb_a))])
            self.assertEqual(missing, ["mp3d/missing/missing.glb"])

    def test_extract_navmesh_creates_skips_and_forces(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene_dir = Path(tmp) / "mp3d" / "scanA"
            cache_dir = Path(tmp) / "cache"
            scene_dir.mkdir(parents=True)
            glb = scene_dir / "scanA.glb"
            glb.write_bytes(b"GLB")

            sims = []
            hs = _make_fake_habitat_sim(sims)

            res1 = extract_navmesh_for_scene(
                str(glb),
                cache_dir=str(cache_dir),
                settings_overrides={"agent_height": 0.88, "agent_radius": 0.18},
                habitat_sim_mod=hs,
            )
            expected = scene_dir / "scanA.navmesh"
            self.assertEqual(res1["status"], "extracted")
            self.assertEqual(res1["navmesh_path"], str(expected))
            self.assertTrue(expected.is_file())
            self.assertEqual(len(sims), 1)
            self.assertFalse(sims[0].cfg.sim_cfg.create_renderer)
            self.assertEqual(sims[0].cfg.agents[0].sensor_specifications, [])
            self.assertTrue(sims[0].closed)
            self.assertEqual(sims[0].recompute_calls[0].agent_height, 0.88)
            self.assertEqual(sims[0].recompute_calls[0].agent_radius, 0.18)

            # Second call skips when navmesh already exists
            res2 = extract_navmesh_for_scene(
                str(glb), cache_dir=str(cache_dir), habitat_sim_mod=hs
            )
            self.assertEqual(res2["status"], "exists")
            self.assertEqual(len(sims), 1)

            # Force rebuild runs simulator again
            res3 = extract_navmesh_for_scene(
                str(glb), cache_dir=str(cache_dir), force=True, habitat_sim_mod=hs
            )
            self.assertEqual(res3["status"], "extracted")
            self.assertEqual(len(sims), 2)

    def test_extract_navmesh_falls_back_to_cache_when_readonly(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene_dir = Path(tmp) / "mp3d" / "scanRO"
            cache_dir = Path(tmp) / "cache"
            scene_dir.mkdir(parents=True)
            glb = scene_dir / "scanRO.glb"
            glb.write_bytes(b"GLB")

            sims = []
            hs = _make_fake_habitat_sim(
                sims,
                pathfinder_factory=lambda: _FakePathfinder(fail_save_dirs=[scene_dir]),
            )
            res = extract_navmesh_for_scene(
                str(glb), cache_dir=str(cache_dir), habitat_sim_mod=hs
            )
            expected_cache = cache_dir / "scanRO.navmesh"
            self.assertEqual(res["status"], "extracted")
            self.assertEqual(res["navmesh_path"], str(expected_cache))
            self.assertTrue(expected_cache.is_file())
            self.assertFalse((scene_dir / "scanRO.navmesh").exists())

    def test_ensure_sim_navmesh_loads_or_rebuilds(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene_dir = Path(tmp) / "mp3d" / "scanA"
            cache_dir = Path(tmp) / "cache"
            scene_dir.mkdir(parents=True)
            cache_dir.mkdir(parents=True)
            glb = scene_dir / "scanA.glb"
            glb.write_bytes(b"GLB")
            hs = _make_fake_habitat_sim([])

            # Missing both sibling and cache -> recompute and save
            sim1 = _FakeSim(None, pathfinder=_FakePathfinder(loaded=False))
            saved = ensure_sim_navmesh(
                sim1, str(glb), cache_dir=str(cache_dir), habitat_sim_mod=hs
            )
            self.assertEqual(saved, str(scene_dir / "scanA.navmesh"))
            self.assertEqual(len(sim1.recompute_calls), 1)
            self.assertTrue(Path(saved).is_file())

            # Existing sibling with unloaded pathfinder -> loads without recompute
            sim2 = _FakeSim(None, pathfinder=_FakePathfinder(loaded=False))
            loaded = ensure_sim_navmesh(
                sim2, str(glb), cache_dir=str(cache_dir), habitat_sim_mod=hs
            )
            self.assertEqual(loaded, saved)
            self.assertEqual(len(sim2.recompute_calls), 0)
            self.assertEqual(sim2.pathfinder.loaded_paths, [saved])

            # Corrupted sibling fails to load -> rebuilds
            sim3 = _FakeSim(None, pathfinder=_FakePathfinder(loaded=False, load_ok=False))
            rebuilt = ensure_sim_navmesh(
                sim3, str(glb), cache_dir=str(cache_dir), habitat_sim_mod=hs
            )
            self.assertEqual(rebuilt, saved)
            self.assertEqual(len(sim3.recompute_calls), 1)

            # Only cached navmesh exists -> loads from cache
            Path(saved).unlink()
            cached = cache_dir / "scanA.navmesh"
            cached.write_bytes(b"CACHED")
            sim4 = _FakeSim(None, pathfinder=_FakePathfinder(loaded=False))
            from_cache = ensure_sim_navmesh(
                sim4, str(glb), cache_dir=str(cache_dir), habitat_sim_mod=hs
            )
            self.assertEqual(from_cache, str(cached))
            self.assertEqual(sim4.pathfinder.loaded_paths, [str(cached)])
            self.assertEqual(len(sim4.recompute_calls), 0)

    def test_cli_check_only_and_ensure_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            scenes_dir = Path(tmp) / "MatterPort3D"
            cache_dir = Path(tmp) / "cache"
            scan_dir = scenes_dir / "mp3d" / "scanB"
            scan_dir.mkdir(parents=True)
            glb = scan_dir / "scanB.glb"
            glb.write_bytes(b"GLB")
            episodes_json = Path(tmp) / "episodes.json"
            episodes_json.write_text(
                json.dumps(
                    {
                        "episodes": [
                            {"episode_id": "10", "scene_id": "mp3d/scanB/scanB.glb"}
                        ]
                    }
                ),
                encoding="utf-8",
            )

            rc_missing = ensure_navmesh_cli.main(
                [
                    "--episodes-json",
                    str(episodes_json),
                    "--scenes-dir",
                    str(scenes_dir),
                    "--cache-dir",
                    str(cache_dir),
                    "--check-only",
                ]
            )
            self.assertEqual(rc_missing, 1)

            # Populate via ensure_navmeshes_for_episodes with fake habitat_sim
            hs = _make_fake_habitat_sim([])
            batch_res = ensure_navmeshes_for_episodes(
                episodes_jsons=[str(episodes_json)],
                scenes_dir=str(scenes_dir),
                cache_dir=str(cache_dir),
                habitat_sim_mod=hs,
            )
            self.assertEqual(len(batch_res["extracted"]), 1)

            rc_ok = ensure_navmesh_cli.main(
                [
                    "--episodes-json",
                    str(episodes_json),
                    "--scenes-dir",
                    str(scenes_dir),
                    "--cache-dir",
                    str(cache_dir),
                    "--check-only",
                ]
            )
            self.assertEqual(rc_ok, 0)


if __name__ == "__main__":
    unittest.main()
