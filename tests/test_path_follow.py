"""Unit tests for GVD graph planning and path_follow discretization."""

from __future__ import annotations

import math

import numpy as np

from tools.map.astar import plan_astar_path_cells, plan_astar_path_world
from tools.map.gvd_graph import build_gvd_graph, plan_gvd_path_cells, plan_gvd_path_world
from tools.map.types import FREE, OCCUPIED, UNKNOWN, OccupancyGrid, PoseXZYaw
from tools.path_follow import PathFollower


def _corridor_occ() -> OccupancyGrid:
    # Wide corridor so 0.5 m GVD inflation still leaves a medial axis.
    # resolution=0.05 → 0.5 m = 10 cells; free band height > 20 cells.
    n = 80
    grid = np.full((n, n), UNKNOWN, dtype=np.int8)
    log_odds = np.zeros((n, n), dtype=np.float32)
    # Horizontal free band ~1.5 m tall.
    grid[25:55, 5:75] = FREE
    grid[24, 5:75] = OCCUPIED
    grid[55, 5:75] = OCCUPIED
    return OccupancyGrid(
        grid=grid,
        log_odds=log_odds,
        origin_x=-2.0,
        origin_z=-2.0,
        resolution=0.05,
    )


def test_gvd_graph_plans_along_corridor() -> None:
    occ = _corridor_occ()
    graph = build_gvd_graph(occ, inflate_m=0.5)
    assert len(graph.nodes) > 0
    path = plan_gvd_path_cells(
        occ,
        start_gz=40,
        start_gx=8,
        goal_gz=40,
        goal_gx=70,
        inflate_m=0.5,
    )
    assert len(path) >= 2
    assert path[0][1] <= path[-1][1]


def test_plan_gvd_path_world_and_path_follow_actions() -> None:
    occ = _corridor_occ()
    pose = PoseXZYaw(x=-1.5, y=0.0, z=0.05, yaw_deg=0.0)
    goal_x, goal_z = occ.grid_to_world(70, 40)
    waypoints = plan_gvd_path_world(occ, pose, goal_x, goal_z, inflate_m=0.5)
    assert len(waypoints) >= 1

    follower = PathFollower()
    actions = follower.path_to_actions(pose, waypoints, max_actions=400)
    assert actions
    assert set(actions) <= {"MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT"}
    assert "MOVE_FORWARD" in actions


def test_plan_astar_path_world_and_path_follow_actions() -> None:
    occ = _corridor_occ()
    pose = PoseXZYaw(x=-1.5, y=0.0, z=0.05, yaw_deg=0.0)
    goal_x, goal_z = occ.grid_to_world(70, 40)
    waypoints = plan_astar_path_world(
        occ, pose, goal_x, goal_z, robot_radius_m=0.30
    )
    assert len(waypoints) >= 1

    follower = PathFollower()
    actions = follower.path_to_actions(pose, waypoints, max_actions=400)
    assert actions
    assert set(actions) <= {"MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT"}
    assert "MOVE_FORWARD" in actions


def test_plan_astar_can_cross_occupied_with_higher_cost() -> None:
    """Soft A* may cross OCCUPIED; prefers FREE detour when available."""
    n = 80
    grid = np.full((n, n), UNKNOWN, dtype=np.int8)
    log_odds = np.zeros((n, n), dtype=np.float32)
    # Left room
    grid[20:50, 5:30] = FREE
    # Right room
    grid[20:50, 50:75] = FREE
    # Thick occupied wall between rooms (no free corridor)
    grid[:, 35:45] = OCCUPIED
    occ = OccupancyGrid(
        grid=grid,
        log_odds=log_odds,
        origin_x=-2.0,
        origin_z=-2.0,
        resolution=0.05,
    )
    sx, sz = occ.grid_to_world(15, 35)
    gx, gz = occ.grid_to_world(60, 35)
    pose = PoseXZYaw(x=sx, y=0.0, z=sz, yaw_deg=0.0)

    # Legacy GVD still reports disconnected.
    gvd_wp = plan_gvd_path_world(occ, pose, gx, gz, inflate_m=0.15)
    assert gvd_wp == []

    soft = plan_astar_path_world(
        occ,
        pose,
        gx,
        gz,
        robot_radius_m=0.30,
        free_cost=1.0,
        unknown_cost=5.0,
        occupied_cost=20.0,
    )
    assert len(soft) >= 1

    # With a free bypass above the wall, path should avoid the thick OCC band.
    grid2 = grid.copy()
    grid2[5:15, 5:75] = FREE
    occ2 = OccupancyGrid(
        grid=grid2,
        log_odds=log_odds,
        origin_x=-2.0,
        origin_z=-2.0,
        resolution=0.05,
    )
    cells = plan_astar_path_cells(
        occ2,
        start_gz=35,
        start_gx=15,
        goal_gz=35,
        goal_gx=60,
        robot_radius_m=0.10,
        occupied_cost=50.0,
        simplify=False,
    )
    assert cells
    wall_hits = sum(1 for gz, gx in cells if 35 <= gx <= 44 and 20 <= gz <= 49)
    assert wall_hits == 0, f"expected free bypass, wall hits={wall_hits}"


def test_plan_gvd_path_world_disconnected_returns_empty() -> None:
    """Two free rooms separated by occupied → GVD has no silent straight-line path."""
    n = 80
    grid = np.full((n, n), UNKNOWN, dtype=np.int8)
    log_odds = np.zeros((n, n), dtype=np.float32)
    # Left room
    grid[20:50, 5:30] = FREE
    grid[19, 5:30] = OCCUPIED
    grid[50, 5:30] = OCCUPIED
    grid[20:50, 4] = OCCUPIED
    grid[20:50, 30] = OCCUPIED
    # Right room (disconnected)
    grid[20:50, 50:75] = FREE
    grid[19, 50:75] = OCCUPIED
    grid[50, 50:75] = OCCUPIED
    grid[20:50, 49] = OCCUPIED
    grid[20:50, 75] = OCCUPIED
    # Thick occupied wall between rooms
    grid[:, 35:45] = OCCUPIED
    occ = OccupancyGrid(
        grid=grid,
        log_odds=log_odds,
        origin_x=-2.0,
        origin_z=-2.0,
        resolution=0.05,
    )
    sx, sz = occ.grid_to_world(15, 35)
    gx, gz = occ.grid_to_world(60, 35)
    pose = PoseXZYaw(x=sx, y=0.0, z=sz, yaw_deg=0.0)
    waypoints = plan_gvd_path_world(occ, pose, gx, gz, inflate_m=0.15)
    assert waypoints == [], f"expected unreachable, got {waypoints}"
    # Legacy opt-in still allows direct fallback.
    direct = plan_gvd_path_world(
        occ, pose, gx, gz, inflate_m=0.15, allow_direct_fallback=True
    )
    assert direct == [(gx, gz)]


def test_path_follow_next_action_reaches_goal() -> None:
    follower = PathFollower()
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)
    # Goal ahead (-Z): yaw=0 already faces it.
    follower.set_path([(0.0, -1.0)])
    actions = []
    sim = pose
    for _ in range(20):
        act = follower.next_action(sim)
        if act is None:
            break
        actions.append(act)
        sim = follower._simulate(sim, act)
    assert follower.state.done
    assert actions
    assert actions[0] == "MOVE_FORWARD"
    assert sim.z < -0.5


def test_path_follow_motion_matches_startframe_yaw() -> None:
    """Habitat/StartFrame: yaw=+90 faces -X; MOVE_FORWARD must go -X."""
    follower = PathFollower()
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=90.0)
    nxt = follower._simulate(pose, "MOVE_FORWARD")
    assert nxt.x < -0.2
    assert abs(nxt.z) < 1e-6

    # Target at +X → target yaw -90, turn right then move +X.
    follower.set_path([(1.0, 0.0)])
    sim = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)
    for _ in range(20):
        act = follower.next_action(sim)
        if act is None:
            break
        sim = follower._simulate(sim, act)
    assert follower.state.done
    assert sim.x > 0.5


def test_near_first_waypoint_does_not_instant_finish() -> None:
    follower = PathFollower()
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)
    # First node underfoot, goal still far.
    follower.set_path([(0.05, -0.05), (0.0, -2.0)])
    act = follower.next_action(pose)
    assert act is not None
    assert follower.state.done is False


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def step(self, actions: list[str]) -> dict:
        self.calls.append(list(actions))
        return {
            "done": False,
            "actions_executed": list(actions),
            "position": [0.0, 0.0, 0.0],
            "rotation": [0.0, 0.0, 0.0, 1.0],
        }


def test_path_follower_follow_executes_steps() -> None:
    client = _FakeClient()
    follower = PathFollower(client=client)  # type: ignore[arg-type]
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)
    sim = {"pose": pose}

    def get_pose() -> PoseXZYaw:
        return sim["pose"]

    def on_step(info: dict) -> None:
        act = info["step"]["action"]
        sim["pose"] = follower._simulate(sim["pose"], act)

    result = follower.follow(
        get_pose=get_pose,
        waypoints=[(0.0, -0.5)],
        on_step=on_step,
    )
    assert result["stopped_reason"] == "reached"
    assert result["path_done"] is True
    assert result["num_actions"] >= 1
    assert client.calls
    assert all(len(c) == 1 for c in client.calls)
    assert result["dist_to_goal_m"] is not None
    assert result["dist_to_goal_m"] <= follower.config.goal_reach_m + 1e-6


def test_follow_detects_stuck_forward() -> None:
    client = _FakeClient()
    follower = PathFollower(client=client)  # type: ignore[arg-type]
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)

    # Pose never updates → forward makes no progress.
    result = follower.follow(
        get_pose=lambda: pose,
        waypoints=[(0.0, -2.0)],
        on_step=None,
        stop_on_block=True,
    )
    assert result["stopped_reason"] == "forward_blocked"
    assert result["num_actions"] >= follower.config.stuck_forward_steps


def test_gvd_preset_disables_lookahead_vln_enables() -> None:
    from tools.path_follow import PathFollowConfig

    assert PathFollowConfig.for_gvd().lookahead_m == 0.0
    assert PathFollowConfig.for_vln().lookahead_m == 1.25
    follower = PathFollower(config=PathFollowConfig.for_gvd())
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)
    follower.set_path([(1.0, 0.0), (1.0, -2.0)])
    assert follower.next_action(pose) == "TURN_RIGHT"


def test_lookahead_follows_polyline_when_enabled() -> None:
    """When enabled, arc-length lookahead stays on the corridor."""
    from tools.path_follow import PathFollowConfig

    follower = PathFollower(config=PathFollowConfig.for_vln())
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)
    wps = [(0.05 if i % 2 == 0 else -0.05, -0.15 * i) for i in range(1, 8)]
    wps.append((0.0, -3.0))
    follower.set_path(wps)
    aim = follower._lookahead_target(pose, 0)  # noqa: SLF001
    assert aim[1] < -0.5
    assert abs(aim[0]) < 0.2


def test_follow_aborts_turn_only_spin() -> None:
    client = _FakeClient()
    follower = PathFollower(client=client)  # type: ignore[arg-type]
    follower.config.max_turn_only_steps = 8
    follower.config.max_no_progress_steps = 1000  # isolate turn-only detector
    # Goal is to the side; pose never updates → only turns, never progresses.
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)
    result = follower.follow(
        get_pose=lambda: pose,
        waypoints=[(2.0, 0.0)],
        on_step=None,
        stop_on_block=True,
        max_actions=100,
    )
    assert result["stopped_reason"] == "turn_stuck"
    assert result["num_actions"] == 8


def test_follow_aborts_no_progress_oscillation() -> None:
    client = _FakeClient()
    follower = PathFollower(client=client)  # type: ignore[arg-type]
    follower.config.max_no_progress_steps = 6
    follower.config.max_turn_only_steps = 1000
    follower.config.stuck_forward_steps = 1000
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)
    result = follower.follow(
        get_pose=lambda: pose,
        waypoints=[(0.0, -2.0)],
        on_step=None,
        stop_on_block=True,
        max_actions=50,
    )
    assert result["stopped_reason"] == "no_progress"
    assert result["num_actions"] >= 6
    assert result["num_actions"] <= 8


def test_follow_caps_orient_turns() -> None:
    client = _FakeClient()
    follower = PathFollower(client=client)  # type: ignore[arg-type]
    follower.config.max_orient_turns = 5
    pose = PoseXZYaw(x=0.0, y=0.0, z=0.0, yaw_deg=0.0)
    sim = {"pose": pose}

    def get_pose() -> PoseXZYaw:
        return sim["pose"]

    def on_step(info: dict) -> None:
        # Advance along path, but never update yaw during orient (stuck heading).
        act = info["step"]["action"]
        phase = info["step"].get("phase")
        if phase == "path":
            sim["pose"] = follower._simulate(sim["pose"], act)
        # orient: leave yaw unchanged so alignment never converges

    result = follower.follow(
        get_pose=get_pose,
        waypoints=[(0.0, -0.3)],
        goal_yaw_deg=170.0,
        on_step=on_step,
        max_actions=100,
    )
    assert result["stopped_reason"] == "reached_oriented"
    orient = [h for h in result["history"] if h.get("phase") == "orient"]
    assert len(orient) == 5
