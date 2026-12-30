"""Discretize a continuous (x,z) path into VLNCE actions and execute them."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from tools.map.timing import TimingStats
from tools.map.types import PoseXZYaw

try:
    from mcp_vlnce.client import VlnceClient
except ImportError:  # pragma: no cover
    from mcps.mcp_vlnce.client import VlnceClient  # type: ignore


PoseProvider = Callable[[], PoseXZYaw]
StepCallback = Callable[[dict[str, Any]], None]


@dataclass
class PathFollowConfig:
    forward_m: float = 0.25
    turn_deg: float = 15.0
    yaw_tolerance_deg: float = 12.0
    waypoint_reach_m: float = 0.35
    goal_reach_m: float = 0.40
    # 0 = aim at current waypoint only (stable for GVD). >0 = pure-pursuit
    # distance along the remaining polyline (useful on smoother VLN/A* paths).
    lookahead_m: float = 0.0
    # Stop if this many consecutive MOVE_FORWARD make almost no progress.
    stuck_forward_steps: int = 3
    stuck_move_eps_m: float = 0.05
    # Abort path phase if we only turn this many times with no MOVE_FORWARD.
    max_turn_only_steps: int = 24
    # Abort if this many steps make almost no progress toward the goal
    # (covers TURN/MOVE oscillation that resets the other counters).
    max_no_progress_steps: int = 20
    no_progress_eps_m: float = 0.08
    # Cap in-place yaw alignment after arrival (12 × 15° = 180°).
    max_orient_turns: int = 12

    @classmethod
    def for_gvd(cls) -> "PathFollowConfig":
        """Explore / frontier follow on zigzag GVD skeletons."""
        return cls(lookahead_m=0.0)

    @classmethod
    def for_vln(cls) -> "PathFollowConfig":
        """VLN / image-nav follow on smoother A* polylines."""
        return cls(lookahead_m=0.80, yaw_tolerance_deg=9.0)


@dataclass
class PathFollowState:
    waypoints: list[tuple[float, float]] = field(default_factory=list)
    index: int = 0
    done: bool = False
    last_action: str | None = None

    def remaining(self) -> list[tuple[float, float]]:
        if self.done or self.index >= len(self.waypoints):
            return []
        return self.waypoints[self.index :]

    @property
    def goal(self) -> tuple[float, float] | None:
        if not self.waypoints:
            return None
        return self.waypoints[-1]


class PathFollower:
    """Convert geometric path → discrete VLNCE actions and execute them."""

    def __init__(
        self,
        client: VlnceClient | None = None,
        config: PathFollowConfig | None = None,
    ) -> None:
        self.client = client
        self.config = config or PathFollowConfig()
        self.state = PathFollowState()
        self.timing = TimingStats()

    def set_path(self, waypoints: Sequence[tuple[float, float]]) -> PathFollowState:
        cleaned: list[tuple[float, float]] = []
        for x, z in waypoints:
            if cleaned:
                px, pz = cleaned[-1]
                if math.hypot(x - px, z - pz) < 1e-3:
                    continue
            cleaned.append((float(x), float(z)))
        self.state = PathFollowState(waypoints=cleaned, index=0, done=len(cleaned) == 0)
        return self.state

    def clear(self) -> None:
        self.state = PathFollowState(done=True)

    @staticmethod
    def _yaw_err_deg(pose: PoseXZYaw, tx: float, tz: float) -> tuple[float, float]:
        """Heading error using StartFrame/Habitat convention.

        Forward at yaw θ is ``(-sin θ, -cos θ)`` in ``(x, z)``.
        """
        dx = tx - pose.x
        dz = tz - pose.z
        dist = math.hypot(dx, dz)
        if dist < 1e-6:
            return 0.0, 0.0
        # Align forward=(-sin,-cos) with (dx,dz) → yaw = atan2(-dx, -dz).
        target_yaw = math.degrees(math.atan2(-dx, -dz))
        delta = (target_yaw - pose.yaw_deg + 180.0) % 360.0 - 180.0
        return delta, dist

    @staticmethod
    def dist_to(pose: PoseXZYaw, xz: tuple[float, float]) -> float:
        return math.hypot(xz[0] - pose.x, xz[1] - pose.z)

    def remaining_path_len(self, pose: PoseXZYaw) -> float | None:
        """Approx. remaining polyline length from ``pose`` (respects A* detours)."""
        wps = self.state.waypoints
        if self.state.done or not wps:
            return None
        idx = min(self.state.index, len(wps) - 1)
        total = math.hypot(wps[idx][0] - pose.x, wps[idx][1] - pose.z)
        for j in range(idx, len(wps) - 1):
            total += math.hypot(
                wps[j + 1][0] - wps[j][0], wps[j + 1][1] - wps[j][1]
            )
        return total

    def next_action(self, pose: PoseXZYaw) -> str | None:
        """Return one discrete action toward the current waypoint, or None if done."""
        st = self.state
        cfg = self.config
        if st.done or not st.waypoints:
            st.done = True
            st.last_action = None
            return None

        # Advance through intermediate waypoints only. The final goal uses a
        # stricter radius and is checked separately so we don't declare success
        # just because the path's first GVD node is already underfoot.
        while st.index < len(st.waypoints) - 1:
            tx, tz = st.waypoints[st.index]
            dist = math.hypot(tx - pose.x, tz - pose.z)
            if dist <= cfg.waypoint_reach_m:
                st.index += 1
                continue
            break

        if st.index >= len(st.waypoints):
            st.done = True
            st.last_action = None
            return None

        tx, tz = st.waypoints[st.index]
        is_last = st.index >= len(st.waypoints) - 1
        dist = math.hypot(tx - pose.x, tz - pose.z)
        if is_last and dist <= cfg.goal_reach_m:
            st.index = len(st.waypoints)
            st.done = True
            st.last_action = None
            return None

        # Default: aim at the current waypoint. Optional polyline lookahead.
        if cfg.lookahead_m > 1e-6:
            aim_x, aim_z = self._lookahead_target(pose, st.index)
        else:
            aim_x, aim_z = tx, tz
        yaw_err, _ = self._yaw_err_deg(pose, aim_x, aim_z)
        if abs(yaw_err) >= cfg.yaw_tolerance_deg:
            action = "TURN_LEFT" if yaw_err > 0 else "TURN_RIGHT"
        else:
            action = "MOVE_FORWARD"
        st.last_action = action
        return action

    def _lookahead_target(
        self, pose: PoseXZYaw, index: int
    ) -> tuple[float, float]:
        """Waypoint about ``lookahead_m`` ahead along the remaining polyline."""
        wps = self.state.waypoints
        cfg = self.config
        if not wps:
            return pose.x, pose.z
        if index >= len(wps) - 1 or cfg.lookahead_m <= 1e-6:
            return wps[min(index, len(wps) - 1)]
        # Start arc length from the robot to the current waypoint, then along edges.
        traveled = math.hypot(wps[index][0] - pose.x, wps[index][1] - pose.z)
        aim = index
        if traveled >= cfg.lookahead_m:
            return wps[aim]
        for j in range(index, len(wps) - 1):
            edge = math.hypot(
                wps[j + 1][0] - wps[j][0],
                wps[j + 1][1] - wps[j][1],
            )
            if traveled + edge >= cfg.lookahead_m:
                remain = cfg.lookahead_m - traveled
                if edge <= 1e-9:
                    return wps[j + 1]
                t = remain / edge
                return (
                    wps[j][0] + t * (wps[j + 1][0] - wps[j][0]),
                    wps[j][1] + t * (wps[j + 1][1] - wps[j][1]),
                )
            traveled += edge
            aim = j + 1
        return wps[aim]

    def path_to_actions(
        self,
        pose: PoseXZYaw,
        waypoints: Sequence[tuple[float, float]],
        *,
        max_actions: int = 500,
    ) -> list[str]:
        """Open-loop discretize a path from a starting pose (no env feedback)."""
        self.set_path(waypoints)
        sim = PoseXZYaw(x=pose.x, y=pose.y, z=pose.z, yaw_deg=pose.yaw_deg)
        actions: list[str] = []
        for _ in range(max_actions):
            act = self.next_action(sim)
            if act is None:
                break
            actions.append(act)
            sim = self._simulate(sim, act)
        return actions

    def _simulate(self, pose: PoseXZYaw, action: str) -> PoseXZYaw:
        """Simulate one action under StartFrame/Habitat yaw convention."""
        cfg = self.config
        yaw = pose.yaw_deg
        x, y, z = pose.x, pose.y, pose.z
        if action == "TURN_LEFT":
            yaw = yaw + cfg.turn_deg
        elif action == "TURN_RIGHT":
            yaw = yaw - cfg.turn_deg
        elif action == "MOVE_FORWARD":
            rad = math.radians(yaw)
            # Forward = (-sin yaw, -cos yaw) in (x, z).
            x = x - math.sin(rad) * cfg.forward_m
            z = z - math.cos(rad) * cfg.forward_m
        yaw = (yaw + 180.0) % 360.0 - 180.0
        return PoseXZYaw(x=x, y=y, z=z, yaw_deg=yaw)

    def _yaw_align_action(self, pose: PoseXZYaw, goal_yaw_deg: float) -> str | None:
        delta = (goal_yaw_deg - pose.yaw_deg + 180.0) % 360.0 - 180.0
        if abs(delta) < self.config.yaw_tolerance_deg:
            return None
        return "TURN_LEFT" if delta > 0 else "TURN_RIGHT"

    def follow(
        self,
        *,
        get_pose: PoseProvider,
        waypoints: Sequence[tuple[float, float]] | None = None,
        goal_yaw_deg: float | None = None,
        on_step: StepCallback | None = None,
        stop_on_block: bool = True,
        step_pause_s: float = 0.0,
        max_actions: int = 500,
    ) -> dict[str, Any]:
        """
        Closed-loop path follow: execute VLNCE actions until path done.

        After reaching the final waypoint, optionally rotate in place to
        ``goal_yaw_deg`` (max-gain frontier heading).
        """
        if self.client is None:
            raise RuntimeError("PathFollower.client is required for follow()")
        if waypoints is not None:
            self.set_path(waypoints)
        budget = max(1, int(max_actions))

        history: list[dict[str, Any]] = []
        stopped = "reached"
        i = 0
        stuck_forwards = 0
        turn_only = 0
        no_progress = 0
        best_remaining_len: float | None = None
        t_follow0 = time.perf_counter()
        step_ms: list[float] = []

        def _one_step(phase: str, action: str, pose: PoseXZYaw) -> dict[str, Any]:
            t_step0 = time.perf_counter()
            t_rpc0 = time.perf_counter()
            payload = self.client.step(actions=[action])
            rpc_s = time.perf_counter() - t_rpc0
            self.timing.add("vlnce_step_rpc", rpc_s)

            entry = {
                "i": i,
                "action": action,
                "waypoint_index": self.state.index,
                "pose_before": pose.as_dict(),
                "done_env": bool(payload.get("done")),
                "early_stop_reason": payload.get("early_stop_reason"),
                "phase": phase,
                "rpc_ms": rpc_s * 1000.0,
            }
            t_cb0 = time.perf_counter()
            if on_step is not None:
                on_step({"step": entry, "payload": payload, "state": self.state})
            cb_s = time.perf_counter() - t_cb0
            self.timing.add("follow_on_step_cb", cb_s)
            entry["cb_ms"] = cb_s * 1000.0
            entry["step_ms"] = (time.perf_counter() - t_step0) * 1000.0
            self.timing.add("follow_step_total", entry["step_ms"] / 1000.0)
            step_ms.append(float(entry["step_ms"]))
            return {"entry": entry, "payload": payload}

        while True:
            if i >= budget:
                stopped = "max_actions"
                break
            pose = get_pose()
            if pose is None:
                stopped = "no_pose"
                break

            action = self.next_action(pose)
            if action is None:
                stopped = "reached"
                break

            out = _one_step("path", action, pose)
            entry = out["entry"]
            payload = out["payload"]
            history.append(entry)
            i += 1

            if i == 1 or i % 20 == 0:
                print(
                    f"[path_follow] step={i} action={action} "
                    f"rpc={entry['rpc_ms']:.1f}ms cb={entry['cb_ms']:.1f}ms "
                    f"total={entry['step_ms']:.1f}ms",
                    flush=True,
                )

            if payload.get("done"):
                stopped = "episode_done"
                break
            if stop_on_block and payload.get("early_stop_reason"):
                stopped = str(payload.get("early_stop_reason"))
                break

            pose_after = get_pose()
            if action == "MOVE_FORWARD":
                turn_only = 0
                if pose_after is not None:
                    moved = math.hypot(pose_after.x - pose.x, pose_after.z - pose.z)
                    if moved < self.config.stuck_move_eps_m:
                        stuck_forwards += 1
                    else:
                        stuck_forwards = 0
                    if stop_on_block and stuck_forwards >= self.config.stuck_forward_steps:
                        stopped = "forward_blocked"
                        break
            else:
                stuck_forwards = 0
                turn_only += 1
                if stop_on_block and turn_only >= self.config.max_turn_only_steps:
                    # In-place LEFT/RIGHT hunting (bad lookahead / short GVD spur).
                    stopped = "turn_stuck"
                    break

            # Progress along the remaining polyline (not straight-line to goal),
            # so curving around an obstacle does not falsely trip no_progress.
            check_pose = pose_after if pose_after is not None else pose
            if stop_on_block and check_pose is not None:
                rem_len = self.remaining_path_len(check_pose)
                if rem_len is not None:
                    if (
                        best_remaining_len is None
                        or rem_len
                        < best_remaining_len - self.config.no_progress_eps_m
                    ):
                        best_remaining_len = rem_len
                        no_progress = 0
                    else:
                        no_progress += 1
                        if no_progress >= self.config.max_no_progress_steps:
                            stopped = "no_progress"
                            break

            if step_pause_s > 0:
                time.sleep(step_pause_s)

        # Face the max-gain frontier heading after arriving (hard-capped).
        if stopped == "reached" and goal_yaw_deg is not None:
            orient_turns = 0
            while True:
                if i >= budget:
                    stopped = "max_actions"
                    break
                if orient_turns >= self.config.max_orient_turns:
                    stopped = "reached_oriented"
                    break
                pose = get_pose()
                if pose is None:
                    stopped = "no_pose"
                    break
                action = self._yaw_align_action(pose, float(goal_yaw_deg))
                if action is None:
                    stopped = "reached_oriented"
                    break
                out = _one_step("orient", action, pose)
                entry = out["entry"]
                payload = out["payload"]
                history.append(entry)
                i += 1
                orient_turns += 1
                if payload.get("done"):
                    stopped = "episode_done"
                    break
                if step_pause_s > 0:
                    time.sleep(step_pause_s)

        goal = self.state.goal
        pose_final = get_pose()
        dist_goal = None
        if goal is not None and pose_final is not None:
            dist_goal = self.dist_to(pose_final, goal)

        follow_s = time.perf_counter() - t_follow0
        mean_step_ms = (sum(step_ms) / len(step_ms)) if step_ms else 0.0
        print(
            f"[path_follow] done reason={stopped} actions={len(history)} "
            f"wall={follow_s:.2f}s mean_step={mean_step_ms:.1f}ms "
            f"rpc_mean={self.timing.mean_s('vlnce_step_rpc')*1000:.1f}ms "
            f"cb_mean={self.timing.mean_s('follow_on_step_cb')*1000:.1f}ms",
            flush=True,
        )

        return {
            "ok": True,
            "stopped_reason": stopped,
            "actions": [h["action"] for h in history],
            "history": history,
            "path_done": self.state.done,
            "waypoint_index": self.state.index,
            "remaining_waypoints": self.state.remaining(),
            "num_actions": len(history),
            "dist_to_goal_m": dist_goal,
            "goal": None if goal is None else {"x": goal[0], "z": goal[1]},
            "goal_yaw_deg": goal_yaw_deg,
            "timing": {
                "follow_wall_s": follow_s,
                "mean_step_ms": mean_step_ms,
                "vlnce_step_rpc_mean_ms": self.timing.mean_s("vlnce_step_rpc") * 1000.0,
                "on_step_cb_mean_ms": self.timing.mean_s("follow_on_step_cb") * 1000.0,
            },
        }
