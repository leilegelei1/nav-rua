"""Keyframe return, episode reset, and wall-time recovery tests."""

import json
import math
import time

from mcps.mcp_vlnce import server
from mcps.mcp_vlnce.memory import KeyframeMemory
from mcps.mcp_vlnce.pose import Pose2D, StartFrame
from nav_robot_agent.agents.codex.agent import CodexAgent, McpServerSpec


class _FakeClient:
    def __init__(self, start, end):
        self.start = start
        self.end = end
        self.actions = None

    def observation(self):
        return self.start

    def step(self, *, actions):
        self.actions = actions
        return self.end


def _payload():
    return {
        "episode_id": "test",
        "steps": 0,
        "done": False,
        "position": [0.0, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "rgb_base64": "",
    }


def _set_pose(payload, x, z, yaw_deg):
    payload["position"] = [x, 0.0, z]
    yaw = math.radians(yaw_deg)
    payload["rotation"] = [0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]
    return payload


def _setup_return(monkeypatch, current, target, target_yaw=0):
    memory = KeyframeMemory()
    origin = StartFrame.from_world([0, 0, 0], [0, 0, 0, 1])
    frame = memory.save(
        step=0,
        pose=Pose2D(target[0], 0.0, target[1], target_yaw),
        rgb_jpeg=b"image",
        note="junction",
    )
    fake = _FakeClient(
        _set_pose(_payload(), current[0], current[1], 0),
        _set_pose(_payload(), target[0], target[1], target_yaw),
    )
    monkeypatch.setattr(server, "_client_or_raise", lambda: fake)
    monkeypatch.setattr(server, "_memory", memory)
    monkeypatch.setattr(server, "_origin", origin)
    monkeypatch.setattr(server, "_origin_episode_id", "test")
    monkeypatch.setattr(server, "decode_rgb_jpeg", lambda payload: b"image")
    return fake, frame


def test_return_to_keyframe_uses_normal_turns_and_forward_steps(monkeypatch):
    fake, frame = _setup_return(monkeypatch, current=[1.0, 0.0], target=[0.0, 0.0])
    content = server.return_to_keyframe(frame.index)
    assert fake.actions == ["TURN_LEFT"] * 6 + ["MOVE_FORWARD"] * 4
    metadata = json.loads(content[-1].text)
    assert metadata["already_at_keyframe"] is True
    assert metadata["distance_to_keyframe_m"] == 0.0


def test_return_to_keyframe_respects_action_budget(monkeypatch):
    fake, frame = _setup_return(monkeypatch, current=[2.0, 0.0], target=[0.0, 0.0])
    server.return_to_keyframe(frame.index, max_actions=8)
    assert len(fake.actions) == 8
    assert fake.actions.count("MOVE_FORWARD") == 2


def test_return_to_keyframe_rejects_unknown_index(monkeypatch):
    monkeypatch.setattr(server, "_memory", KeyframeMemory())
    content = server.return_to_keyframe(99)
    assert json.loads(content[0].text)["success"] is False


def test_agent_wall_time_cancels_stalled_sdk(tmp_path):
    agent = CodexAgent(
        model="test",
        api_key="test",
        cwd=str(tmp_path),
        mcp_servers=[McpServerSpec(name="vlnce", url="http://127.0.0.1:8767/mcp")],
    )

    def stalled(*args, **kwargs):
        args[5]["texts"] = ["still navigating"]
        time.sleep(0.1)

    agent._run_sdk_session = stalled
    started = time.monotonic()
    result = agent.run(instruction="test", timeout_s=0.05)
    assert result.success is False
    assert result.stop_reason == "wall_time_limit"
    assert "Wall time limit exceeded" in result.error
    assert time.monotonic() - started < 0.8
    agent.close()


def test_same_episode_reset_clears_stale_keyframes(monkeypatch):
    memory = KeyframeMemory()
    memory.save(
        step=4,
        pose=Pose2D(1, 0, 0, 0),
        rgb_jpeg=b"old",
        note="old episode",
    )
    monkeypatch.setattr(server, "_memory", memory)
    monkeypatch.setattr(server, "_origin_episode_id", "test")
    monkeypatch.setattr(server, "_origin", StartFrame.from_world([0, 0, 0], [0, 0, 0, 1]))
    monkeypatch.setattr(server, "_last_step", 4)
    origin = server._ensure_origin(_set_pose(_payload(), 2, 3, 0))
    assert len(memory) == 0
    assert origin.position.tolist() == [2, 0, 3]
