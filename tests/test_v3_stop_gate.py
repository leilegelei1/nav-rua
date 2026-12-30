"""Unit tests for the Navigent-style STOP consistency gate (non-privileged)."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "mcps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mcp_vlnce import server


def _obs_payload(episode_id: str = "ep1", scene_id: str = "sceneA", steps: int = 5):
    return {
        "episode_id": episode_id,
        "map_scene_id": scene_id,
        "steps": steps,
        "position": [0.0, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "rgb_base64": base64.b64encode(b"fake-jpeg").decode("ascii"),
    }


class FakeClient:
    def __init__(self, payloads):
        self._payloads = list(payloads)
        self.step_calls: list[list[str]] = []
        self.observation_calls = 0

    def observation(self):
        self.observation_calls += 1
        return dict(self._payloads[min(self.observation_calls - 1, len(self._payloads) - 1)])

    def step(self, *, actions=None, action=None, repeat=1):
        self.step_calls.append(list(actions or []))
        payload = dict(self._payloads[-1])
        payload["actions_executed"] = list(actions or [])
        return payload


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.delenv("NAV_ROBOT_STOP_GATE", raising=False)
    server._reset_stop_gate()
    server.reset_local_state()
    yield
    server._reset_stop_gate()
    server.reset_local_state()


def test_gate_disabled_by_default_never_defers() -> None:
    assert server._stop_gate_enabled() is False
    assert server._should_defer_stop("sceneA:ep1", 5) is False
    assert server._should_defer_stop("sceneA:ep1", 5) is False


def test_gate_enabled_defers_first_stop_allows_second(monkeypatch) -> None:
    monkeypatch.setenv("NAV_ROBOT_STOP_GATE", "1")
    assert server._should_defer_stop("sceneA:ep1", 5) is True
    assert server._should_defer_stop("sceneA:ep1", 5) is False
    assert server._should_defer_stop("sceneA:ep1", 7) is False


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "Yes", "on", " ON "])
def test_gate_enabled_env_values(monkeypatch, value: str) -> None:
    monkeypatch.setenv("NAV_ROBOT_STOP_GATE", value)
    server._reset_stop_gate()
    assert server._should_defer_stop("sceneA:ep1", 5) is True


def test_gate_resets_on_new_episode_key(monkeypatch) -> None:
    monkeypatch.setenv("NAV_ROBOT_STOP_GATE", "1")
    assert server._should_defer_stop("sceneA:ep1", 5) is True
    assert server._should_defer_stop("sceneA:ep1", 6) is False
    assert server._should_defer_stop("sceneA:ep2", 6) is True
    assert server._should_defer_stop("sceneA:ep2", 6) is False
    assert server._should_defer_stop("sceneB:ep2", 6) is True


def test_gate_resets_on_backwards_steps(monkeypatch) -> None:
    monkeypatch.setenv("NAV_ROBOT_STOP_GATE", "1")
    assert server._should_defer_stop("sceneA:ep1", 10) is True
    assert server._should_defer_stop("sceneA:ep1", 12) is False
    assert server._should_defer_stop("sceneA:ep1", 1) is True
    assert server._should_defer_stop("sceneA:ep1", 1) is False


def test_execute_action_stop_deferred_then_executed(monkeypatch) -> None:
    monkeypatch.setenv("NAV_ROBOT_STOP_GATE", "1")
    fake = FakeClient([_obs_payload(steps=5)])
    monkeypatch.setattr(server, "_client", fake)

    first = server.execute_action("STOP")
    meta = json.loads(first[-1].text)
    assert meta["stop_deferred"] is True
    assert meta["requires_confirmation"] is True
    assert meta["success"] is False
    assert fake.step_calls == []

    second = server.execute_action("STOP")
    meta2 = json.loads(second[-1].text)
    assert meta2.get("stop_deferred") is None
    assert fake.step_calls == [["STOP"]]


def test_execute_action_stop_not_deferred_when_disabled(monkeypatch) -> None:
    fake = FakeClient([_obs_payload(steps=5)])
    monkeypatch.setattr(server, "_client", fake)
    server.execute_action("STOP")
    assert fake.step_calls == [["STOP"]]


def test_execute_actions_strips_stop_and_attaches_defer_meta(monkeypatch) -> None:
    monkeypatch.setenv("NAV_ROBOT_STOP_GATE", "1")
    fake = FakeClient([_obs_payload(steps=5)])
    monkeypatch.setattr(server, "_client", fake)

    content = server.execute_actions(["MOVE_FORWARD", "STOP"])
    meta = json.loads(content[-1].text)
    assert meta["stop_deferred"] is True
    assert fake.step_calls == [["MOVE_FORWARD"]]

    # Second STOP in the same episode executes normally.
    content2 = server.execute_actions(["STOP"])
    assert fake.step_calls[-1] == ["STOP"]
    assert json.loads(content2[-1].text).get("stop_deferred") is None


def test_execute_actions_stop_only_returns_defer_response(monkeypatch) -> None:
    monkeypatch.setenv("NAV_ROBOT_STOP_GATE", "1")
    fake = FakeClient([_obs_payload(steps=5)])
    monkeypatch.setattr(server, "_client", fake)

    content = server.execute_actions(["STOP"])
    meta = json.loads(content[-1].text)
    assert meta["stop_deferred"] is True
    assert fake.step_calls == []
