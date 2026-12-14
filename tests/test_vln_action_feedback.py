"""Per-action feedback from the production MCP server."""

from mcp_vlnce.server import _action_feedback


def test_action_feedback_reports_each_move_and_blocked_step():
    observations = [
        {
            "steps": 1,
            "position": [0.0, 0.0, -0.25],
            "previous_position": [0.0, 0.0, 0.0],
        },
        {
            "steps": 2,
            "position": [0.0, 0.0, -0.25],
            "previous_position": [0.0, 0.0, -0.25],
        },
    ]
    payload = {
        "actions_executed": ["MOVE_FORWARD", "MOVE_FORWARD"],
        "actions_skipped": ["MOVE_FORWARD"],
        "action_observations": observations,
        "early_stop_reason": "forward_blocked",
    }
    feedback = _action_feedback(payload)
    assert [item["moved_m"] for item in feedback["action_results"]] == [0.25, 0.0]
    assert feedback["blocked"] is True
    assert feedback["blocked_step"] == 2
    assert "remaining actions were skipped" in feedback["recovery_hint"]
