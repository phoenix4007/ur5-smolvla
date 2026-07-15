from __future__ import annotations

import math

import numpy as np

from lerobot_smolvla_bridge.export_policy_program import _apply_wrist_3_offset, _resolve_gripper_state_sequence


def _row(step: int, gripper_action: float) -> dict:
    return {
        "step": step,
        "gripper_action": gripper_action,
        "target_joint_values": [0.0] * 6,
    }


def test_gripper_export_filters_open_glitch_after_close() -> None:
    rows = [
        _row(0, -1.0),
        _row(1, -1.0),
        _row(2, 1.0),
        _row(3, -1.0),  # one-frame open glitch after grasp
        _row(4, 1.0),
        _row(5, 1.0),
    ]

    states, raw_transitions, stable_transitions = _resolve_gripper_state_sequence(
        rows,
        open_value=-0.05,
        closed_value=0.80285,
        open_threshold=0.2,
        close_threshold=0.8,
        action_open_threshold=-0.5,
        action_close_threshold=0.5,
        open_confirm_steps=3,
        close_confirm_steps=1,
        min_closed_steps=8,
    )

    assert raw_transitions == [(0, False), (2, True), (3, False), (4, True)]
    assert stable_transitions == [(0, False), (2, True)]
    assert states == [False, False, True, True, True, True]


def test_gripper_export_allows_sustained_release_after_hold_window() -> None:
    rows = [_row(0, -1.0), _row(1, 1.0)]
    rows.extend(_row(step, 1.0) for step in range(2, 10))
    rows.extend(_row(step, -1.0) for step in range(10, 13))

    states, _, stable_transitions = _resolve_gripper_state_sequence(
        rows,
        open_value=-0.05,
        closed_value=0.80285,
        open_threshold=0.2,
        close_threshold=0.8,
        action_open_threshold=-0.5,
        action_close_threshold=0.5,
        open_confirm_steps=3,
        close_confirm_steps=1,
        min_closed_steps=8,
    )

    assert stable_transitions == [(0, False), (1, True), (12, False)]
    assert states[-1] is False


def test_wrist_3_offset_only_changes_last_joint() -> None:
    joints = np.asarray([0.1, -0.2, 0.3, -0.4, 0.5, -1.990000], dtype=np.float64)
    shifted = _apply_wrist_3_offset(joints, math.radians(90.0))

    np.testing.assert_allclose(shifted[:5], joints[:5])
    assert math.isclose(shifted[5], joints[5] + math.pi / 2.0)
    assert math.isclose(joints[5], -1.990000)
