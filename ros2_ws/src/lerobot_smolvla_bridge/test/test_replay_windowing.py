from __future__ import annotations

import numpy as np
import pytest

from lerobot_smolvla_bridge.replay_action_trace import ReplayRow, _build_replay_windows


def _make_row(step: int) -> ReplayRow:
    base = float(step)
    return ReplayRow(
        step=step,
        target_joint_values=np.asarray(
            [
                base + 0.1,
                base + 0.2,
                base + 0.3,
                base + 0.4,
                base + 0.5,
                base + 0.6,
            ],
            dtype=np.float64,
        ),
        gripper_action=0.0,
        libero_next_gripper_qpos=None,
    )


def test_build_replay_windows_preserves_waypoint_order_and_final_target() -> None:
    rows = [_make_row(step) for step in range(10)]

    windows = _build_replay_windows(rows, window_size=4)

    assert [len(window) for window in windows] == [4, 4, 2]
    assert [row.step for window in windows for row in window] == [row.step for row in rows]

    original_targets = np.asarray([row.target_joint_values for row in rows], dtype=np.float64)
    windowed_targets = np.asarray(
        [row.target_joint_values for window in windows for row in window],
        dtype=np.float64,
    )
    np.testing.assert_allclose(windowed_targets, original_targets)
    np.testing.assert_allclose(windows[-1][-1].target_joint_values, rows[-1].target_joint_values)


def test_build_replay_windows_rejects_non_positive_window_size() -> None:
    with pytest.raises(ValueError):
        _build_replay_windows([_make_row(0)], window_size=0)
