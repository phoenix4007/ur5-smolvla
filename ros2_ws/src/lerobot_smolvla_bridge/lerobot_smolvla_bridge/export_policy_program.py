#!/usr/bin/env python3
"""Export a policy JSONL trace to the UR5 joint-delta program format."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_GRIPPER_OPEN = -0.05
DEFAULT_GRIPPER_CLOSED = 0.80285
DEFAULT_WRIST_3_OFFSET_DEG = 90.0


def _format_list(values: Iterable[float], *, decimals: int = 6) -> str:
    return ", ".join(f"{float(value):.{decimals}f}" for value in values)


def _format_deg_list(values_rad: Iterable[float]) -> str:
    return _format_list((math.degrees(float(value)) for value in values_rad), decimals=6)


def _apply_wrist_3_offset(joints: np.ndarray, offset_rad: float) -> np.ndarray:
    out = np.asarray(joints, dtype=np.float64).reshape(-1).copy()
    if out.size >= 6:
        out[5] += float(offset_rad)
    return out


def _normalize_gripper_target(
    target: float | None,
    *,
    open_value: float,
    closed_value: float,
) -> float | None:
    if target is None:
        return None
    denom = closed_value - open_value
    if abs(denom) < 1e-8:
        return None
    return float(np.clip((float(target) - open_value) / denom, 0.0, 1.0))


def _classify_gripper_closed(
    row: dict,
    *,
    previous_closed: bool | None,
    open_value: float,
    closed_value: float,
    open_threshold: float,
    close_threshold: float,
    action_open_threshold: float,
    action_close_threshold: float,
) -> tuple[bool, str, float | None]:
    """Resolve the binary gripper state for one row.

    Preferred source is the resolved ``gripper_target`` because that reflects the
    post-bridge target actually sent to the gripper. If that is unavailable or
    ambiguous, fall back to the raw ``gripper_action``.
    """
    gripper_norm = _normalize_gripper_target(
        row.get("gripper_target"),
        open_value=open_value,
        closed_value=closed_value,
    )

    if gripper_norm is not None:
        if gripper_norm >= close_threshold:
            return True, "gripper_target", gripper_norm
        if gripper_norm <= open_threshold:
            return False, "gripper_target", gripper_norm

    if "gripper_action" in row and row.get("gripper_action") is not None:
        gripper_action = float(row["gripper_action"])
        if gripper_action >= action_close_threshold:
            return True, "gripper_action", gripper_norm
        if gripper_action <= action_open_threshold:
            return False, "gripper_action", gripper_norm

    if previous_closed is not None:
        return previous_closed, "hold_previous", gripper_norm

    if gripper_norm is not None:
        return gripper_norm >= 0.5, "gripper_target_fallback", gripper_norm

    gripper_action = float(row.get("gripper_action", -1.0))
    return gripper_action > 0.0, "gripper_action_fallback", gripper_norm


def _resolve_gripper_state_sequence(
    rows: list[dict],
    *,
    open_value: float,
    closed_value: float,
    open_threshold: float,
    close_threshold: float,
    action_open_threshold: float,
    action_close_threshold: float,
    open_confirm_steps: int,
    close_confirm_steps: int,
    min_closed_steps: int,
) -> tuple[list[bool], list[tuple[int, bool]], list[tuple[int, bool]]]:
    """Convert noisy per-step gripper outputs into stable binary states.

    Policy gripper channels can occasionally emit a one-frame opposite command
    during contact. A real `.prog` replay turns that into a hard gripper action,
    so we debounce transitions before exporting.
    """
    raw_states: list[bool] = []
    previous_raw: bool | None = None
    for row in rows:
        state, _, _ = _classify_gripper_closed(
            row,
            previous_closed=previous_raw,
            open_value=open_value,
            closed_value=closed_value,
            open_threshold=open_threshold,
            close_threshold=close_threshold,
            action_open_threshold=action_open_threshold,
            action_close_threshold=action_close_threshold,
        )
        raw_states.append(state)
        previous_raw = state

    if not raw_states:
        return [], [], []

    open_confirm_steps = max(1, int(open_confirm_steps))
    close_confirm_steps = max(1, int(close_confirm_steps))
    min_closed_steps = max(0, int(min_closed_steps))

    stable_states: list[bool] = [raw_states[0]]
    stable_state = raw_states[0]
    stable_transitions: list[tuple[int, bool]] = [(0, stable_state)]
    raw_transitions: list[tuple[int, bool]] = [(0, raw_states[0])]
    last_closed_idx = 0 if stable_state else None
    pending_state: bool | None = None
    pending_count = 0

    previous_raw_state = raw_states[0]
    for idx, raw_state in enumerate(raw_states[1:], start=1):
        if raw_state != previous_raw_state:
            raw_transitions.append((idx, raw_state))
            previous_raw_state = raw_state

        if raw_state == stable_state:
            pending_state = None
            pending_count = 0
            stable_states.append(stable_state)
            continue

        if stable_state and not raw_state and last_closed_idx is not None:
            if (idx - last_closed_idx) < min_closed_steps:
                pending_state = None
                pending_count = 0
                stable_states.append(stable_state)
                continue

        if pending_state == raw_state:
            pending_count += 1
        else:
            pending_state = raw_state
            pending_count = 1

        required_count = close_confirm_steps if raw_state else open_confirm_steps
        if pending_count >= required_count:
            stable_state = raw_state
            stable_transitions.append((idx, stable_state))
            if stable_state:
                last_closed_idx = idx
            else:
                last_closed_idx = None
            pending_state = None
            pending_count = 0

        stable_states.append(stable_state)

    return stable_states, raw_transitions, stable_transitions


def _transitions_from_states(states: list[bool]) -> list[tuple[int, bool]]:
    if not states:
        return []
    transitions: list[tuple[int, bool]] = [(0, states[0])]
    previous = states[0]
    for idx, state in enumerate(states[1:], start=1):
        if state != previous:
            transitions.append((idx, state))
            previous = state
    return transitions


def _suppress_mid_episode_reopen(states: list[bool]) -> list[bool]:
    """Keep the gripper closed after the first real close command.

    The cube-sorting replay should open before the policy, close once around
    the cube, then open only during the explicit safe-return section. LIBERO
    gripper outputs can briefly swing back toward open after contact; exporting
    those swings as physical commands can drop or push the cube.
    """
    if not states:
        return []
    out = list(states)
    try:
        first_close = out.index(True)
    except ValueError:
        return out
    for idx in range(first_close, len(out)):
        out[idx] = True
    return out


def _row_step(row: dict, fallback: int) -> int:
    try:
        return int(row.get("step", fallback))
    except Exception:
        return int(fallback)


def _select_latest_episode_rows(rows: list[dict]) -> list[dict]:
    """Return the newest contiguous episode if a JSONL contains appended runs."""
    if not rows:
        return []
    segments: list[list[dict]] = []
    current: list[dict] = []
    previous_step: int | None = None
    saw_explicit_step = any("step" in row for row in rows)
    for idx, row in enumerate(rows):
        step = _row_step(row, idx)
        if saw_explicit_step and current and previous_step is not None and step <= previous_step:
            segments.append(current)
            current = []
        current.append(row)
        previous_step = step
    if current:
        segments.append(current)
    return segments[-1] if segments else rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export outputs/latest_policy_actions.jsonl to the "
            "ur5_curobo_control joint-delta .prog format."
        )
    )
    parser.add_argument(
        "--actions-jsonl",
        default="outputs/latest_policy_actions.jsonl",
        help="Input JSONL containing target_joint_values and gripper fields.",
    )
    parser.add_argument(
        "--output-program",
        default="ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog",
        help="Output .prog file path.",
    )
    parser.add_argument(
        "--start-position",
        default="lerobot_start",
        help="Named position to move to before policy replay.",
    )
    parser.add_argument(
        "--skip-start-position",
        action="store_true",
        help="Do not emit movetonamed(...) before policy replay.",
    )
    parser.add_argument(
        "--step-time",
        type=float,
        default=0.1,
        help="Seconds per jointdelta step. 0.1 means 10 Hz replay.",
    )
    parser.add_argument(
        "--joint-epsilon-rad",
        type=float,
        default=0.0,
        help=(
            "Skip emitting a jointdelta when the max per-joint delta is below this "
            "threshold. Default 0.0 preserves every recorded step."
        ),
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=220,
        help=(
            "Maximum policy rows to export from one episode. The default matches "
            "the 220-step rollout cap and prevents stale/appended traces from "
            "becoming longer real-robot programs."
        ),
    )
    parser.add_argument(
        "--max-joint-delta-rad",
        type=float,
        default=0.25,
        help=(
            "Reject export if any emitted jointdelta exceeds this absolute per-joint "
            "size in radians. Use <=0 to disable, but that is not recommended for "
            "real UR5 replay."
        ),
    )
    parser.add_argument(
        "--wrist-3-offset-deg",
        type=float,
        default=DEFAULT_WRIST_3_OFFSET_DEG,
        help=(
            "Constant wrist_3_joint offset applied to the absolute target sequence "
            "before .prog generation. For jointdelta replay this is carried by "
            "the lerobot_start named pose; the deltas remain unchanged."
        ),
    )
    parser.add_argument(
        "--gripper-open-value",
        type=float,
        default=DEFAULT_GRIPPER_OPEN,
        help="Open gripper joint target used to normalize gripper_target.",
    )
    parser.add_argument(
        "--gripper-closed-value",
        type=float,
        default=DEFAULT_GRIPPER_CLOSED,
        help="Closed gripper joint target used to normalize gripper_target.",
    )
    parser.add_argument(
        "--gripper-open-threshold",
        type=float,
        default=0.2,
        help="Normalized target threshold below which the gripper is considered open.",
    )
    parser.add_argument(
        "--gripper-close-threshold",
        type=float,
        default=0.8,
        help="Normalized target threshold above which the gripper is considered closed.",
    )
    parser.add_argument(
        "--gripper-action-open-threshold",
        type=float,
        default=-0.5,
        help="Fallback open threshold for gripper_action when gripper_target is missing.",
    )
    parser.add_argument(
        "--gripper-action-close-threshold",
        type=float,
        default=0.5,
        help="Fallback close threshold for gripper_action when gripper_target is missing.",
    )
    parser.add_argument(
        "--gripper-open-confirm-steps",
        type=int,
        default=3,
        help=(
            "Require this many consecutive open-classified policy steps before emitting "
            "opengripper after a closed state. Filters one-frame gripper noise."
        ),
    )
    parser.add_argument(
        "--gripper-close-confirm-steps",
        type=int,
        default=1,
        help="Require this many consecutive close-classified policy steps before emitting closegripper.",
    )
    parser.add_argument(
        "--gripper-min-closed-steps",
        type=int,
        default=8,
        help=(
            "After emitting closegripper, ignore open candidates for at least this many "
            "policy steps. At 10 Hz, 8 steps is 0.8 seconds."
        ),
    )
    parser.add_argument(
        "--no-initial-gripper-command",
        action="store_true",
        help="Do not emit an explicit initial opengripper/closegripper command.",
    )
    parser.add_argument(
        "--allow-mid-episode-open",
        action="store_true",
        help=(
            "Allow policy gripper output to reopen before safe return. Disabled by "
            "default for cube sorting so contact noise cannot become open/close/open "
            "commands on the real gripper."
        ),
    )
    return parser


def _load_rows(actions_path: Path, *, wrist_3_offset_rad: float = 0.0) -> list[dict]:
    rows: list[dict] = []
    with actions_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            q_target = row.get("target_joint_values")
            if q_target is None:
                continue
            q_target_arr = np.asarray(q_target, dtype=np.float64).reshape(-1)
            if q_target_arr.size != 6:
                raise ValueError(
                    f"Expected 6 joint targets, got {q_target_arr.size} in step {row.get('step')}"
                )
            row["_target_joint_values"] = _apply_wrist_3_offset(q_target_arr, wrist_3_offset_rad)
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if float(args.step_time) <= 0.0:
        raise ValueError("--step-time must be > 0")

    actions_path = Path(args.actions_jsonl).expanduser().resolve()
    output_path = Path(args.output_program).expanduser().resolve()
    if not actions_path.exists():
        raise FileNotFoundError(f"Action trace not found: {actions_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrist_3_offset_rad = math.radians(float(args.wrist_3_offset_deg))
    all_rows = _load_rows(actions_path, wrist_3_offset_rad=wrist_3_offset_rad)
    if not all_rows:
        raise RuntimeError(f"No replayable target_joint_values found in {actions_path}")
    rows = _select_latest_episode_rows(all_rows)
    if int(args.max_rows) > 0 and len(rows) > int(args.max_rows):
        rows = rows[: int(args.max_rows)]
    if not rows:
        raise RuntimeError(f"No replayable rows selected from {actions_path}")

    first_row = rows[0]
    first_target = first_row["_target_joint_values"]
    task_name = first_row.get("task", "unknown")

    initial_closed, initial_source, initial_norm = _classify_gripper_closed(
        first_row,
        previous_closed=None,
        open_value=float(args.gripper_open_value),
        closed_value=float(args.gripper_closed_value),
        open_threshold=float(args.gripper_open_threshold),
        close_threshold=float(args.gripper_close_threshold),
        action_open_threshold=float(args.gripper_action_open_threshold),
        action_close_threshold=float(args.gripper_action_close_threshold),
    )
    gripper_states, raw_gripper_transitions, stable_gripper_transitions = _resolve_gripper_state_sequence(
        rows,
        open_value=float(args.gripper_open_value),
        closed_value=float(args.gripper_closed_value),
        open_threshold=float(args.gripper_open_threshold),
        close_threshold=float(args.gripper_close_threshold),
        action_open_threshold=float(args.gripper_action_open_threshold),
        action_close_threshold=float(args.gripper_action_close_threshold),
        open_confirm_steps=int(args.gripper_open_confirm_steps),
        close_confirm_steps=int(args.gripper_close_confirm_steps),
        min_closed_steps=int(args.gripper_min_closed_steps),
    )
    if not args.allow_mid_episode_open:
        gripper_states = _suppress_mid_episode_reopen(gripper_states)
        stable_gripper_transitions = _transitions_from_states(gripper_states)
    initial_closed = gripper_states[0]

    joint_delta_lines = 0
    gripper_transition_lines = 0
    skipped_joint_steps = 0
    lines: list[str] = [
        f"# Auto-generated from policy JSONL ({len(rows)} exported steps; {len(all_rows)} rows read)",
        f"# Source JSONL: {actions_path}",
        f"# Task: {task_name}",
        f"# Policy replay format: jointdelta at {1.0 / float(args.step_time):.3f} Hz",
        f"# wrist_3_offset_deg={float(args.wrist_3_offset_deg):.6f}",
        "",
    ]

    if not args.skip_start_position:
        lines.append(f"movetonamed({args.start_position})")
    lines.append(f"set_step_time({float(args.step_time):.6f})")
    if not args.no_initial_gripper_command:
        lines.append("closegripper" if initial_closed else "opengripper")
    lines.extend(
        [
            "",
            (
                "# --- Policy trajectory (joint deltas in radians, binary gripper "
                f"state from {initial_source}"
                + (f", normalized={initial_norm:.3f}" if initial_norm is not None else "")
                + (
                    f", debounced open_confirm={int(args.gripper_open_confirm_steps)} "
                    f"close_confirm={int(args.gripper_close_confirm_steps)} "
                    f"min_closed={int(args.gripper_min_closed_steps)} "
                    f"mid_episode_open={'allowed' if args.allow_mid_episode_open else 'blocked'}"
                )
                + ") ---"
            ),
        ]
    )

    previous_joints = first_target
    previous_closed = initial_closed
    for row, current_closed in zip(rows[1:], gripper_states[1:]):
        if current_closed != previous_closed:
            lines.append("closegripper" if current_closed else "opengripper")
            gripper_transition_lines += 1
            previous_closed = current_closed

        current_joints = row["_target_joint_values"]
        delta = current_joints - previous_joints
        if float(np.max(np.abs(delta))) < float(args.joint_epsilon_rad):
            skipped_joint_steps += 1
        else:
            max_abs_delta = float(np.max(np.abs(delta)))
            if float(args.max_joint_delta_rad) > 0.0 and max_abs_delta > float(args.max_joint_delta_rad):
                source_step = row.get("step", "?")
                raise RuntimeError(
                    f"Unsafe jointdelta at source step {source_step}: max {max_abs_delta:.6f} rad "
                    f"exceeds --max-joint-delta-rad={float(args.max_joint_delta_rad):.6f}. "
                    "Refusing to write a real-robot .prog from this trace."
                )
            lines.append(f"jointdelta([{_format_list(delta, decimals=6)}])")
            joint_delta_lines += 1
        previous_joints = current_joints

    lines.extend(
        [
            "",
            "# --- Safe return ---",
            "opengripper",
            f"movetonamed({args.start_position})",
            "",
            "# --- End of policy trajectory ---",
        ]
    )
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    tmp_path.replace(output_path)

    print(f"Wrote program: {output_path}")
    print(f"Rows read: {len(all_rows)}")
    print(f"Rows exported: {len(rows)}")
    print(f"Jointdelta instructions emitted: {joint_delta_lines}")
    print(f"Gripper transition instructions emitted: {gripper_transition_lines}")
    print(f"Raw gripper transitions: {raw_gripper_transitions}")
    print(f"Debounced gripper transitions: {stable_gripper_transitions}")
    print(f"Skipped near-zero joint steps: {skipped_joint_steps}")
    print(
        "Initial gripper state: "
        f"{'closed' if initial_closed else 'open'} "
        f"(resolved from {initial_source})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
