#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.factory import make_env, make_env_config, make_env_pre_post_processors
from lerobot.envs.libero import get_libero_dummy_action
from lerobot.envs.utils import add_envs_task, close_envs, preprocess_observation


@dataclass
class Pose:
    pos: np.ndarray
    rot: np.ndarray


def to_builtin(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    return value


def axis_angle_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = np.asarray(rotvec, dtype=np.float64) / theta
    x, y, z = axis.tolist()
    skew = np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )
    eye = np.eye(3, dtype=np.float64)
    return eye + math.sin(theta) * skew + (1.0 - math.cos(theta)) * (skew @ skew)


def matrix_to_axis_angle(rot: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rot))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    theta = math.acos(cos_theta)
    if theta < 1e-12:
        return np.zeros(3, dtype=np.float64)
    scale = theta / (2.0 * math.sin(theta))
    return np.array(
        [
            (rot[2, 1] - rot[1, 2]) * scale,
            (rot[0, 2] - rot[2, 0]) * scale,
            (rot[1, 0] - rot[0, 1]) * scale,
        ],
        dtype=np.float64,
    )


def pose_from_state_vec(state_vec: np.ndarray) -> Pose:
    state_vec = np.asarray(state_vec, dtype=np.float64)
    return Pose(pos=state_vec[:3].copy(), rot=axis_angle_to_matrix(state_vec[3:6]))


def rotation_error_rad(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    rel = rot_a.T @ rot_b
    trace = float(np.trace(rel))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return float(math.acos(cos_theta))


def compare_states(lhs: np.ndarray, rhs: np.ndarray) -> dict[str, float]:
    lhs = np.asarray(lhs, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)
    pose_l = pose_from_state_vec(lhs)
    pose_r = pose_from_state_vec(rhs)
    pos_err = float(np.linalg.norm(lhs[:3] - rhs[:3]))
    rot_err = rotation_error_rad(pose_l.rot, pose_r.rot)
    grip_err = float(np.linalg.norm(lhs[6:] - rhs[6:]))
    total = float(math.sqrt(pos_err * pos_err + rot_err * rot_err + grip_err * grip_err))
    return {
        "total_l2": total,
        "pos_l2": pos_err,
        "rot_rad": rot_err,
        "gripper_l2": grip_err,
    }


def bool_from_maybe_string(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    return default


def find_latest(pattern: str) -> Path | None:
    matches = sorted(Path.cwd().glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def discover_collector_config(dataset_path: Path) -> Path | None:
    return find_latest(f"outputs/libero_collection_artifacts/{dataset_path.name}_*/run_config.json")


def discover_checkpoint() -> Path | None:
    return find_latest("outputs/*/checkpoints/*/pretrained_model")


def load_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text())


def load_episode(dataset_path: Path, episode_index: int) -> list[dict[str, Any]]:
    dataset = LeRobotDataset(repo_id=dataset_path.name, root=dataset_path, download_videos=False)
    frames: list[dict[str, Any]] = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        if int(item["episode_index"]) != int(episode_index):
            continue
        frames.append(
            {
                "dataset_index": idx,
                "frame_index": int(item["frame_index"]),
                "episode_index": int(item["episode_index"]),
                "task": item["task"],
                "action": np.asarray(item["action"], dtype=np.float64),
                "state": np.asarray(item["observation.state"], dtype=np.float64),
            }
        )
    if not frames:
        raise ValueError(f"No frames found for episode_index={episode_index} in {dataset_path}")
    return frames


def get_env_state(obs: dict[str, Any], env: Any, env_preprocessor: Any) -> np.ndarray:
    obs_t = preprocess_observation(obs)
    obs_t = add_envs_task(env, obs_t)
    obs_t = env_preprocessor(obs_t)
    return obs_t["observation.state"][0].detach().cpu().numpy().astype(np.float64)


def extract_success(info: dict[str, Any]) -> bool:
    if "is_success" in info:
        try:
            value = np.asarray(info["is_success"], dtype=bool).reshape(-1)
            return bool(value[0])
        except Exception:
            pass
    final_info = info.get("final_info")
    if isinstance(final_info, dict) and "is_success" in final_info:
        try:
            value = np.asarray(final_info["is_success"], dtype=bool).reshape(-1)
            return bool(value[0])
        except Exception:
            pass
    return False


def extract_done(terminated: np.ndarray, truncated: np.ndarray, info: dict[str, Any]) -> bool:
    done = bool(np.asarray(terminated, dtype=bool).reshape(-1)[0] or np.asarray(truncated, dtype=bool).reshape(-1)[0])
    if "done" in info:
        try:
            done = done or bool(np.asarray(info["done"], dtype=bool).reshape(-1)[0])
        except Exception:
            pass
    return done


def replay_eval_env(
    *,
    episode: list[dict[str, Any]],
    env_task: str,
    task_id: int,
    seed: int,
    init_states: bool,
    control_mode: str,
    observation_height: int,
    observation_width: int,
    episode_length: int,
    robot: str | None,
    checkpoint: Path,
    max_steps: int | None,
    collector_extra_reset_step: bool,
) -> dict[str, Any]:
    env_cfg = make_env_config(
        "libero",
        task=env_task,
        task_ids=[int(task_id)],
        init_states=bool(init_states),
        control_mode=str(control_mode),
        observation_height=int(observation_height),
        observation_width=int(observation_width),
        fps=10,
        episode_length=int(episode_length),
        robot=robot,
    )
    policy_cfg = PreTrainedConfig.from_pretrained(str(checkpoint))
    env_preprocessor, _ = make_env_pre_post_processors(env_cfg, policy_cfg)
    env = make_env(env_cfg, n_envs=1, use_async_envs=False)[env_task][int(task_id)]

    max_replay_steps = len(episode) if max_steps is None else min(len(episode), int(max_steps))
    step_rows: list[dict[str, Any]] = []
    reward_sum = 0.0
    success = False
    done = False
    try:
        obs, _ = env.reset(seed=[int(seed)])
        if collector_extra_reset_step:
            dummy_action = np.asarray([get_libero_dummy_action(7)], dtype=np.float32)
            obs, _, _, _, _ = env.step(dummy_action)
        env_state = get_env_state(obs, env, env_preprocessor)
        initial_dataset_state = np.asarray(episode[0]["state"], dtype=np.float64)
        initial_error = compare_states(env_state, initial_dataset_state)

        for step in range(max_replay_steps):
            frame = episode[step]
            dataset_state = np.asarray(frame["state"], dtype=np.float64)
            action = np.asarray(frame["action"], dtype=np.float32)
            current_state_error = compare_states(env_state, dataset_state)

            obs_next, reward, terminated, truncated, info = env.step(action[None, :])
            reward_value = float(np.asarray(reward, dtype=np.float32).reshape(-1)[0])
            reward_sum += reward_value
            done = extract_done(terminated, truncated, info)
            success = success or extract_success(info)

            env_state_next = get_env_state(obs_next, env, env_preprocessor)
            dataset_next_state = None
            next_state_error = None
            if step + 1 < len(episode):
                dataset_next_state = np.asarray(episode[step + 1]["state"], dtype=np.float64)
                next_state_error = compare_states(env_state_next, dataset_next_state)

            step_rows.append(
                {
                    "step": step,
                    "dataset_index": int(frame["dataset_index"]),
                    "frame_index": int(frame["frame_index"]),
                    "action": action.astype(np.float64),
                    "dataset_state": dataset_state,
                    "env_state_before": env_state,
                    "env_state_after": env_state_next,
                    "current_state_error": current_state_error,
                    "next_state_error": next_state_error,
                    "reward": reward_value,
                    "done": done,
                    "success": success,
                }
            )
            env_state = env_state_next
            obs = obs_next
            if done:
                break
    finally:
        try:
            close_envs(env)
        except NotImplementedError:
            env.close()

    current_total = [row["current_state_error"]["total_l2"] for row in step_rows]
    next_total = [row["next_state_error"]["total_l2"] for row in step_rows if row["next_state_error"] is not None]
    current_pos = [row["current_state_error"]["pos_l2"] for row in step_rows]
    next_pos = [row["next_state_error"]["pos_l2"] for row in step_rows if row["next_state_error"] is not None]
    current_rot = [row["current_state_error"]["rot_rad"] for row in step_rows]
    next_rot = [row["next_state_error"]["rot_rad"] for row in step_rows if row["next_state_error"] is not None]
    return {
        "env_task": env_task,
        "task_id": int(task_id),
        "seed": int(seed),
        "init_states": bool(init_states),
        "control_mode": str(control_mode),
        "episode_length": int(episode_length),
        "robot": robot,
        "collector_extra_reset_step": bool(collector_extra_reset_step),
        "steps_replayed": len(step_rows),
        "initial_state_error": initial_error,
        "mean_current_state_error_l2": (float(np.mean(current_total)) if current_total else None),
        "max_current_state_error_l2": (float(np.max(current_total)) if current_total else None),
        "mean_next_state_error_l2": (float(np.mean(next_total)) if next_total else None),
        "max_next_state_error_l2": (float(np.max(next_total)) if next_total else None),
        "mean_current_pos_error_l2": (float(np.mean(current_pos)) if current_pos else None),
        "mean_next_pos_error_l2": (float(np.mean(next_pos)) if next_pos else None),
        "mean_current_rot_error_rad": (float(np.mean(current_rot)) if current_rot else None),
        "mean_next_rot_error_rad": (float(np.mean(next_rot)) if next_rot else None),
        "reward_sum": reward_sum,
        "success": bool(success),
        "done": bool(done),
        "step_rows": step_rows,
    }


def normalize_runner_contract(name: str, data: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "mapping_mode": str(data.get("mapping_mode", defaults["mapping_mode"])),
        "pos_scale": float(data.get("pos_scale", defaults["pos_scale"])),
        "rot_scale": float(data.get("rot_scale", defaults["rot_scale"])),
        "init_states": bool_from_maybe_string(data.get("init_states"), defaults["init_states"]),
        "delta_reference": str(data.get("delta_reference", defaults["delta_reference"])),
        "align_frames": bool_from_maybe_string(data.get("align_frames"), defaults["align_frames"]),
        "gripper_threshold": float(data.get("gripper_threshold", defaults["gripper_threshold"])),
    }


def runner_contract_rows(
    episode: list[dict[str, Any]],
    contract: dict[str, Any],
    frame_align_rot: np.ndarray,
    collector_pos_scale: float,
    collector_rot_scale: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    commanded_pose = pose_from_state_vec(np.asarray(episode[0]["state"], dtype=np.float64))

    collector_norms = []
    runner_norms = []
    ratio_pos = []
    ratio_rot = []
    gripper_open_count = 0
    gripper_close_count = 0

    for step, frame in enumerate(episode):
        action = np.asarray(frame["action"], dtype=np.float64)
        current_pose = pose_from_state_vec(np.asarray(frame["state"], dtype=np.float64))
        base_pose = commanded_pose if contract["delta_reference"] == "commanded" else current_pose
        active_align = frame_align_rot if contract["align_frames"] else np.eye(3, dtype=np.float64)

        collector_delta_pos = active_align @ (action[:3] * float(collector_pos_scale))
        collector_delta_rot = active_align @ (action[3:6] * float(collector_rot_scale))
        runner_delta_pos = active_align @ (action[:3] * float(contract["pos_scale"]))
        runner_delta_rot = active_align @ (action[3:6] * float(contract["rot_scale"]))

        target_pose = Pose(
            pos=base_pose.pos + runner_delta_pos,
            rot=base_pose.rot @ axis_angle_to_matrix(runner_delta_rot),
        )
        commanded_pose = target_pose

        collector_pos_norm = float(np.linalg.norm(collector_delta_pos))
        runner_pos_norm = float(np.linalg.norm(runner_delta_pos))
        collector_rot_norm = float(np.linalg.norm(collector_delta_rot))
        runner_rot_norm = float(np.linalg.norm(runner_delta_rot))

        collector_norms.append(collector_pos_norm)
        runner_norms.append(runner_pos_norm)
        if collector_pos_norm > 1e-12:
            ratio_pos.append(runner_pos_norm / collector_pos_norm)
        if collector_rot_norm > 1e-12:
            ratio_rot.append(runner_rot_norm / collector_rot_norm)

        gripper_mode = "open" if float(action[6]) < float(contract["gripper_threshold"]) else "closed"
        if gripper_mode == "open":
            gripper_open_count += 1
        else:
            gripper_close_count += 1

        rows.append(
            {
                "step": step,
                "dataset_index": int(frame["dataset_index"]),
                "frame_index": int(frame["frame_index"]),
                "action": action,
                "collector_delta_pos_m": collector_delta_pos,
                "collector_delta_rot_axis_angle_rad": collector_delta_rot,
                "runner_delta_pos_m": runner_delta_pos,
                "runner_delta_rot_axis_angle_rad": runner_delta_rot,
                "delta_pos_diff_m": runner_delta_pos - collector_delta_pos,
                "delta_rot_diff_rad": runner_delta_rot - collector_delta_rot,
                "target_pos_pre_ik": target_pose.pos,
                "target_axis_angle_pre_ik": matrix_to_axis_angle(target_pose.rot),
                "gripper_mode": gripper_mode,
            }
        )

    return {
        "contract": contract,
        "steps": len(rows),
        "mean_runner_to_collector_pos_norm_ratio": (float(np.mean(ratio_pos)) if ratio_pos else None),
        "mean_runner_to_collector_rot_norm_ratio": (float(np.mean(ratio_rot)) if ratio_rot else None),
        "mean_runner_delta_pos_norm_m": (float(np.mean(runner_norms)) if runner_norms else None),
        "mean_collector_delta_pos_norm_m": (float(np.mean(collector_norms)) if collector_norms else None),
        "gripper_open_steps": int(gripper_open_count),
        "gripper_close_steps": int(gripper_close_count),
        "rows": rows,
    }


def stage_label(eval_result: dict[str, Any]) -> tuple[str, str]:
    success = bool(eval_result["success"])
    init_err = float(eval_result["initial_state_error"]["total_l2"])
    mean_next = eval_result["mean_next_state_error_l2"]
    mean_next_pos = eval_result.get("mean_next_pos_error_l2")
    mean_next_rot = eval_result.get("mean_next_rot_error_rad")
    if success:
        return "PASS", "Ground-truth episode succeeds in the eval env."
    if (
        mean_next_pos is not None
        and mean_next_rot is not None
        and float(mean_next_pos) < 0.01
        and float(mean_next_rot) < 0.01
    ):
        return "SUSPICIOUS", "Replay stays geometrically close to the dataset trajectory, but gripper/contact dynamics or success conditions still diverge."
    if mean_next is not None and mean_next < 0.10 and init_err < 0.10:
        return "SUSPICIOUS", "Trajectory stays close to the dataset state sequence but the task still does not complete."
    return "FAIL", "Ground-truth replay diverges materially or never reaches success in the eval env."


def write_outputs(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    actions_path = output_dir / "gt_replay_actions.json"
    report_path = output_dir / "gt_replay_report.md"
    actions_path.write_text(json.dumps(to_builtin(payload), indent=2))

    eval_result = payload["eval_replay"]
    stage, reason = stage_label(eval_result)
    collector = payload["collector_contract"]
    contracts = payload["runner_contract_replays"]
    lines = [
        "# Ground-Truth Replay Report",
        "",
        "## Inputs",
        f"- Dataset: `{payload['dataset_path']}`",
        f"- Collector config: `{payload['collector_config_path']}`",
        f"- Checkpoint config source: `{payload['checkpoint_path']}`",
        f"- Episode index: `{payload['episode_index']}`",
        f"- Task string: `{payload['task']}`",
        "",
        "## Eval Replay",
        f"- Conclusion: `{stage}`",
        f"- Reason: {reason}",
        f"- Steps replayed: `{eval_result['steps_replayed']}`",
        f"- Collector extra reset step: `{eval_result['collector_extra_reset_step']}`",
        f"- Initial state error: `total={eval_result['initial_state_error']['total_l2']:.6f}` `pos={eval_result['initial_state_error']['pos_l2']:.6f}` `rot={eval_result['initial_state_error']['rot_rad']:.6f}` `gripper={eval_result['initial_state_error']['gripper_l2']:.6f}`",
        f"- Mean current-state L2 error: `{eval_result['mean_current_state_error_l2']:.6f}`",
        f"- Mean next-state L2 error: `{eval_result['mean_next_state_error_l2']:.6f}`",
        f"- Mean current position error: `{eval_result['mean_current_pos_error_l2']:.6f}`",
        f"- Mean next position error: `{eval_result['mean_next_pos_error_l2']:.6f}`",
        f"- Mean current rotation error: `{eval_result['mean_current_rot_error_rad']:.6f}`",
        f"- Mean next rotation error: `{eval_result['mean_next_rot_error_rad']:.6f}`",
        f"- Reward sum: `{eval_result['reward_sum']:.6f}`",
        f"- Success: `{eval_result['success']}`",
        f"- Done: `{eval_result['done']}`",
        "",
        "## Contracts",
        f"- Collector scales: `pos={collector['translation_action_scale']}` `rot={collector['rotation_action_scale']}`",
    ]
    for contract in contracts:
        meta = contract["contract"]
        lines.extend(
            [
                f"- {meta['name']}: `mapping_mode={meta['mapping_mode']}` `pos={meta['pos_scale']}` `rot={meta['rot_scale']}` `init_states={meta['init_states']}`",
                f"  mean runner/collector pos ratio `{contract['mean_runner_to_collector_pos_norm_ratio']}` rot ratio `{contract['mean_runner_to_collector_rot_norm_ratio']}`",
            ]
        )
    lines.extend(
        [
            "",
            "## First 5 Replay Steps",
        ]
    )
    for row in eval_result["step_rows"][:5]:
        lines.append(
            f"- step `{row['step']}` frame `{row['frame_index']}` current_total `{row['current_state_error']['total_l2']:.6f}` next_total `{(row['next_state_error']['total_l2'] if row['next_state_error'] is not None else None)}` reward `{row['reward']:.6f}` success `{row['success']}`"
        )
    report_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-path", type=Path, required=True)
    ap.add_argument("--collector-config", type=Path, default=None)
    ap.add_argument("--runner-meta", type=Path, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=Path("logs"))
    ap.add_argument("--episode-index", type=int, default=0)
    ap.add_argument("--env-task", default="libero_ur5_cube_sorting")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--observation-height", type=int, default=None)
    ap.add_argument("--observation-width", type=int, default=None)
    ap.add_argument("--episode-length", type=int, default=180)
    ap.add_argument("--init-states", default=None)
    ap.add_argument("--control-mode", default="relative")
    ap.add_argument("--robot", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--collector-extra-reset-step", default="true")
    args = ap.parse_args()

    dataset_path = args.dataset_path.resolve()
    collector_config_path = (args.collector_config or discover_collector_config(dataset_path))
    checkpoint_path = (args.checkpoint or discover_checkpoint())
    if checkpoint_path is None:
        raise FileNotFoundError("Could not auto-discover a checkpoint. Pass --checkpoint explicitly.")
    collector_config = load_json(collector_config_path)
    collector_args = collector_config.get("args", {})
    runner_meta = load_json(args.runner_meta.resolve()) if args.runner_meta else {}

    episode = load_episode(dataset_path, args.episode_index)
    task_text = str(episode[0]["task"])

    seed = int(args.seed if args.seed is not None else collector_args.get("seed", 0))
    observation_height = int(args.observation_height or collector_args.get("observation_height", 256))
    observation_width = int(args.observation_width or collector_args.get("observation_width", 256))
    init_states = bool_from_maybe_string(
        args.init_states if args.init_states is not None else collector_args.get("init_states"),
        False,
    )
    robot = args.robot if args.robot is not None else collector_args.get("robot")
    collector_pos_scale = float(collector_args.get("translation_action_scale", 0.016))
    collector_rot_scale = float(collector_args.get("rotation_action_scale", 0.2))
    collector_extra_reset_step = bool_from_maybe_string(args.collector_extra_reset_step, True)

    eval_result = replay_eval_env(
        episode=episode,
        env_task=args.env_task,
        task_id=args.task_id,
        seed=seed,
        init_states=init_states,
        control_mode=args.control_mode,
        observation_height=observation_height,
        observation_width=observation_width,
        episode_length=args.episode_length,
        robot=robot,
        checkpoint=checkpoint_path.resolve(),
        max_steps=args.max_steps,
        collector_extra_reset_step=collector_extra_reset_step,
    )

    defaults_pre_patch = {
        "mapping_mode": "panda_absolute_next",
        "pos_scale": 0.012,
        "rot_scale": -0.05,
        "init_states": True,
        "delta_reference": "commanded",
        "align_frames": False,
        "gripper_threshold": 0.0,
    }
    defaults_post_patch = {
        "mapping_mode": "action_delta",
        "pos_scale": 0.016,
        "rot_scale": 0.2,
        "init_states": False,
        "delta_reference": "commanded",
        "align_frames": False,
        "gripper_threshold": 0.0,
    }
    contracts = [
        normalize_runner_contract("legacy_runner_defaults", runner_meta or defaults_pre_patch, defaults_pre_patch),
        normalize_runner_contract("current_runner_defaults", defaults_post_patch, defaults_post_patch),
    ]
    frame_align_rot = np.eye(3, dtype=np.float64)
    runner_contract_replays = [
        runner_contract_rows(episode, contract, frame_align_rot, collector_pos_scale, collector_rot_scale)
        for contract in contracts
    ]

    payload = {
        "dataset_path": dataset_path,
        "collector_config_path": collector_config_path.resolve() if collector_config_path else None,
        "checkpoint_path": checkpoint_path.resolve(),
        "episode_index": int(args.episode_index),
        "task": task_text,
        "collector_contract": {
            "translation_action_scale": collector_pos_scale,
            "rotation_action_scale": collector_rot_scale,
            "seed": seed,
            "observation_height": observation_height,
            "observation_width": observation_width,
            "init_states": init_states,
            "robot": robot,
        },
        "eval_replay": eval_result,
        "runner_contract_replays": runner_contract_replays,
    }
    write_outputs(args.output_dir.resolve(), payload)
    stage, reason = stage_label(eval_result)
    print(f"GT replay conclusion: {stage} - {reason}")
    print(f"JSON: {(args.output_dir.resolve() / 'gt_replay_actions.json')}")
    print(f"Markdown: {(args.output_dir.resolve() / 'gt_replay_report.md')}")


if __name__ == "__main__":
    main()
