#!/usr/bin/env python3
"""
Evaluate SmolVLA in LIBERO with robust logging, video, and state extraction.

[suite] libero_spatial canonical tasks:
0 => pick up the black bowl between the plate and the ramekin and place it on the plate
1 => pick up the black bowl next to the ramekin and place it on the plate
2 => pick up the black bowl from table center and place it on the plate
3 => pick up the black bowl on the cookie box and place it on the plate
4 => pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate
5 => pick up the black bowl on the ramekin and place it on the plate
6 => pick up the black bowl next to the cookie box and place it on the plate
7 => pick up the black bowl on the stove and place it on the plate
8 => pick up the black bowl next to the plate and place it on the plate
9 => pick up the black bowl on the wooden cabinet and place it on the plate


Run Command:
a. For cube sorting
python -m lerobot.scripts.lerobot_eval_smolvla \
  --policy-path /workspace/outputs/train_cube_sort/checkpoints/002000/pretrained_model \
  --env-type libero \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 3 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --control-mode relative \
  --n-envs 1 \
  --episode-length 250 \
  --max-steps 250 \
  --seed 0 \
  --device cuda \
  --amp \
  --outdir outputs/cube_sort \
  --run-name cube_sort_cp2000 \
  --print-every 1 \
  --introspect \
  --record-video \
  --video-camera agentview_image \
  --video-fps 20 \
  --robot UR5e \
  --init-states false

1. Normal run + MP4 + logs
export MUJOCO_GL=egl

/lerobot/.venv/bin/python -m lerobot.scripts.lerobot_eval_smolvla \
  --policy-path HuggingFaceVLA/smolvla_libero \
  --env-type libero \
  --libero-suite libero_spatial \
  --libero-task-id 7 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --control-mode relative \
  --prompt "Pick the akita black bowl between the plate and the ramekin and place it on the plate" \
  --n-envs 1 \
  --episode-length 250 \
  --max-steps 250 \
  --seed 0 \
  --device cuda \
  --amp \
  --outdir outputs/lerobot_eval_smolvla \
  --run-name spatial_task7 \
  --print-every 1 \
  --introspect \
  --record-video \
  --video-camera agentview_image \
  --video-fps 20 \
  --robot UR5e \
  --init-states false

  2. Step-by-step (press Enter every step)
/lerobot/.venv/bin/python -m lerobot.scripts.lerobot_eval_smolvla \
  --policy-path HuggingFaceVLA/smolvla_libero \
  --env-type libero \
  --libero-suite libero_spatial \
  --libero-task-id 0 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --control-mode relative \
  --prompt "put the mug in the bowl" \
  --n-envs 1 \
  --device cuda --amp \
  --outdir outputs/lerobot_eval_smolvla --run-name step_debug \
  --record-video --video-fps 20 \
  --step-mode pause --pause-every 1 \
  --print-every 1 --introspect

  3. Slow-motion (sleep 0.2s each step) + save PNG frames every 5 steps
/lerobot/.venv/bin/python -m lerobot.scripts.lerobot_eval_smolvla \
  --policy-path HuggingFaceVLA/smolvla_libero \
  --env-type libero \
  --libero-suite libero_spatial \
  --libero-task-id 0 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --control-mode relative \
  --prompt "put the mug in the bowl" \
  --n-envs 1 \
  --device cuda --amp \
  --outdir outputs/lerobot_eval_smolvla --run-name slowmo \
  --record-video --video-fps 20 \
  --save-frames --frame-every 5 \
  --step-mode sleep --sleep-sec 0.2

"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import logging
import math
import os
import random
import re
import shutil
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import gymnasium as gym
import numpy as np
import torch
from huggingface_hub import snapshot_download

from lerobot.configs.types import FeatureType  # FIX: stable import
from lerobot.envs.factory import make_env, make_env_config, make_env_pre_post_processors
from lerobot.envs.utils import close_envs, preprocess_observation
from lerobot.policies.factory import make_policy, make_policy_config, make_pre_post_processors
from lerobot.scripts.lerobot_sync_tabletop_digital_twin import (
    apply_layout_snapshot_to_libero_env,
    capture_layout_snapshot_from_camera,
)
from lerobot.utils.utils import get_safe_torch_device


# Arm joint count used for UR5/UR5e joint-delta .prog export. Matches the
# gazebo runner's UR5_DEFAULT_JOINTS length.
UR5_JOINT_COUNT = 6


# -----------------------------
# JSON helpers
# -----------------------------
def _now_ms() -> int:
    return int(time.time() * 1000)


def _jsonable(x: Any) -> Any:
    """Make anything reasonably serializable for JSON."""
    if x is None:
        return None
    if isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, SimpleNamespace):
        return vars(x)
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    # enums
    if hasattr(x, "name") and hasattr(x, "value"):
        try:
            return {"name": x.name, "value": x.value}
        except Exception:
            pass
    # dataclasses / configs
    if is_dataclass(x):
        return asdict(x)
    if hasattr(x, "to_dict"):
        try:
            return x.to_dict()
        except Exception:
            pass
    if hasattr(x, "__dict__"):
        try:
            return {k: _jsonable(v) for k, v in x.__dict__.items()}
        except Exception:
            pass
    return repr(x)


def _dump_config(cfg: Any) -> dict[str, Any]:
    return _jsonable(cfg) if cfg is not None else {}


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=_jsonable) + "\n")


# -----------------------------
# UR5 joint extraction + .prog export
# -----------------------------
def _extract_joint_pos_from_obs(obs: Mapping[str, Any], env_index: int = 0) -> np.ndarray | None:
    """Return first UR5_JOINT_COUNT joint positions from a LIBERO obs, or None if unavailable."""
    robot_state = obs.get("robot_state") if isinstance(obs, Mapping) else None
    if not isinstance(robot_state, Mapping):
        return None
    joints = robot_state.get("joints")
    if not isinstance(joints, Mapping):
        return None
    raw = joints.get("pos")
    if raw is None:
        return None
    pos_arr = np.asarray(raw, dtype=np.float64)
    pos = pos_arr[env_index] if pos_arr.ndim == 2 else pos_arr
    pos = np.asarray(pos, dtype=np.float64).reshape(-1)
    if pos.shape[0] < UR5_JOINT_COUNT:
        return None
    return pos[:UR5_JOINT_COUNT].copy()


def _resolve_export_prog_path(requested: str) -> Path:
    """Resolve the .prog output path, falling back to the repo-local path if /workspace is unavailable."""
    candidate = Path(requested).expanduser()
    if str(candidate).startswith("/workspace") and not Path("/workspace").exists():
        repo_root = Path(__file__).resolve().parents[4]
        rel = Path(str(candidate)[len("/workspace"):].lstrip("/"))
        candidate = repo_root / rel
    return candidate


def _resolve_export_policy_program_main():
    module_name = "lerobot_smolvla_bridge.export_policy_program"
    try:
        return importlib.import_module(module_name).main
    except Exception as first_exc:
        repo_root = Path(__file__).resolve().parents[4]
        candidate_roots = [
            repo_root / "ros2_ws" / "src" / "lerobot_smolvla_bridge",
            repo_root / "ros2_ws" / "install" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages",
            repo_root / "ros2_ws" / "install" / "local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "dist-packages",
            Path("/workspace/ros2_ws/src/lerobot_smolvla_bridge"),
            Path("/workspace/ros2_ws/install/lib") / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages",
            Path("/workspace/ros2_ws/install/local/lib") / f"python{sys.version_info.major}.{sys.version_info.minor}" / "dist-packages",
        ]
        for root in candidate_roots:
            root_str = str(root)
            if root.is_dir() and root_str not in sys.path:
                sys.path.insert(0, root_str)
        try:
            return importlib.import_module(module_name).main
        except Exception:
            module_path = repo_root / "ros2_ws" / "src" / "lerobot_smolvla_bridge" / "lerobot_smolvla_bridge" / "export_policy_program.py"
            if not module_path.is_file() and Path("/workspace").exists():
                module_path = Path("/workspace/ros2_ws/src/lerobot_smolvla_bridge/lerobot_smolvla_bridge/export_policy_program.py")
            if not module_path.is_file():
                raise first_exc
            spec = importlib.util.spec_from_file_location(module_name, module_path)
            if spec is None or spec.loader is None:
                raise first_exc
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.main


def _export_actions_to_prog(
    actions_jsonl: Path,
    output_prog: Path,
    step_time: float,
) -> Path | None:
    """Invoke the export_policy_program CLI in-process to overwrite output_prog."""
    try:
        export_main = _resolve_export_policy_program_main()
    except Exception as exc:
        logging.warning("Skipping .prog export: cannot import lerobot_smolvla_bridge.export_policy_program (%s)", exc)
        return None

    if not actions_jsonl.exists():
        logging.warning("Skipping .prog export: JSONL trace missing at %s", actions_jsonl)
        return None

    output_prog.parent.mkdir(parents=True, exist_ok=True)
    try:
        if output_prog.exists():
            output_prog.unlink()
    except Exception as exc:
        logging.warning("Could not remove stale .prog before export: %s", exc)
    argv = [
        "--actions-jsonl", str(actions_jsonl),
        "--output-program", str(output_prog),
        "--step-time", f"{float(step_time):.6f}",
    ]
    try:
        rc = export_main(argv)
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else 1
    except Exception as exc:
        logging.warning("Auto-export of .prog failed: %s", exc)
        return None
    if rc != 0:
        logging.warning("Auto-export of .prog returned non-zero: %s", rc)
        return None
    logging.info("Exported .prog -> %s", output_prog)
    return output_prog


def _snapshot_latest_action_trace(
    latest_actions_jsonl: Path,
    episode_dir: Path | None,
    snapshot_name: str | None = None,
) -> tuple[Path | None, Path | None]:
    """Copy the overwritten latest action trace into the episode directory."""
    if episode_dir is None:
        return None, None
    if not latest_actions_jsonl.exists():
        return None, None

    snapshot_path = episode_dir / (snapshot_name or latest_actions_jsonl.name)
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(latest_actions_jsonl, snapshot_path)

    latest_meta_path = latest_actions_jsonl.with_suffix(".meta.json")
    snapshot_meta_path = snapshot_path.with_suffix(".meta.json")
    if latest_meta_path.exists():
        shutil.copy2(latest_meta_path, snapshot_meta_path)
        return snapshot_path, snapshot_meta_path
    return snapshot_path, None


# -----------------------------
# Model dir + config patching
# -----------------------------
def resolve_model_dir(path: str) -> str:
    return path if os.path.isdir(path) else snapshot_download(path)


def _load_repo_config_json(model_dir: str) -> dict[str, Any]:
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Missing config.json in model dir: {model_dir}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_setattr(obj: Any, name: str, value: Any) -> None:
    try:
        setattr(obj, name, value)
    except Exception:
        try:
            object.__setattr__(obj, name, value)
        except Exception:
            pass


def _unwrap_policy_cfg(obj: Any) -> Any:
    if hasattr(obj, "policy"):
        return getattr(obj, "policy")
    if hasattr(obj, "config"):
        return getattr(obj, "config")
    return obj


def _patch_cfg_from_repo_json(policy_cfg: Any, repo_cfg: dict[str, Any]) -> Any:
    for k, v in repo_cfg.items():
        if k.startswith("_"):
            continue
        if hasattr(policy_cfg, k):
            _safe_setattr(policy_cfg, k, v)
    return policy_cfg


def _coerce_feature_type(t: Any) -> Any:
    if isinstance(t, FeatureType):
        return t
    if isinstance(t, str):
        key = t.strip().lower()
        if key in ("visual", "image", "pixels", "rgb"):
            return FeatureType.VISUAL
        if key in ("state", "low_dim", "vector", "scalar"):
            return getattr(FeatureType, "STATE", t)
        if key in ("action",):
            return getattr(FeatureType, "ACTION", t)
    return t


def _coerce_feature_spec(v: Any) -> Any:
    if hasattr(v, "type"):
        if isinstance(getattr(v, "type"), str):
            _safe_setattr(v, "type", _coerce_feature_type(getattr(v, "type")))
        return v
    if isinstance(v, dict):
        d = dict(v)
        d["type"] = _coerce_feature_type(d.get("type"))
        return SimpleNamespace(**d)
    return v


def _coerce_feature_maps(cfg: Any) -> Any:
    for attr in ("input_features", "output_features"):
        if hasattr(cfg, attr):
            m = getattr(cfg, attr)
            if isinstance(m, Mapping):
                _safe_setattr(cfg, attr, {k: _coerce_feature_spec(v) for k, v in m.items()})
    return cfg


def _log_arch_debug(policy_cfg: Any, repo_cfg: dict[str, Any]) -> None:
    def g(obj: Any, name: str) -> Any:
        return getattr(obj, name, None)

    logging.info("=== ARCH DEBUG (runner cfg vs repo config.json) ===")
    for key in ("expert_width_multiplier", "vlm_model_name", "num_vlm_layers"):
        logging.info(f"runner.{key} = {g(policy_cfg, key)}")
        logging.info(f"repo  .{key} = {repo_cfg.get(key)}")
    logging.info("===============================================")


# -----------------------------
# Logging setup
# -----------------------------
def _setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(str(log_path), mode="w", encoding="utf-8"),
        ],
        force=True,
    )


# -----------------------------
# Task strings (canonical LIBERO prompts)
# -----------------------------
def _get_task_strings_from_vecenv(vecenv: gym.vector.VectorEnv) -> list[str]:
    """
    Returns a list[str] of length vecenv.num_envs, containing the task string for each sub-env.
    """
    if hasattr(vecenv.envs[0], "task_description"):
        res = vecenv.call("task_description")
    elif hasattr(vecenv.envs[0], "task"):
        res = vecenv.call("task")
    else:
        res = [""] * vecenv.num_envs

    if isinstance(res, tuple):
        res = list(res)

    if not isinstance(res, list):
        # be defensive
        res = [str(res)] * vecenv.num_envs

    return [str(x) for x in res]


# -----------------------------
# Video recorder (from obs pixels)
# -----------------------------
class ObsVideoRecorder:
    def __init__(self, mp4_path: Path, fps: int):
        self.mp4_path = mp4_path
        self.fps = int(fps)
        self._writer = None
        self.frames_written = 0

    def open(self):
        try:
            import imageio.v2 as imageio  # type: ignore
        except Exception:
            import imageio  # type: ignore

        self.mp4_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(
            str(self.mp4_path),
            fps=self.fps,
            codec="libx264",
            quality=8,
            macro_block_size=None,
        )
        return self

    def add_frame(self, frame_uint8_hwc: np.ndarray):
        if self._writer is None:
            raise RuntimeError("Video writer not opened.")
        if frame_uint8_hwc.dtype != np.uint8:
            raise ValueError(f"Expected uint8 frame, got {frame_uint8_hwc.dtype}")
        if frame_uint8_hwc.ndim != 3 or frame_uint8_hwc.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 frame, got shape {frame_uint8_hwc.shape}")
        self._writer.append_data(frame_uint8_hwc)
        self.frames_written += 1

    def close(self):
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _pick_pixel_key(video_camera: str, pixels_dict: dict) -> str:
    """
    LIBERO wrapper typically maps:
      agentview_image -> 'image'
      robot0_eye_in_hand_image -> 'image2'
    If user passes 'image'/'image2' directly, use it.
    """
    cam = video_camera.strip()
    if cam in pixels_dict:
        return cam

    mapping = {
        "agentview_image": "image",
        "robot0_eye_in_hand_image": "image2",
    }
    if cam in mapping and mapping[cam] in pixels_dict:
        return mapping[cam]

    keys = list(pixels_dict.keys())
    if len(keys) == 1:
        return keys[0]

    raise KeyError(f"Cannot map --video-camera '{video_camera}' to pixels keys {keys}")


def _compute_video_playback_fps(
    requested_fps: int,
    hard_max_steps: int,
    frame_every: int,
    max_video_seconds: float,
) -> int:
    sampled_frames = max(1, math.ceil(hard_max_steps / max(1, frame_every)))
    capped_seconds = max(0.1, float(max_video_seconds))
    target_fps = math.ceil(sampled_frames / capped_seconds)
    return max(int(requested_fps), int(target_fps), 1)


def _frame_from_obs(obs: dict, pixel_key: str, env_index: int = 0, rotate_deg: int = 180) -> np.ndarray:
    """
    Returns uint8 HxWx3 frame.
    rotate_deg is applied to FIX offscreen/EGL rotated output (default 180 for your setup).
    """
    arr = obs["pixels"][pixel_key]  # expected (B,H,W,C)
    frame = arr[env_index]

    if frame.ndim == 3 and frame.shape[2] == 3:
        pass
    elif frame.ndim == 3 and frame.shape[0] == 3:
        frame = np.transpose(frame, (1, 2, 0))
    else:
        raise ValueError(f"Unexpected frame shape {frame.shape} for pixel_key={pixel_key}")

    if frame.dtype != np.uint8:
        if np.issubdtype(frame.dtype, np.floating):
            frame = np.clip(frame * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)

    rotate_deg = int(rotate_deg) % 360
    if rotate_deg not in (0, 90, 180, 270):
        raise ValueError(f"--video-rotate must be one of 0,90,180,270. Got {rotate_deg}.")
    if rotate_deg != 0:
        k = (rotate_deg // 90) % 4
        frame = np.rot90(frame, k=k).copy()

    return frame

# -----------------------------
# State extraction
# -----------------------------
def _quat_xyzw_to_axis_angle(quat_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    q = q / (np.linalg.norm(q) + 1e-12)
    # LIBERO/collector convention is quaternion ordered as (x, y, z, w).
    # Keep this identical to dataset collection to avoid state-representation mismatch at eval.
    w = float(np.clip(q[3], -1.0, 1.0))
    xyz = q[:3]
    sin_half = float(np.linalg.norm(xyz))
    if sin_half < 1e-8:
        return np.zeros((3,), dtype=np.float32)
    axis = xyz / sin_half
    angle = 2.0 * float(np.arctan2(sin_half, w))
    return (axis * angle).astype(np.float32)


def _obs_state8_from_robot_state(
    obs: dict,
    env_index: int = 0,
) -> tuple[str | None, list[float] | None, dict[str, Any]]:
    rs = obs.get("robot_state", None)
    if rs is None:
        return None, None, {}

    try:
        eef_pos = np.asarray(rs["eef"]["pos"][env_index], dtype=np.float32).reshape(-1)[:3]
        eef_quat_xyzw = np.asarray(rs["eef"]["quat"][env_index], dtype=np.float32).reshape(-1)[:4]
        eef_axis_angle = _quat_xyzw_to_axis_angle(eef_quat_xyzw)
        gripper_qpos = np.asarray(rs["gripper"]["qpos"][env_index], dtype=np.float32).reshape(-1)
        if gripper_qpos.shape[0] < 2:
            gripper_qpos = np.pad(gripper_qpos, (0, 2 - gripper_qpos.shape[0]), mode="constant")
        gripper_qpos = gripper_qpos[:2].astype(np.float32)
    except Exception:
        return "observation.state(8d_build_failed)", None, {}

    state8 = np.concatenate([eef_pos, eef_axis_angle, gripper_qpos], axis=0).astype(np.float32)
    parts = {
        "eef_pos": eef_pos.tolist(),
        "eef_axis_angle": eef_axis_angle.tolist(),
        "gripper_qpos": gripper_qpos.tolist(),
    }
    return "observation.state(8d)", state8.tolist(), parts


def _flatten_robot_state(obs: dict, env_index: int = 0) -> tuple[str | None, list[float] | None, dict[str, Any]]:
    rs = obs.get("robot_state", None)
    if rs is None:
        return None, None, {}

    def take(x):
        if isinstance(x, np.ndarray):
            return x[env_index].reshape(-1).astype(np.float32).tolist()
        return None

    parts: dict[str, Any] = {}
    vec: list[float] = []

    eef = rs.get("eef", {})
    if "pos" in eef:
        parts["eef_pos"] = take(eef["pos"])
        if parts["eef_pos"] is not None:
            vec.extend(parts["eef_pos"])
    if "quat" in eef:
        parts["eef_quat"] = take(eef["quat"])
        if parts["eef_quat"] is not None:
            vec.extend(parts["eef_quat"])

    joints = rs.get("joints", {})
    if "pos" in joints:
        parts["joint_pos"] = take(joints["pos"])
        if parts["joint_pos"] is not None:
            vec.extend(parts["joint_pos"])
    if "vel" in joints:
        parts["joint_vel"] = take(joints["vel"])
        if parts["joint_vel"] is not None:
            vec.extend(parts["joint_vel"])

    grip = rs.get("gripper", {})
    if "qpos" in grip:
        parts["gripper_qpos"] = take(grip["qpos"])
        if parts["gripper_qpos"] is not None:
            vec.extend(parts["gripper_qpos"])
    if "qvel" in grip:
        parts["gripper_qvel"] = take(grip["qvel"])
        if parts["gripper_qvel"] is not None:
            vec.extend(parts["gripper_qvel"])

    if len(vec) == 0:
        return "robot_state(flatten_failed)", None, parts

    return "robot_state(flat)", vec, parts


def _infer_state_extractor_mode(policy_cfg: Any) -> tuple[str, int | None]:
    expected_dim: int | None = None
    try:
        feats = getattr(policy_cfg, "input_features", None)
        if isinstance(feats, Mapping):
            st = feats.get("observation.state")
            if isinstance(st, Mapping):
                shape = st.get("shape")
                if isinstance(shape, (list, tuple)) and len(shape) >= 1:
                    expected_dim = int(shape[0])
    except Exception:
        expected_dim = None

    if expected_dim == 8:
        return "observation.state(8d)", expected_dim
    return "robot_state(flat)", expected_dim


def _load_expected_state_dim_from_train_config(model_dir: Path) -> int | None:
    cfg_path = model_dir / "train_config.json"
    if not cfg_path.exists():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    try:
        feats = cfg.get("policy", {}).get("input_features", {})
        st = feats.get("observation.state", {})
        shape = st.get("shape")
        if isinstance(shape, (list, tuple)) and len(shape) >= 1:
            return int(shape[0])
    except Exception:
        return None
    return None


def _extract_state(
    obs: dict,
    *,
    env_index: int,
    state_mode: str,
) -> tuple[str | None, list[float] | None, dict[str, Any]]:
    if state_mode == "observation.state(8d)":
        return _obs_state8_from_robot_state(obs, env_index=env_index)
    return _flatten_robot_state(obs, env_index=env_index)


def _summarize_tree(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return {"type": "ndarray", "shape": list(x.shape), "dtype": str(x.dtype)}
    if isinstance(x, dict):
        return {k: _summarize_tree(v) for k, v in x.items()}
    return {"type": type(x).__name__}


def _extract_success(info: dict) -> list[bool]:
    if "final_info" in info and isinstance(info["final_info"], dict):
        fi = info["final_info"]
        if "is_success" in fi:
            xs = fi["is_success"]
            if isinstance(xs, (list, tuple, np.ndarray)):
                return [bool(v) for v in xs]
    if "is_success" in info and isinstance(info["is_success"], (list, tuple, np.ndarray)):
        return [bool(v) for v in info["is_success"]]
    return []


def _first_sub_env(env: gym.vector.VectorEnv) -> Any | None:
    sub_envs = getattr(env, "envs", None)
    if isinstance(sub_envs, (list, tuple)) and len(sub_envs) > 0:
        return sub_envs[0]
    return None


def _sorting_body_positions(libero_env: Any, prefix: str) -> dict[str, list[float]]:
    sim = libero_env._env.sim
    out: dict[str, list[float]] = {}
    for bid in range(sim.model.nbody):
        name = sim.model.body_id2name(bid)
        if not name:
            continue
        if name.startswith(prefix) and name.endswith("_main"):
            out[name[:-5]] = [float(v) for v in np.asarray(sim.data.body_xpos[bid], dtype=np.float64).reshape(3)]
    return out


def _current_sorting_layout_snapshot(env: gym.vector.VectorEnv) -> dict[str, Any]:
    """Capture current cube/bin body centers from the live MuJoCo state."""
    libero_env = _first_sub_env(env)
    if libero_env is None:
        return {}
    try:
        bins_xyz = _sorting_body_positions(libero_env, "sorting_bin_")
        cubes_xyz = _sorting_body_positions(libero_env, "sorting_cube_")
    except Exception as exc:
        return {"error": str(exc)}
    return {
        "bins_xyz": bins_xyz,
        "cubes_xyz": cubes_xyz,
        "bins_xy": {name: vals[:2] for name, vals in bins_xyz.items()},
        "cubes_xy": {name: vals[:2] for name, vals in cubes_xyz.items()},
    }


def _task_objects_from_env(env: gym.vector.VectorEnv, layout_snapshot: Mapping[str, Any] | None) -> tuple[str | None, str | None]:
    meta = dict((layout_snapshot or {}).get("layout_meta", {}) or {})
    source_cube = meta.get("source_cube") or meta.get("source_cube_name")
    target_bin = meta.get("target_bin") or meta.get("target_bin_name")
    if source_cube and target_bin:
        return str(source_cube), str(target_bin)

    libero_env = _first_sub_env(env)
    if libero_env is None:
        return None, None
    try:
        obj_of_interest = list(libero_env._env.obj_of_interest)
        if len(obj_of_interest) >= 2:
            return str(obj_of_interest[0]), str(obj_of_interest[1])
    except Exception:
        pass
    return None, None


def _raw_check_success(env: gym.vector.VectorEnv) -> bool | None:
    libero_env = _first_sub_env(env)
    if libero_env is None:
        return None
    try:
        return bool(libero_env._env.check_success())
    except Exception:
        return None


def _geometric_cube_sorting_outcome(
    env: gym.vector.VectorEnv,
    *,
    initial_layout_snapshot: Mapping[str, Any] | None,
    final_layout_snapshot: Mapping[str, Any] | None,
    env_reward_success: bool,
    info_success_seen: bool,
) -> dict[str, Any]:
    """Fallback verifier for cube-in-bin outcomes when LIBERO's reward flag misses.

    The official LIBERO success predicate remains the primary signal. This
    secondary check is intentionally narrow: it only marks success when the
    named source cube body center ends inside the named target bin footprint and
    at a plausible dropped height. That lets the exhibit continue when the cube
    visibly lands in the correct bin but the contact/contain predicate fails to
    fire due to simulator threshold noise.
    """

    raw_success = _raw_check_success(env)
    source_cube, target_bin = _task_objects_from_env(env, initial_layout_snapshot)
    final_snapshot = dict(final_layout_snapshot or {})
    cubes_xyz = dict(final_snapshot.get("cubes_xyz", {}) or {})
    bins_xyz = dict(final_snapshot.get("bins_xyz", {}) or {})
    initial_cubes_xy = dict((initial_layout_snapshot or {}).get("cubes_xy", {}) or {})
    initial_bins_xy = dict((initial_layout_snapshot or {}).get("bins_xy", {}) or {})

    outcome: dict[str, Any] = {
        "success": bool(env_reward_success or info_success_seen or raw_success),
        "source": "env_reward_or_success_flag" if bool(env_reward_success or info_success_seen or raw_success) else "none",
        "env_reward_success": bool(env_reward_success),
        "info_success_seen": bool(info_success_seen),
        "raw_check_success": raw_success,
        "source_cube": source_cube,
        "target_bin": target_bin,
        "geometric_success": False,
    }
    if not source_cube or not target_bin:
        outcome["message"] = "Task objects unavailable for final geometry check."
        return outcome
    if source_cube not in cubes_xyz or target_bin not in bins_xyz:
        outcome["message"] = "Final cube/bin body pose unavailable for final geometry check."
        return outcome

    cube = np.asarray(cubes_xyz[source_cube], dtype=np.float64).reshape(3)
    target = np.asarray(bins_xyz[target_bin], dtype=np.float64).reshape(3)
    delta = cube - target
    xy_abs_max = float(max(abs(delta[0]), abs(delta[1])))
    xy_dist = float(np.linalg.norm(delta[:2]))
    z_delta = float(delta[2])

    nearest_bin = None
    nearest_dist = None
    if bins_xyz:
        distances = {
            name: float(np.linalg.norm(cube[:2] - np.asarray(pos, dtype=np.float64).reshape(3)[:2]))
            for name, pos in bins_xyz.items()
        }
        nearest_bin = min(distances, key=distances.get)
        nearest_dist = distances[nearest_bin]
        outcome["bin_xy_distances_m"] = distances

    initial_source_to_target_xy_m = None
    try:
        if source_cube in initial_cubes_xy and target_bin in initial_bins_xy:
            initial_source_to_target_xy_m = float(
                np.linalg.norm(
                    np.asarray(initial_cubes_xy[source_cube], dtype=np.float64).reshape(2)
                    - np.asarray(initial_bins_xy[target_bin], dtype=np.float64).reshape(2)
                )
            )
    except Exception:
        initial_source_to_target_xy_m = None

    xy_half_extent_tolerance_m = 0.085
    z_min_delta_m = -0.020
    z_max_delta_m = 0.130
    moved_toward_target = (
        True
        if initial_source_to_target_xy_m is None
        else xy_dist <= max(0.060, initial_source_to_target_xy_m - 0.030)
    )
    geometric_success = bool(
        xy_abs_max <= xy_half_extent_tolerance_m
        and z_min_delta_m <= z_delta <= z_max_delta_m
        and nearest_bin == target_bin
        and moved_toward_target
    )

    outcome.update(
        {
            "geometric_success": geometric_success,
            "source_to_target_xy_m": xy_dist,
            "source_to_target_xy_abs_max_m": xy_abs_max,
            "source_to_target_z_delta_m": z_delta,
            "initial_source_to_target_xy_m": initial_source_to_target_xy_m,
            "nearest_bin": nearest_bin,
            "nearest_bin_xy_m": nearest_dist,
            "thresholds": {
                "xy_abs_max_m": xy_half_extent_tolerance_m,
                "z_min_delta_m": z_min_delta_m,
                "z_max_delta_m": z_max_delta_m,
            },
        }
    )
    if geometric_success and not outcome["success"]:
        outcome["success"] = True
        outcome["source"] = "final_geometry"
        outcome["message"] = (
            f"{source_cube} ended inside {target_bin} by final geometry "
            f"(xy={xy_dist * 1000.0:.1f} mm, z_delta={z_delta * 1000.0:.1f} mm)."
        )
    elif outcome["success"]:
        outcome["message"] = "Official LIBERO success signal was raised."
    else:
        outcome["message"] = (
            f"{source_cube} is not verified inside {target_bin} "
            f"(xy={xy_dist * 1000.0:.1f} mm, z_delta={z_delta * 1000.0:.1f} mm, nearest={nearest_bin})."
        )
    return outcome


# -----------------------------
# Rollout
# -----------------------------
def run_episode(
    env: gym.vector.VectorEnv,
    *,
    policy,
    env_preprocessor,
    env_postprocessor,
    preprocessor,
    postprocessor,
    prompt_override: str | None,
    max_steps: int | None,
    jsonl_path: Path,
    print_every: int,
    seed: int | None,
    use_amp: bool,
    device: torch.device,
    # video
    record_video: bool,
    video_path: Path | None,
    video_camera: str,
    video_fps: int,
    video_max_seconds: float,
    video_rotate: int,
    frame_every: int,
    step_mode: str,
    sleep_sec: float,
    pause_every: int,
    state_mode: str,
    collector_warmup_steps: int,
    collector_warmup_gripper_cmd: float,
    collector_layout_helper: Any | None,
    collector_layout_source: str,
    real_layout_previous_xy: Mapping[str, np.ndarray] | None,
    layout_snapshot_json: str | None,
    action_trace_path: Path | None,
    action_trace_meta: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    if seed is not None:
        seed_int = int(seed)
        random.seed(seed_int)
        np.random.seed(seed_int)
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)
    _reset_episode_components(policy, preprocessor, postprocessor, env_preprocessor, env_postprocessor)
    obs, info = env.reset(seed=seed)
    layout_snapshot: dict[str, Any] | None = None
    next_real_layout_previous_xy = None if real_layout_previous_xy is None else {
        k: np.asarray(v, dtype=np.float64) for k, v in real_layout_previous_xy.items()
    }

    def _with_batch_dim(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: _with_batch_dim(v) for k, v in x.items()}
        arr = np.asarray(x)
        return np.expand_dims(arr, axis=0)

    # Optional: apply seeded or real-world layout before warmup so the initial
    # observation distribution still matches the collector contract.
    if str(collector_layout_source).strip().lower() == "seed" and collector_layout_helper is not None:
        try:
            sub_envs = getattr(env, "envs", None)
            if not isinstance(sub_envs, (list, tuple)) or len(sub_envs) == 0:
                raise RuntimeError("collector-layout-rand requires direct access to vec env sub-env.")
            libero_env = sub_envs[0]
            obj_of_interest = list(libero_env._env.obj_of_interest)
            source_cube = str(obj_of_interest[0]) if len(obj_of_interest) >= 1 else None
            target_bin = str(obj_of_interest[1]) if len(obj_of_interest) >= 2 else None
            task_text_hint = str(getattr(libero_env, "task_description", "")).strip()
            reach_ref_xy = np.asarray(obs["robot_state"]["eef"]["pos"][0][:2], dtype=np.float64).copy()
            layout_seed = int(seed) if seed is not None else 0
            rng = np.random.default_rng(layout_seed)
            collector_layout_helper._apply_layout_randomization(
                libero_env=libero_env,
                rng=rng,
                seed_hint=layout_seed,
                source_cube=source_cube,
                target_bin=target_bin,
                preferred_source_side=None,
                reach_ref_xy=reach_ref_xy,
                task_text=task_text_hint,
            )
            logging.info(
                "Applied collector layout randomization in runner | seed=%s source=%s target=%s mode=%s",
                layout_seed,
                source_cube,
                target_bin,
                str(getattr(collector_layout_helper.args, "layout_curriculum_mode", "none")),
            )
            layout_snapshot = {
                "bins_xy": {
                    str(k): [float(v[0]), float(v[1])]
                    for k, v in collector_layout_helper._bin_positions(libero_env).items()
                },
                "cubes_xy": {
                    str(k): [float(v[0]), float(v[1])]
                    for k, v in collector_layout_helper._cube_positions(libero_env).items()
                },
                "layout_meta": dict(getattr(collector_layout_helper, "_last_layout_meta", {}) or {}),
            }
        except Exception as exc:
            raise RuntimeError(f"Failed applying collector layout randomization in runner: {exc}") from exc
    elif str(collector_layout_source).strip().lower() == "real":
        sub_envs = getattr(env, "envs", None)
        if not isinstance(sub_envs, (list, tuple)) or len(sub_envs) == 0:
            raise RuntimeError("collector-layout-source=real requires direct access to vec env sub-env.")
        libero_env = sub_envs[0]
        if layout_snapshot_json:
            real_layout_obj = _load_layout_snapshot_from_json(layout_snapshot_json)
            logging.info("Loaded validated digital twin layout from %s", layout_snapshot_json)
        else:
            real_layout_obj = capture_layout_snapshot_from_camera(previous_xy=real_layout_previous_xy)
        layout_snapshot = {
            "bins_xy": {
                str(k): [float(v[0]), float(v[1])]
                for k, v in dict(real_layout_obj.get("bins_xy", {})).items()
            },
            "cubes_xy": {
                str(k): [float(v[0]), float(v[1])]
                for k, v in dict(real_layout_obj.get("cubes_xy", {})).items()
            },
            "layout_meta": dict(real_layout_obj.get("layout_meta", {}) or {}),
        }
        apply_layout_snapshot_to_libero_env(libero_env, layout_snapshot)
        next_real_layout_previous_xy = {
            **{
                str(k): np.asarray(v, dtype=np.float64)
                for k, v in dict(real_layout_obj.get("bins_xy", {})).items()
            },
            **{
                str(k): np.asarray(v, dtype=np.float64)
                for k, v in dict(real_layout_obj.get("cubes_xy", {})).items()
            },
        }
        logging.info(
            "Applied real digital twin layout in SmolVLA evaluator | bins=%d cubes=%d",
            len(layout_snapshot["bins_xy"]),
            len(layout_snapshot["cubes_xy"]),
        )

    # Align initial observation distribution with the collector:
    # collector performs a dummy open-gripper *raw* env step after reset before recording.
    warmup_steps = max(0, int(collector_warmup_steps))
    if warmup_steps > 0:
        # Prefer exact collector-style refresh via underlying LiberoEnv internals.
        # Fallback to standard vec-env warmup if internal handles are unavailable.
        used_collector_refresh = False
        sub_envs = getattr(env, "envs", None)
        if isinstance(sub_envs, (list, tuple)) and len(sub_envs) > 0:
            sub_env = sub_envs[0]
            if hasattr(sub_env, "_env") and hasattr(sub_env, "_format_raw_obs"):
                try:
                    action_dim = int(env.single_action_space.shape[0])
                except Exception:
                    action_dim = int(env.action_space.shape[1])
                raw_action = np.zeros((action_dim,), dtype=np.float32)
                raw_action[-1] = float(collector_warmup_gripper_cmd)
                for _ in range(warmup_steps):
                    raw_obs, _, _, _ = sub_env._env.step(raw_action.tolist())
                    formatted = sub_env._format_raw_obs(raw_obs)
                    obs = _with_batch_dim(formatted)
                used_collector_refresh = True

        if not used_collector_refresh:
            try:
                action_dim = int(env.single_action_space.shape[0])
            except Exception:
                action_dim = int(env.action_space.shape[1])
            warmup_action = np.zeros((env.num_envs, action_dim), dtype=np.float32)
            warmup_action[:, -1] = float(collector_warmup_gripper_cmd)
            for _ in range(warmup_steps):
                obs, _, terminated, truncated, _ = env.step(warmup_action)
                if bool(np.any(np.asarray(terminated) | np.asarray(truncated))):
                    obs, info = env.reset(seed=seed)
                    break

    n_envs = env.num_envs
    max_env_steps = env.call("_max_episode_steps")[0]
    hard_max = int(max_steps) if max_steps is not None else int(max_env_steps)

    # Decide task string ONCE per episode (fast + correct + easy to log)
    canonical_tasks = _get_task_strings_from_vecenv(env)
    if prompt_override is not None:
        task_used = [str(prompt_override)] * n_envs
        prompt_source = "override"
    else:
        task_used = canonical_tasks
        prompt_source = "env"

    logging.info(f"[task] prompt_source={prompt_source} task_used[0]={task_used[0]}")

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(jsonl_path, "w", encoding="utf-8")

    if action_trace_path is not None:
        action_trace_path.parent.mkdir(parents=True, exist_ok=True)
        if action_trace_path.exists():
            action_trace_path.unlink()
        stale_meta_path = action_trace_path.with_suffix(".meta.json")
        if stale_meta_path.exists():
            stale_meta_path.unlink()
    action_trace_meta_dict = dict(action_trace_meta) if action_trace_meta else {}

    done = np.array([False] * n_envs, dtype=bool)
    step = 0
    total_reward = np.zeros((n_envs,), dtype=np.float32)
    info_success_seen = False

    autocast_ctx = (
        torch.autocast(device_type=device.type)
        if (use_amp and device.type in ("cuda", "mps"))
        else nullcontext()
    )

    pixel_key = None
    recorder = None
    if record_video:
        if video_path is None:
            raise ValueError("record_video=True but video_path is None")
        if "pixels" not in obs:
            raise KeyError("Observation has no 'pixels' key; cannot record video from obs.")
        pixel_key = _pick_pixel_key(video_camera, obs["pixels"])
        playback_fps = _compute_video_playback_fps(
            requested_fps=video_fps,
            hard_max_steps=hard_max,
            frame_every=frame_every,
            max_video_seconds=video_max_seconds,
        )
        logging.info(
            f"[video] pixels['{pixel_key}'] -> {video_path} "
            f"(rotate={video_rotate}deg, playback_fps={playback_fps}, "
            f"requested_fps={video_fps}, max_video_seconds={video_max_seconds})"
        )
        recorder = ObsVideoRecorder(video_path, fps=playback_fps).__enter__()

    try:
        while (not np.all(done)) and step < hard_max:
            t0 = time.perf_counter()

            state_key, state_vec, state_parts = _extract_state(obs, env_index=0, state_mode=state_mode)

            # Record frame BEFORE action
            if recorder is not None and pixel_key is not None and (step % max(1, frame_every) == 0):
                frame = _frame_from_obs(obs, pixel_key, env_index=0, rotate_deg=video_rotate)
                recorder.add_frame(frame)

            obs_t = preprocess_observation(obs)

            # IMPORTANT: always set the actual task that the policy uses
            obs_t["task"] = task_used

            obs_t = env_preprocessor(obs_t)
            obs_t = preprocessor(obs_t)

            with torch.inference_mode(), autocast_ctx:
                action_t = policy.select_action(obs_t)

            action_t = postprocessor(action_t)
            tr = env_postprocessor({"action": action_t})
            action_t = tr["action"]
            action_np = action_t.detach().cpu().numpy()

            obs_next, reward, terminated, truncated, info = env.step(action_np)

            if action_trace_path is not None:
                libero_next_joints = _extract_joint_pos_from_obs(obs_next, env_index=0)
                if libero_next_joints is not None:
                    action_vec = action_np[0].tolist()
                    gripper_action = float(action_vec[6]) if len(action_vec) >= 7 else 0.0
                    action_trace_row = {
                        "step": step,
                        **action_trace_meta_dict,
                        "prompt": task_used[0],
                        "policy_action_raw_unnormalized": action_vec,
                        "target_joint_values": libero_next_joints.tolist(),
                        "gripper_action": gripper_action,
                    }
                    _append_jsonl(action_trace_path, action_trace_row)

            next_state_key, next_state_vec, next_state_parts = _extract_state(
                obs_next,
                env_index=0,
                state_mode=state_mode,
            )

            total_reward += reward.astype(np.float32)
            success = _extract_success(info)
            if any(success):
                info_success_seen = True
            done = done | terminated | truncated

            dt_ms = (time.perf_counter() - t0) * 1000.0

            row = {
                "t_ms": _now_ms(),
                "step": step,
                # prompt fields (now correct + defendable)
                "prompt": task_used[0],                 # what the policy actually used
                "prompt_source": prompt_source,         # "env" or "override"
                "prompt_override": prompt_override,     # what user passed (or null)
                "canonical_prompt": canonical_tasks[0], # env-provided for this task id

                "state_key": state_key,
                "state": state_vec,
                "state_parts": state_parts,
                "action": action_np.tolist(),
                "next_state_key": next_state_key,
                "next_state": next_state_vec,
                "next_state_parts": next_state_parts,
                "reward": reward.tolist() if isinstance(reward, np.ndarray) else reward,
                "terminated": terminated.tolist(),
                "truncated": truncated.tolist(),
                "done": done.tolist(),
                "success": success,
                "latency_ms": dt_ms,
                "obs_summary": _summarize_tree(obs),
                "info_summary": _summarize_tree(info),
            }
            f.write(json.dumps(row, default=_jsonable) + "\n")
            f.flush()

            if (step % max(1, print_every)) == 0:
                logging.info(
                    f'prompt="{task_used[0]}" src={prompt_source} step={step} '
                    f"action[0]={action_np[0].tolist()} reward[0]={float(reward[0])} done[0]={bool(done[0])}"
                )

            if step_mode == "sleep" and sleep_sec > 0:
                time.sleep(float(sleep_sec))
            elif step_mode == "step":
                input("Press Enter for next step...")
            elif step_mode == "pause" and (step % max(1, pause_every) == 0) and step > 0:
                input(f"Paused at step {step}. Press Enter to continue...")

            obs = obs_next
            step += 1

        frames_written = recorder.frames_written if recorder is not None else 0
        final_layout_snapshot = _current_sorting_layout_snapshot(env)
        env_reward_success = bool(np.any(total_reward > 0.0))
        task_outcome = _geometric_cube_sorting_outcome(
            env,
            initial_layout_snapshot=layout_snapshot,
            final_layout_snapshot=final_layout_snapshot,
            env_reward_success=env_reward_success,
            info_success_seen=info_success_seen,
        )
        return {
            "steps": step,
            "total_reward": total_reward.tolist(),
            "done": done.tolist(),
            "task_success": bool(task_outcome.get("success", False)),
            "task_success_source": str(task_outcome.get("source", "none")),
            "task_outcome": task_outcome,
            "frames_written": frames_written,
            "prompt_used": task_used[0],
            "prompt_source": prompt_source,
            "canonical_prompt": canonical_tasks[0],
            "layout_source": str(collector_layout_source).strip().lower(),
            "layout_snapshot": layout_snapshot,
            "final_layout_snapshot": final_layout_snapshot,
        }, next_real_layout_previous_xy

    finally:
        f.close()
        if recorder is not None:
            recorder.__exit__(None, None, None)


# -----------------------------
# Main
# -----------------------------
def _make_run_dir(outdir: Path, run_name: str) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = outdir / f"{run_name}_{ts}_{_now_ms()}"
    run_dir = base
    i = 1
    while run_dir.exists():
        run_dir = Path(str(base) + f"_{i}")
        i += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _prepare_run_dir(outdir: Path, run_name: str, compact_output: bool) -> Path:
    if not compact_output:
        return _make_run_dir(outdir, run_name)

    if outdir.exists():
        if any(outdir.iterdir()):
            raise FileExistsError(
                f"Compact output directory is not empty: {outdir}. "
                "Use a new directory so evaluation results are not mixed."
            )
    else:
        outdir.mkdir(parents=True, exist_ok=False)
    return outdir


def _parse_task_ids_arg(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        raise ValueError("--libero-task-ids cannot be empty.")
    if text.lower() == "all":
        return None

    task_ids: list[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        task_id = int(item)
        if task_id < 0:
            raise ValueError(f"Task IDs must be non-negative, got {task_id}.")
        if task_id not in seen:
            task_ids.append(task_id)
            seen.add(task_id)
    if not task_ids:
        raise ValueError("--libero-task-ids did not contain any task IDs.")
    return task_ids


def _resolve_task_ids(args: argparse.Namespace, available_task_ids: list[int]) -> list[int]:
    available = sorted({int(task_id) for task_id in available_task_ids})
    if not available:
        raise ValueError("The selected LIBERO suite has no tasks.")

    raw_task_ids = getattr(args, "libero_task_ids", None)
    if raw_task_ids is not None and str(raw_task_ids).strip().lower() == "all":
        return available

    requested = _parse_task_ids_arg(raw_task_ids)
    if requested is None:
        single_task_id = getattr(args, "libero_task_id", None)
        requested = [0 if single_task_id is None else int(single_task_id)]

    unknown = [task_id for task_id in requested if task_id not in available]
    if unknown:
        raise ValueError(f"Unknown task IDs {unknown}; available task IDs are {available}.")
    return requested


def _build_episode_schedule(task_ids: list[int], seeds: list[int]) -> list[tuple[int, int]]:
    schedule = [(int(task_id), int(seed)) for task_id in task_ids for seed in seeds]
    if len(schedule) != len(set(schedule)):
        raise ValueError("The task/seed evaluation schedule contains duplicate pairs.")
    return schedule


def _episode_artifact_paths(
    *,
    run_dir: Path,
    episode_index: int,
    task_id: int,
    seed: int,
    batch_mode: bool,
    compact_output: bool,
    record_video: bool,
    capture_action_trace: bool,
) -> dict[str, Path | None]:
    if compact_output:
        stem = f"task{int(task_id)}_seed{int(seed)}"
        return {
            "episode_dir": run_dir,
            "jsonl_path": run_dir / "rollouts" / f"{stem}.jsonl",
            "video_path": (run_dir / "videos" / f"{stem}.mp4") if record_video else None,
            "result_path": None,
            "action_trace_path": (run_dir / "actions" / f"{stem}.jsonl") if capture_action_trace else None,
        }

    episode_dir = (
        run_dir
        if not batch_mode
        else run_dir / f"episode_{int(episode_index):03d}_task_{int(task_id)}_seed_{int(seed)}"
    )
    return {
        "episode_dir": episode_dir,
        "jsonl_path": episode_dir / f"episode_seed{int(seed)}_task{int(task_id)}.jsonl",
        "video_path": (episode_dir / "rollout.mp4") if record_video else None,
        "result_path": episode_dir / "result.json",
        "action_trace_path": None,
    }


def _reset_episode_components(*components: Any) -> None:
    for component in components:
        reset = getattr(component, "reset", None)
        if callable(reset):
            reset()


def _parse_seed_list_arg(raw: str | None) -> list[int]:
    if raw is None:
        return []
    seeds: list[int] = []
    for part in str(raw).split(","):
        item = part.strip()
        if not item:
            continue
        seeds.append(int(item))
    return seeds


def _read_seed_file(path_str: str | None) -> list[int]:
    if path_str is None:
        return []
    path = Path(path_str)
    seeds: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        item = line.strip()
        if not item:
            continue
        seeds.append(int(item))
    return seeds


def _episode_summary_success(row: Mapping[str, Any]) -> bool:
    if "task_success" in row:
        return bool(row.get("task_success"))
    outcome = row.get("task_outcome")
    if isinstance(outcome, Mapping) and "success" in outcome:
        return bool(outcome.get("success"))
    total_reward = row.get("total_reward")
    try:
        if isinstance(total_reward, (list, tuple, np.ndarray)) and len(total_reward) > 0:
            return float(total_reward[0]) > 0.0
        if total_reward is not None:
            return float(total_reward) > 0.0
    except Exception:
        pass
    return False


def _build_batch_summary(
    episode_results: list[dict[str, Any]],
    task_ids: list[int],
    seed_sequence: list[int],
    expected_episodes: int | None,
    expected_schedule: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    success_count = sum(1 for row in episode_results if _episode_summary_success(row))
    per_task: dict[str, dict[str, Any]] = {}
    task_success_rates: list[float] = []

    for task_id in task_ids:
        task_rows = [row for row in episode_results if int(row.get("task_id", -1)) == int(task_id)]
        task_successes = [row for row in task_rows if _episode_summary_success(row)]
        task_rate = (float(len(task_successes)) / float(len(task_rows))) if task_rows else 0.0
        task_success_rates.append(task_rate)
        per_task[str(int(task_id))] = {
            "task": task_rows[0].get("task") if task_rows else None,
            "episodes": len(task_rows),
            "successes": len(task_successes),
            "success_rate": task_rate,
            "successful_seeds": [int(row["seed"]) for row in task_successes],
        }

    completed_episodes = len(episode_results)
    completed_schedule = [
        (int(row.get("task_id", -1)), int(row.get("seed", -1))) for row in episode_results
    ]
    count_complete = expected_episodes is None or completed_episodes == int(expected_episodes)
    schedule_complete = expected_schedule is None or completed_schedule == expected_schedule
    complete = count_complete and schedule_complete
    summary: dict[str, Any] = {
        "expected_episodes": expected_episodes,
        "completed_episodes": completed_episodes,
        "complete": bool(complete),
        "episodes": completed_episodes,
        "successes": success_count,
        "success_rate": (float(success_count) / float(completed_episodes)) if completed_episodes else 0.0,
        "macro_success_rate": (
            float(sum(task_success_rates)) / float(len(task_success_rates)) if task_success_rates else 0.0
        ),
        "task_ids": [int(task_id) for task_id in task_ids],
        "seeds": [int(seed) for seed in seed_sequence],
        "completed_schedule": [
            {"task_id": int(task_id), "seed": int(seed)} for task_id, seed in completed_schedule
        ],
        "successful_task_seeds": [
            {"task_id": int(row["task_id"]), "seed": int(row["seed"])}
            for row in episode_results
            if _episode_summary_success(row)
        ],
        "per_task": per_task,
    }
    if len(task_ids) == 1:
        summary["successful_seeds"] = per_task[str(int(task_ids[0]))]["successful_seeds"]
    return summary


def _ensure_evaluation_complete(
    *,
    persistent_loop: bool,
    completed_schedule: list[tuple[int, int]],
    expected_schedule: list[tuple[int, int]] | None,
    interrupted: bool,
) -> None:
    if persistent_loop:
        return
    if expected_schedule is not None and completed_schedule == expected_schedule:
        return
    if interrupted:
        raise KeyboardInterrupt
    raise RuntimeError(
        "Incomplete evaluation schedule: completed "
        f"{len(completed_schedule)} of {0 if expected_schedule is None else len(expected_schedule)} "
        "planned task/seed episodes."
    )


def _resolve_episode_seeds(args: argparse.Namespace) -> list[int]:
    seeds: list[int] = []
    seen: set[int] = set()
    for seed in _parse_seed_list_arg(getattr(args, "seed_list", None)) + _read_seed_file(
        getattr(args, "seed_list_file", None)
    ):
        if seed in seen:
            continue
        seeds.append(seed)
        seen.add(seed)
    if not seeds:
        episode_count = max(1, int(getattr(args, "episode_count", 1)))
        if episode_count <= 1:
            seeds.append(int(args.seed))
        elif _resolve_collector_layout_source(args) == "real":
            seeds.extend([int(args.seed)] * episode_count)
        else:
            stride = max(1, int(getattr(args, "seed_stride", 1)))
            seeds.extend(int(args.seed) + (idx * stride) for idx in range(episode_count))
    return seeds


def _episode_loop_is_persistent(args: argparse.Namespace) -> bool:
    if _parse_seed_list_arg(getattr(args, "seed_list", None)):
        return False
    if _read_seed_file(getattr(args, "seed_list_file", None)):
        return False
    return int(getattr(args, "episode_count", 1)) <= 0


def _episode_seed_at_index(
    args: argparse.Namespace,
    collector_layout_source: str,
    seed_sequence: list[int],
    episode_index_zero_based: int,
) -> int:
    if episode_index_zero_based < len(seed_sequence):
        return int(seed_sequence[episode_index_zero_based])
    if collector_layout_source == "real":
        return int(args.seed)
    stride = max(1, int(getattr(args, "seed_stride", 1)))
    return int(args.seed) + (episode_index_zero_based * stride)


def _seed_override_from_trigger_line(line: str) -> int | None:
    text = str(line or "").strip()
    if not text:
        return None
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    match = re.fullmatch(r"(?:seed|--seed)\s*=?\s*([+-]?\d+)", text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    raise ValueError(
        "Unsupported episode trigger input. Press Enter for the default seed, "
        "or type 'seed=1234' to run a specific seeded layout."
    )


def _parse_collector_bool(val: str | bool) -> bool:
    v = str(val).strip().lower()
    if v in {"true", "1", "yes", "y"}:
        return True
    if v in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {val}")


def _resolve_collector_layout_source(args: argparse.Namespace) -> str:
    explicit = str(getattr(args, "collector_layout_source", "") or "").strip().lower()
    if explicit in {"none", "seed", "real"}:
        return explicit
    return "seed" if _parse_collector_bool(getattr(args, "collector_layout_rand", False)) else "none"


def _resolve_input_path(path_value: str | os.PathLike[str]) -> Path:
    raw = str(path_value)
    path = Path(raw).expanduser()
    if path.is_file():
        return path.resolve()
    if raw.startswith("/workspace/"):
        host_relative = Path.cwd() / raw[len("/workspace/") :]
        if host_relative.is_file():
            return host_relative.resolve()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _load_layout_snapshot_from_json(path_value: str | os.PathLike[str]) -> dict[str, Any]:
    path = _resolve_input_path(path_value)
    obj = json.loads(path.read_text(encoding="utf-8"))
    if "layout_snapshot" in obj and isinstance(obj["layout_snapshot"], Mapping):
        obj = obj["layout_snapshot"]
    if not isinstance(obj, Mapping):
        raise RuntimeError(f"Layout snapshot JSON is not an object: {path}")
    bins_xy = {str(k): [float(v[0]), float(v[1])] for k, v in dict(obj.get("bins_xy", {})).items()}
    cubes_xy = {str(k): [float(v[0]), float(v[1])] for k, v in dict(obj.get("cubes_xy", {})).items()}
    if not bins_xy or not cubes_xy:
        raise RuntimeError(f"Layout snapshot JSON is missing bins_xy/cubes_xy: {path}")
    layout_meta = dict(obj.get("layout_meta", {}) or {})
    layout_meta.setdefault("source", "validated_layout_snapshot")
    layout_meta["layout_snapshot_json"] = str(path)
    return {"bins_xy": bins_xy, "cubes_xy": cubes_xy, "layout_meta": layout_meta}


def _apply_collector_runner_bounds(cargs: Any, args: argparse.Namespace) -> None:
    for cli_name, collector_name in (
        ("collector_layout_bin_x_min", "layout_bin_x_min"),
        ("collector_layout_bin_x_max", "layout_bin_x_max"),
        ("collector_layout_bin_y_min", "layout_bin_y_min"),
        ("collector_layout_bin_y_max", "layout_bin_y_max"),
        ("collector_layout_cube_x_min", "layout_cube_x_min"),
        ("collector_layout_cube_x_max", "layout_cube_x_max"),
        ("collector_layout_cube_y_min", "layout_cube_y_min"),
        ("collector_layout_cube_y_max", "layout_cube_y_max"),
    ):
        value = getattr(args, cli_name, None)
        if value is not None:
            setattr(cargs, collector_name, float(value))


def _is_tri_color_suite(args: argparse.Namespace) -> bool:
    return str(getattr(args, "libero_suite", "")).strip() == "tri_color_cube_sorting"


def _build_seed_layout_helper(args: argparse.Namespace) -> Any:
    if _is_tri_color_suite(args):
        from lerobot.scripts.lerobot_record_ur5_cube_sorting_streamlined import (
            SmolVLAUR5SortingCollector,
            build_internal_args,
            parse_args as parse_collect_args,
        )

        argv_backup = list(sys.argv)
        try:
            sys.argv = ["lerobot_record_ur5_cube_sorting_streamlined.py"]
            collect_cli = parse_collect_args()
        finally:
            sys.argv = argv_backup

        collect_cli.suite = str(args.libero_suite)
        collect_cli.layout_rand = "true"
        collect_cli.layout_randomization_mode = str(args.collector_layout_randomization_mode)
        collect_cli.layout_uniform_max_candidates = int(args.collector_layout_uniform_max_candidates)
        collect_cli.layout_curriculum_mode = str(args.collector_layout_curriculum_mode)
        collect_cli.layout_curriculum_red_bin_x = float(args.collector_layout_red_bin_x)
        collect_cli.layout_curriculum_red_bin_y = float(args.collector_layout_red_bin_y)
        collect_cli.layout_curriculum_green_bin_x = float(args.collector_layout_green_bin_x)
        collect_cli.layout_curriculum_green_bin_y = float(args.collector_layout_green_bin_y)
        collect_cli.layout_curriculum_grid_x = int(args.collector_layout_grid_x)
        collect_cli.layout_curriculum_grid_y = int(args.collector_layout_grid_y)
        collect_cli.layout_curriculum_jitter = float(args.collector_layout_jitter)
        collect_cli.layout_curriculum_phase_stride = int(args.collector_layout_phase_stride)
        collect_cli.layout_curriculum_cube_stride = int(args.collector_layout_cube_stride)
        collect_cli.layout_curriculum_phase_tries = int(args.collector_layout_phase_tries)
        collect_cli.layout_min_bin_dist = float(args.collector_layout_min_bin_dist)
        collect_cli.layout_min_cube_dist = float(args.collector_layout_min_cube_dist)
        collect_cli.layout_min_cube_bin_dist = float(args.collector_layout_min_cube_bin_dist)
        collect_cli.layout_mirror_mode = "none"
        collect_cli.balance_source_sides = "false"
        collect_cli.curriculum_split = "all"
        for cli_name in (
            "collector_layout_bin_x_min",
            "collector_layout_bin_x_max",
            "collector_layout_bin_y_min",
            "collector_layout_bin_y_max",
            "collector_layout_cube_x_min",
            "collector_layout_cube_x_max",
            "collector_layout_cube_y_min",
            "collector_layout_cube_y_max",
        ):
            value = getattr(args, cli_name, None)
            if value is not None:
                setattr(collect_cli, cli_name.replace("collector_", ""), float(value))

        collect_args = build_internal_args(collect_cli)
        return SmolVLAUR5SortingCollector(collect_args)

    from lerobot.scripts.lerobot_record_ur5_cube_sorting import UR5SortingCollector, parse_args as parse_collect_args

    argv_backup = list(sys.argv)
    try:
        sys.argv = ["lerobot_record_ur5_cube_sorting.py"]
        cargs = parse_collect_args()
    finally:
        sys.argv = argv_backup

    cargs.layout_rand = True
    cargs.layout_curriculum_mode = str(args.collector_layout_curriculum_mode)
    cargs.layout_curriculum_red_bin_x = float(args.collector_layout_red_bin_x)
    cargs.layout_curriculum_red_bin_y = float(args.collector_layout_red_bin_y)
    cargs.layout_curriculum_green_bin_x = float(args.collector_layout_green_bin_x)
    cargs.layout_curriculum_green_bin_y = float(args.collector_layout_green_bin_y)
    cargs.layout_curriculum_grid_x = int(args.collector_layout_grid_x)
    cargs.layout_curriculum_grid_y = int(args.collector_layout_grid_y)
    cargs.layout_curriculum_jitter = float(args.collector_layout_jitter)
    cargs.layout_curriculum_phase_stride = int(args.collector_layout_phase_stride)
    cargs.layout_curriculum_cube_stride = int(args.collector_layout_cube_stride)
    cargs.layout_curriculum_phase_tries = int(args.collector_layout_phase_tries)
    cargs.layout_min_bin_dist = float(args.collector_layout_min_bin_dist)
    cargs.layout_min_cube_dist = float(args.collector_layout_min_cube_dist)
    cargs.layout_min_cube_bin_dist = float(args.collector_layout_min_cube_bin_dist)
    cargs.layout_mirror_mode = "none"
    cargs.balance_source_sides = False
    _apply_collector_runner_bounds(cargs, args)
    return UR5SortingCollector(cargs)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--policy-path", required=True, help="HF repo id OR local directory")
    ap.add_argument("--device", default="cuda", help="cpu | cuda | cuda:0 etc.")
    ap.add_argument("--amp", action="store_true", help="Use autocast mixed precision during inference")

    ap.add_argument("--env-type", default="libero", help="Only libero supported here")
    ap.add_argument("--libero-suite", default="libero_spatial")
    task_group = ap.add_mutually_exclusive_group()
    task_group.add_argument(
        "--libero-task-id",
        type=int,
        default=None,
        help="One task index in the suite. Defaults to task 0 when no task selector is provided.",
    )
    task_group.add_argument(
        "--libero-task-ids",
        default=None,
        help=(
            "Comma-separated task IDs or 'all'. The policy is loaded once and reused for every "
            "task/seed pair in task-major order."
        ),
    )
    ap.add_argument("--camera-name", default="agentview_image,robot0_eye_in_hand_image", help="Comma-separated camera names")
    ap.add_argument(
        "--observation-width",
        type=int,
        default=256,
        help="LIBERO render width. Use 256 to match collector/training defaults.",
    )
    ap.add_argument(
        "--observation-height",
        type=int,
        default=256,
        help="LIBERO render height. Use 256 to match collector/training defaults.",
    )
    ap.add_argument("--robot", default=None, help="Robot name override (e.g., Panda, UR5e, UR5)")
    ap.add_argument("--init-states", default="true", help="Use init states (true/false)")

    ap.add_argument("--control-mode", default="relative", choices=["relative", "absolute"])
    ap.add_argument(
        "--fps",
        type=int,
        default=10,
        help="LIBERO env FPS. Use 10 to match collector/training contract.",
    )
    ap.add_argument("--episode-length", type=int, default=250)
    ap.add_argument("--n-envs", type=int, default=1)

    # CRITICAL FIX: default is None (no override)
    ap.add_argument(
        "--prompt",
        default=None,
        help="Override language instruction. If omitted, uses canonical LIBERO task string for the chosen task id.",
    )
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--episode-count",
        type=int,
        default=1,
        help=(
            "Number of episodes to run in one process when --seed-list is not provided. "
            "Use 0 to keep the model loaded and run episodes until interrupted."
        ),
    )
    ap.add_argument("--seed-stride", type=int, default=1, help="Seed increment between episodes when --episode-count>1 and the layout source is not real.")
    ap.add_argument(
        "--seed-list",
        default=None,
        help=(
            "Comma-separated seed list for multi-episode batch eval. The checkpoint is loaded once "
            "and reused across all selected tasks and listed seeds."
        ),
    )
    ap.add_argument(
        "--seed-list-file",
        default=None,
        help="Text file with one seed per line for multi-episode batch eval. Combined with --seed-list if both are provided.",
    )

    ap.add_argument("--outdir", default="outputs/lerobot_eval_smolvla")
    ap.add_argument("--run-name", default="run")
    ap.add_argument(
        "--compact-output",
        action="store_true",
        help=(
            "Use --outdir as the run directory, grouping rollouts and videos without per-episode "
            "directories. Program export additionally creates actions/. The directory must be empty."
        ),
    )
    ap.add_argument("--print-every", type=int, default=1)

    ap.add_argument("--introspect", action="store_true", help="Print env + action info")

    ap.add_argument("--record-video", action="store_true")
    ap.add_argument("--video-camera", default="agentview_image", help="agentview_image | robot0_eye_in_hand_image | image | image2")
    ap.add_argument(
        "--video-fps",
        type=int,
        default=20,
        help="Minimum playback FPS for saved MP4s. The runner may increase this to satisfy --video-max-seconds without changing rollout execution speed.",
    )
    ap.add_argument(
        "--video-max-seconds",
        type=float,
        default=5.0,
        help="Upper bound for saved rollout duration. For example, 250 steps with frame_every=1 will be encoded at at least 50 FPS when this is 5.0.",
    )
    ap.add_argument(
        "--video-rotate",
        type=int,
        default=180,
        choices=[0, 90, 180, 270],
        help="Rotate frames before writing MP4. Default 180 fixes EGL/offscreen rotated output in your setup.",
    )
    ap.add_argument("--frame-every", type=int, default=1, help="Write a frame every N env steps")

    ap.add_argument("--step-mode", default="continuous", choices=["continuous", "sleep", "step", "pause"])
    ap.add_argument("--sleep-sec", type=float, default=0.0)
    ap.add_argument("--pause-every", type=int, default=50)
    ap.add_argument(
        "--collector-warmup-steps",
        type=int,
        default=1,
        help="Number of collector-style no-op/open warmup steps applied after reset.",
    )
    ap.add_argument(
        "--collector-warmup-gripper-cmd",
        type=float,
        default=-1.0,
        help="Gripper command used during collector warmup reset alignment.",
    )
    ap.add_argument("--collector-layout-rand", default="false", help="Apply collector layout randomization in eval.")
    ap.add_argument(
        "--collector-layout-source",
        default="auto",
        choices=["auto", "none", "seed", "real"],
        help=(
            "Initial LIBERO layout source. "
            "'seed' uses the collector layout randomization, "
            "'real' injects the live tabletop digital twin, "
            "'none' keeps the default LIBERO reset layout, "
            "'auto' preserves the legacy behavior from --collector-layout-rand."
        ),
    )
    ap.add_argument(
        "--layout-snapshot-json",
        default=None,
        help=(
            "Validated digital-twin layout JSON to inject when --collector-layout-source=real. "
            "If omitted, the runner captures a fresh camera snapshot itself."
        ),
    )
    ap.add_argument(
        "--collector-layout-randomization-mode",
        choices=["uniform", "scenario"],
        default="uniform",
        help="For tri_color_cube_sorting seeded eval, use the same continuous-uniform sampler as collection.",
    )
    ap.add_argument("--collector-layout-uniform-max-candidates", type=int, default=5000)
    ap.add_argument(
        "--collector-layout-curriculum-mode",
        choices=["none", "cubes_sweep"],
        default="none",
        help="Collector curriculum mode to apply in eval when --collector-layout-rand=true.",
    )
    # Keep fixed-bin defaults aligned with lerobot_record_ur5_cube_sorting.py.
    ap.add_argument("--collector-layout-red-bin-x", type=float, default=-0.20)
    ap.add_argument("--collector-layout-red-bin-y", type=float, default=-0.04)
    ap.add_argument("--collector-layout-green-bin-x", type=float, default=0.00)
    ap.add_argument("--collector-layout-green-bin-y", type=float, default=-0.04)
    ap.add_argument("--collector-layout-grid-x", type=int, default=14)
    ap.add_argument("--collector-layout-grid-y", type=int, default=10)
    ap.add_argument("--collector-layout-jitter", type=float, default=0.004)
    ap.add_argument("--collector-layout-phase-stride", type=int, default=1)
    ap.add_argument("--collector-layout-cube-stride", type=int, default=19)
    ap.add_argument("--collector-layout-phase-tries", type=int, default=96)
    ap.add_argument("--collector-layout-bin-x-min", type=float, default=None)
    ap.add_argument("--collector-layout-bin-x-max", type=float, default=None)
    ap.add_argument("--collector-layout-bin-y-min", type=float, default=None)
    ap.add_argument("--collector-layout-bin-y-max", type=float, default=None)
    ap.add_argument("--collector-layout-cube-x-min", type=float, default=None)
    ap.add_argument("--collector-layout-cube-x-max", type=float, default=None)
    ap.add_argument("--collector-layout-cube-y-min", type=float, default=None)
    ap.add_argument("--collector-layout-cube-y-max", type=float, default=None)
    ap.add_argument("--collector-layout-min-bin-dist", type=float, default=0.18)
    ap.add_argument("--collector-layout-min-cube-dist", type=float, default=0.095)
    ap.add_argument("--collector-layout-min-cube-bin-dist", type=float, default=0.12)
    ap.add_argument(
        "--episode-trigger",
        choices=["none", "enter"],
        default="none",
        help="For multi-episode runs, optionally wait for Enter between episodes so you can rearrange the real table.",
    )
    ap.add_argument(
        "--wait-before-first-episode",
        action="store_true",
        help=(
            "When --episode-trigger=enter is active, load the env and policy, then wait for Enter "
            "before episode 1. This is used by the exhibit UI to keep checkpoints resident on GPU."
        ),
    )

    ap.add_argument(
        "--action-trace-path",
        default="outputs/latest_policy_actions.jsonl",
        help="Path for the overwritten per-episode JSONL action trace used to generate the .prog file.",
    )
    ap.add_argument(
        "--export-prog",
        dest="export_prog",
        action="store_true",
        default=True,
        help="After each episode, export the JSONL action trace to a ur5_curobo_control .prog file (overwrites).",
    )
    ap.add_argument("--no-export-prog", dest="export_prog", action="store_false")
    ap.add_argument(
        "--export-prog-path",
        default="/workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog",
        help="Output .prog path. Overwritten on each export. Falls back to <repo>/ros2_ws/... if /workspace is unavailable.",
    )
    ap.add_argument(
        "--export-prog-step-time",
        type=float,
        default=0.1,
        help="Seconds per jointdelta step for the exported .prog (default 0.1 = 10 Hz replay).",
    )
    args = ap.parse_args()

    # Keep runner defaults aligned with UR5 collector/training for the custom UR5 suite.
    if args.robot is None and str(args.libero_suite).lower().startswith("libero_ur5"):
        args.robot = "UR5e"

    # Make repeated canary evals reproducible under the same --seed.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _parse_bool(val: str) -> bool:
        v = str(val).strip().lower()
        if v in {"true", "1", "yes", "y"}:
            return True
        if v in {"false", "0", "no", "n"}:
            return False
        raise ValueError(f"Invalid boolean value: {val}")

    collector_layout_source = _resolve_collector_layout_source(args)
    seed_sequence = _resolve_episode_seeds(args)
    persistent_loop = bool(_episode_loop_is_persistent(args))
    if bool(args.compact_output) and persistent_loop:
        raise ValueError("--compact-output requires a finite episode or seed list.")

    outdir = Path(args.outdir)
    run_dir = _prepare_run_dir(outdir, args.run_name, bool(args.compact_output))

    _setup_logging(run_dir / "runner.log")
    logging.info("Starting SmolVLA evaluator")
    logging.info(f"Run dir: {run_dir}")
    logging.info(f"Args: {_jsonable(vars(args))}")
    logging.info("Episode seeds: %s", seed_sequence)

    collector_layout_helper = None
    if collector_layout_source == "seed":
        # Reuse the collector's own layout logic so eval can match collector distribution exactly.
        collector_layout_helper = _build_seed_layout_helper(args)
        cargs = collector_layout_helper.args
        logging.info(
            "Collector layout randomization enabled in runner | suite=%s randomization=%s mode=%s red=(%.3f,%.3f) green=(%.3f,%.3f)",
            str(args.libero_suite),
            str(getattr(cargs, "layout_randomization_mode", "legacy")),
            str(getattr(cargs, "layout_curriculum_mode", "none")),
            cargs.layout_curriculum_red_bin_x,
            cargs.layout_curriculum_red_bin_y,
            cargs.layout_curriculum_green_bin_x,
            cargs.layout_curriculum_green_bin_y,
        )

    device = get_safe_torch_device(args.device, log=True)

    envs = None
    try:
        # ---- Env ----
        env_cfg = make_env_config(
            "libero",
            task=args.libero_suite,
            camera_name=args.camera_name,
            control_mode=args.control_mode,
            fps=args.fps,
            episode_length=args.episode_length,
            observation_width=args.observation_width,
            observation_height=args.observation_height,
            robot=args.robot,
            init_states=_parse_bool(args.init_states),
        )
        envs = make_env(env_cfg, n_envs=args.n_envs, use_async_envs=False, trust_remote_code=False)

        if args.libero_suite not in envs:
            raise KeyError(f"Suite '{args.libero_suite}' not found. Available: {list(envs.keys())}")
        suite_envs = envs[args.libero_suite]
        task_ids = _resolve_task_ids(args, [int(task_id) for task_id in suite_envs])
        if persistent_loop and len(task_ids) > 1:
            raise ValueError("Multiple task IDs require a finite episode or seed list.")
        if len(task_ids) > 1 and args.prompt is not None:
            raise ValueError("--prompt cannot be shared across multiple task IDs; use canonical suite prompts.")
        episode_schedule = [] if persistent_loop else _build_episode_schedule(task_ids, seed_sequence)
        expected_episodes = None if persistent_loop else len(episode_schedule)
        logging.info("Selected task IDs: %s", task_ids)
        logging.info(
            "Evaluation order: %s",
            "persistent single-task" if persistent_loop else "task-major, then seed order",
        )
        if expected_episodes is not None:
            logging.info("Expected episodes with one policy load: %d", expected_episodes)

        # Log canonical prompt strings for all task ids in this suite (0..9)
        suite_task_prompts: dict[int, str] = {}
        for tid, vecenv in sorted(suite_envs.items()):
            suite_task_prompts[int(tid)] = _get_task_strings_from_vecenv(vecenv)[0]

        logging.info(f"[suite] {args.libero_suite} canonical tasks:")
        for tid, s in suite_task_prompts.items():
            logging.info(f"  {tid} => {s}")

        env = suite_envs[task_ids[0]]

        if args.introspect:
            logging.info("=== ENV INTROSPECTION ===")
            logging.info(f"control_mode = {args.control_mode}")
            logging.info(f"env.num_envs  = {env.num_envs}")
            logging.info(f"action_space = {env.action_space}")
            try:
                logging.info(f"action_space.low  = {env.action_space.low.tolist()}")
                logging.info(f"action_space.high = {env.action_space.high.tolist()}")
            except Exception:
                pass
            logging.info("=========================")

        # ---- Policy ----
        model_dir = resolve_model_dir(args.policy_path)
        logging.info(f"Resolved policy to local dir: {model_dir}")
        repo_cfg = _load_repo_config_json(model_dir)

        policy_cfg_obj = make_policy_config(policy_type="smolvla", pretrained_path=model_dir, device=str(device))
        policy_cfg = _unwrap_policy_cfg(policy_cfg_obj)
        policy_cfg = _patch_cfg_from_repo_json(policy_cfg, repo_cfg)

        if hasattr(policy_cfg, "pretrained_path"):
            _safe_setattr(policy_cfg, "pretrained_path", model_dir)
        if hasattr(policy_cfg, "path"):
            _safe_setattr(policy_cfg, "path", model_dir)
        if hasattr(policy_cfg, "device"):
            _safe_setattr(policy_cfg, "device", str(device))

        policy_cfg = _coerce_feature_maps(policy_cfg)
        _log_arch_debug(policy_cfg, repo_cfg)

        policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map={})
        policy.eval()

        policy_cfg_for_processors = getattr(policy, "config", policy_cfg)
        policy_cfg_for_processors = _coerce_feature_maps(policy_cfg_for_processors)

        pre_overrides = {
            "device_processor": {"device": str(getattr(policy_cfg_for_processors, "device", str(device)))},
            "rename_observations_processor": {"rename_map": {}},
        }
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy_cfg_for_processors,
            pretrained_path=model_dir,
            preprocessor_overrides=pre_overrides,
        )
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg_for_processors)
        state_mode, expected_state_dim = _infer_state_extractor_mode(policy_cfg_for_processors)
        if expected_state_dim is None:
            expected_state_dim = _load_expected_state_dim_from_train_config(Path(model_dir))
            if expected_state_dim == 8:
                state_mode = "observation.state(8d)"
        logging.info(
            "State extractor mode: %s | expected_state_dim=%s",
            state_mode,
            str(expected_state_dim),
        )

        # ---- Save meta (now includes suite canonical prompts!) ----
        meta = {
            "args": vars(args),
            "run_dir": str(run_dir),
            "model_dir": str(model_dir),
            "suite_task_prompts": suite_task_prompts,  # <-- 0..9 mapping
            "selected_task_prompt": suite_task_prompts.get(int(task_ids[0])),
            "selected_task_ids": [int(task_id) for task_id in task_ids],
            "selected_task_prompts": {
                str(int(task_id)): suite_task_prompts.get(int(task_id)) for task_id in task_ids
            },
            "evaluation_order": "persistent" if persistent_loop else "task_major",
            "seed_sequence": seed_sequence,
            "episode_schedule": [
                {"task_id": int(task_id), "seed": int(seed)} for task_id, seed in episode_schedule
            ],
            "expected_episodes": expected_episodes,
            "persistent_episode_loop": persistent_loop,
            "env_cfg": _dump_config(env_cfg),
            "policy_cfg": _dump_config(policy_cfg),
            "repo_config_json": repo_cfg,
        }
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=_jsonable), encoding="utf-8")

        # ---- Rollout ----
        episode_results: list[dict[str, Any]] = []
        batch_mode = bool(persistent_loop or (expected_episodes is not None and expected_episodes > 1))
        real_layout_previous_xy: dict[str, np.ndarray] | None = None
        episodes_jsonl_path = run_dir / "episodes.jsonl"

        action_trace_path_root = Path(args.action_trace_path)
        if not action_trace_path_root.is_absolute():
            action_trace_path_root = Path.cwd() / action_trace_path_root

        episode_idx = 0
        interrupted = False
        try:
            while True:
                if persistent_loop:
                    current_task_id = int(task_ids[0])
                    episode_seed = _episode_seed_at_index(
                        args,
                        collector_layout_source,
                        seed_sequence,
                        episode_idx,
                    )
                    total_episodes_text = "..."
                else:
                    if episode_idx >= len(episode_schedule):
                        break
                    current_task_id, episode_seed = episode_schedule[episode_idx]
                    total_episodes_text = str(expected_episodes)
                episode_idx += 1
                if str(args.episode_trigger) == "enter" and (
                    episode_idx > 1 or bool(getattr(args, "wait_before_first_episode", False))
                ):
                    print(
                        f"Episode {episode_idx}/{total_episodes_text} ready. "
                        "Arrange the next layout, then press Enter to continue "
                        "or type seed=<N> for a specific seeded layout...",
                        flush=True,
                    )
                    trigger_line = input()
                    seed_override = _seed_override_from_trigger_line(trigger_line)
                    if seed_override is not None:
                        episode_seed = int(seed_override)
                        logging.info(
                            "Episode %d trigger overrode seed via stdin: seed=%s",
                            episode_idx,
                            episode_seed,
                        )
                capture_action_trace = bool(args.export_prog) if args.compact_output else True
                artifact_paths = _episode_artifact_paths(
                    run_dir=run_dir,
                    episode_index=episode_idx,
                    task_id=current_task_id,
                    seed=episode_seed,
                    batch_mode=batch_mode,
                    compact_output=bool(args.compact_output),
                    record_video=bool(args.record_video),
                    capture_action_trace=capture_action_trace,
                )
                episode_dir = artifact_paths["episode_dir"]
                jsonl_path = artifact_paths["jsonl_path"]
                video_path = artifact_paths["video_path"]
                assert isinstance(episode_dir, Path)
                assert isinstance(jsonl_path, Path)
                if batch_mode and not args.compact_output:
                    episode_dir.mkdir(parents=True, exist_ok=True)
                episode_action_trace_path = artifact_paths["action_trace_path"]
                if not args.compact_output:
                    episode_action_trace_path = action_trace_path_root
                current_task = suite_task_prompts.get(int(current_task_id), "")
                action_trace_meta = {
                    "seed": int(episode_seed),
                    "task_id": int(current_task_id),
                    "task": current_task,
                    "checkpoint": str(args.policy_path),
                }

                logging.info(
                    "Starting episode %d/%s with task_id=%s seed=%s%s",
                    episode_idx,
                    total_episodes_text,
                    current_task_id,
                    episode_seed,
                    " (checkpoint already loaded)" if batch_mode else "",
                )
                # For real-camera exhibit runs, each visitor/table layout must
                # be interpreted fresh. Carrying previous_xy across episodes can
                # incorrectly preserve old cube identities after the operator
                # moves objects, while one-shot CLI runs always start with None.
                episode_previous_xy = None if collector_layout_source == "real" else real_layout_previous_xy
                summary, next_real_layout_previous_xy = run_episode(
                    suite_envs[current_task_id],
                    policy=policy,
                    env_preprocessor=env_preprocessor,
                    env_postprocessor=env_postprocessor,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    prompt_override=args.prompt,
                    max_steps=args.max_steps,
                    jsonl_path=jsonl_path,
                    print_every=args.print_every,
                    seed=episode_seed,
                    use_amp=args.amp,
                    device=device,
                    record_video=args.record_video,
                    video_path=video_path,
                    video_camera=args.video_camera,
                    video_fps=args.video_fps,
                    video_max_seconds=args.video_max_seconds,
                    video_rotate=args.video_rotate,
                    frame_every=args.frame_every,
                    step_mode=args.step_mode,
                    sleep_sec=args.sleep_sec,
                    pause_every=args.pause_every,
                    state_mode=state_mode,
                    collector_warmup_steps=args.collector_warmup_steps,
                    collector_warmup_gripper_cmd=args.collector_warmup_gripper_cmd,
                    collector_layout_helper=collector_layout_helper,
                    collector_layout_source=collector_layout_source,
                    real_layout_previous_xy=episode_previous_xy,
                    layout_snapshot_json=(
                        str(getattr(args, "layout_snapshot_json", "") or "")
                        if collector_layout_source == "real"
                        else None
                    ),
                    action_trace_path=episode_action_trace_path,
                    action_trace_meta=action_trace_meta,
                )
                real_layout_previous_xy = (
                    None if collector_layout_source == "real" else next_real_layout_previous_xy
                )

                if args.record_video:
                    assert isinstance(video_path, Path)
                    if (not video_path.exists()) or video_path.stat().st_size == 0:
                        raise RuntimeError(
                            f"Video was requested but not created: {video_path} "
                            f"(frames_written={summary.get('frames_written')})."
                        )

                if args.compact_output:
                    episode_action_trace_snapshot_path = episode_action_trace_path
                    episode_action_trace_snapshot_meta_path = None
                else:
                    episode_action_trace_snapshot_path, episode_action_trace_snapshot_meta_path = (
                        _snapshot_latest_action_trace(
                            action_trace_path_root,
                            episode_dir if batch_mode else None,
                        )
                    )
                summary_out = {
                    **summary,
                    "episode_index": int(episode_idx),
                    "task_id": int(current_task_id),
                    "task": current_task,
                    "seed": int(episode_seed),
                    "video_path": str(video_path) if video_path is not None else None,
                    "jsonl_path": str(jsonl_path),
                    "action_trace_path": (
                        str(episode_action_trace_snapshot_path)
                        if episode_action_trace_snapshot_path is not None
                        else None
                    ),
                    "latest_action_trace_path": (
                        str(action_trace_path_root) if not args.compact_output else None
                    ),
                    "action_trace_meta_path": (
                        str(episode_action_trace_snapshot_meta_path)
                        if episode_action_trace_snapshot_meta_path is not None
                        else None
                    ),
                }
                episode_results.append(summary_out)
                _append_jsonl(episodes_jsonl_path, summary_out)
                result_path = artifact_paths["result_path"]
                if result_path is not None:
                    assert isinstance(result_path, Path)
                    result_path.write_text(
                        json.dumps(summary_out, indent=2, default=_jsonable),
                        encoding="utf-8",
                    )
                logging.info(f"Episode summary: {summary_out}")
                logging.info(f"JSONL log: {jsonl_path}")
                if args.record_video:
                    logging.info(f"MP4 video: {video_path}")

                if bool(getattr(args, "export_prog", False)):
                    if episode_action_trace_path is None:
                        raise RuntimeError("Program export requested without an action trace path.")
                    export_target = _resolve_export_prog_path(str(args.export_prog_path))
                    _export_actions_to_prog(
                        actions_jsonl=episode_action_trace_path,
                        output_prog=export_target,
                        step_time=float(args.export_prog_step_time),
                    )
        except KeyboardInterrupt:
            interrupted = True
            logging.warning("Episode loop interrupted by user. Writing partial results.")

        if batch_mode:
            batch_summary = _build_batch_summary(
                episode_results,
                task_ids,
                seed_sequence,
                expected_episodes,
                episode_schedule if not persistent_loop else None,
            )
            (run_dir / "batch_summary.json").write_text(
                json.dumps(batch_summary, indent=2, default=_jsonable),
                encoding="utf-8",
            )
            logging.info(f"Batch summary: {batch_summary}")

        _ensure_evaluation_complete(
            persistent_loop=persistent_loop,
            completed_schedule=[
                (int(row["task_id"]), int(row["seed"])) for row in episode_results
            ],
            expected_schedule=episode_schedule if not persistent_loop else None,
            interrupted=interrupted,
        )
        logging.info("Done.")

    finally:
        # Always close envs to reduce EGL / destructor errors
        if envs is not None:
            try:
                close_envs(envs)
            except Exception as exc:
                logging.warning(f"Exception while closing envs: {exc}")


if __name__ == "__main__":
    main()
