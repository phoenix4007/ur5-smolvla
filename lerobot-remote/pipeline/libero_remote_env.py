from __future__ import annotations

"""
Runs LIBERO evaluation locally using the same rollout contract as the
local SmolVLA evaluator, but offloads policy inference to a Kaggle-hosted
server.
"""

import argparse
import base64
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
LEROBOT_SRC = REPO_ROOT / "lerobot" / "src"
if str(LEROBOT_SRC) not in sys.path and LEROBOT_SRC.exists():
    sys.path.insert(0, str(LEROBOT_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot.envs.factory import make_env, make_env_config, make_env_pre_post_processors
from lerobot.policies.factory import make_policy_config
from lerobot.envs.utils import close_envs
from lerobot.scripts.lerobot_eval_smolvla import (
    _coerce_feature_maps,
    _dump_config,
    _infer_state_extractor_mode,
    _jsonable,
    _load_expected_state_dim_from_train_config,
    _load_repo_config_json,
    _make_run_dir,
    _patch_cfg_from_repo_json,
    _safe_setattr,
    _setup_logging,
    _unwrap_policy_cfg,
    resolve_model_dir,
    run_episode,
)
from lerobot.utils.utils import get_safe_torch_device


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _cfg_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def _cfg_prompt_override(libero_cfg: dict) -> str | None:
    if "prompt_override" in libero_cfg:
        value = libero_cfg.get("prompt_override")
        if value in (None, ""):
            return None
        return str(value)
    if _cfg_bool(libero_cfg.get("use_canonical_prompt", True), default=True):
        return None
    value = libero_cfg.get("language_instruction")
    if value in (None, ""):
        return None
    return str(value)


class IdentityProcessor:
    def __call__(self, value: Any) -> Any:
        return value


def _feature_type_name(value: Any) -> str:
    if hasattr(value, "name"):
        return str(getattr(value, "name")).upper()
    return str(value).split(".")[-1].upper()


def _infer_policy_observation_contract(
    policy_cfg: Any,
    fallback_camera_keys: list[str],
    fallback_state_key: str,
) -> tuple[list[str], str]:
    camera_keys: list[str] = []
    state_key = str(fallback_state_key)
    input_features = getattr(policy_cfg, "input_features", None)
    if isinstance(input_features, dict):
        for key, spec in input_features.items():
            type_value = spec.get("type") if isinstance(spec, dict) else getattr(spec, "type", None)
            type_name = _feature_type_name(type_value)
            key_str = str(key)
            if type_name == "VISUAL" and key_str.startswith("observation.images."):
                camera_keys.append(key_str)
            elif type_name == "STATE" and key_str.startswith("observation."):
                state_key = key_str
        if not camera_keys:
            for key in input_features:
                key_str = str(key)
                if key_str.startswith("observation.images."):
                    camera_keys.append(key_str)
    if not camera_keys:
        camera_keys = [str(key) for key in fallback_camera_keys]
    return camera_keys, state_key


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def encode_image(image: Any) -> str:
    frame = _to_numpy(image)
    if frame.ndim == 4:
        frame = frame[0]
    if frame.ndim != 3:
        raise ValueError(f"Expected image array with 3 dims, got shape {frame.shape}")
    if frame.shape[0] == 3 and frame.shape[-1] != 3:
        frame = np.transpose(frame, (1, 2, 0))
    if frame.dtype != np.uint8:
        if np.issubdtype(frame.dtype, np.floating):
            frame = np.clip(frame * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode observation image.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def build_payload(obs_t: dict[str, Any], camera_keys: list[str], state_key: str) -> dict[str, Any]:
    observation = {}

    for key in list(camera_keys):
        if key not in obs_t:
            raise KeyError(f"Missing expected camera key in env-preprocessed observation: {key}")
        observation[key] = encode_image(obs_t[key])

    if state_key not in obs_t:
        raise KeyError(f"Missing expected state key in env-preprocessed observation: {state_key}")
    state = _to_numpy(obs_t[state_key])
    if state.ndim > 1:
        state = state[0]
    observation[state_key] = state.reshape(-1).astype(np.float32).tolist()

    task = obs_t.get("task", "")
    if isinstance(task, (list, tuple)):
        language = str(task[0]) if task else ""
    else:
        language = str(task)

    return {"observation": observation, "language": language}


class RemotePolicyClient:
    def __init__(self, server_url: str, cfg: dict, camera_keys: list[str], state_key: str):
        self.server_url = server_url.rstrip("/")
        self.cfg = cfg
        self.timeout = float(cfg["inference"].get("request_timeout_sec", 10.0))
        self.max_retries = int(cfg["inference"].get("max_retries", 3))
        self.camera_keys = list(camera_keys)
        self.state_key = str(state_key)

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> requests.Response:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.server_url}{path}",
                    json=payload,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                wait = 0.5 * attempt
                logging.warning(
                    "remote policy request failed (%s/%s) for %s: %s; retrying in %.1fs",
                    attempt,
                    self.max_retries,
                    path,
                    exc,
                    wait,
                )
                time.sleep(wait)
        raise RuntimeError(f"Remote policy request failed for {path}: {last_error}")

    def health(self) -> dict[str, Any]:
        resp = requests.get(f"{self.server_url}/health", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def reset(self) -> None:
        self._request("/reset", payload={})

    def select_action(self, obs_t: dict[str, Any]) -> torch.Tensor:
        payload = build_payload(obs_t, self.camera_keys, self.state_key)
        resp = self._request("/act", payload=payload)
        action = np.asarray(resp.json()["action"], dtype=np.float32)
        if action.ndim == 1:
            action = action[None, :]
        return torch.from_numpy(action)



def run_eval(server_url: str, cfg: dict) -> dict[str, Any]:
    libero_cfg = cfg["libero"]
    outdir = Path(libero_cfg.get("outdir", "outputs/lerobot_eval_smolvla_remote"))
    outdir.mkdir(parents=True, exist_ok=True)
    run_name = str(libero_cfg.get("run_name", "remote_eval"))
    run_dir = _make_run_dir(outdir, run_name)
    _setup_logging(run_dir / "runner.log")

    requested_policy_type = str(cfg["lerobot"]["policy"].get("type", "smolvla"))
    logging.info("Starting remote %s LIBERO eval against Kaggle server", requested_policy_type)
    logging.info("Run dir: %s", run_dir)
    logging.info("Server URL: %s", server_url)

    collector_layout_helper = None
    if _cfg_bool(libero_cfg.get("collector_layout_rand", False), default=False):
        task_suite = str(libero_cfg["task_suite"])
        is_tri_color = task_suite == "tri_color_cube_sorting"
        if is_tri_color:
            from lerobot.scripts.lerobot_record_ur5_cube_sorting_streamlined import (
                SmolVLAUR5SortingCollector,
                build_internal_args,
                parse_args as parse_collect_args,
            )
        else:
            from lerobot.scripts.lerobot_record_ur5_cube_sorting import UR5SortingCollector, parse_args as parse_collect_args

        argv_backup = list(sys.argv)
        try:
            sys.argv = ["lerobot_record_ur5_cube_sorting_streamlined.py" if is_tri_color else "lerobot_record_ur5_cube_sorting.py"]
            collect_cli = parse_collect_args()
        finally:
            sys.argv = argv_backup

        collect_cli.suite = task_suite
        collect_cli.layout_rand = "true"
        if is_tri_color:
            collect_cli.layout_randomization_mode = str(libero_cfg.get("collector_layout_randomization_mode", "uniform"))
            collect_cli.layout_uniform_max_candidates = int(libero_cfg.get("collector_layout_uniform_max_candidates", 5000))
        collect_cli.layout_curriculum_mode = str(libero_cfg.get("collector_layout_curriculum_mode", "none"))
        collect_cli.layout_curriculum_red_bin_x = float(libero_cfg.get("collector_layout_red_bin_x", -0.20))
        collect_cli.layout_curriculum_red_bin_y = float(libero_cfg.get("collector_layout_red_bin_y", -0.04))
        collect_cli.layout_curriculum_green_bin_x = float(libero_cfg.get("collector_layout_green_bin_x", 0.00))
        collect_cli.layout_curriculum_green_bin_y = float(libero_cfg.get("collector_layout_green_bin_y", -0.04))
        collect_cli.layout_curriculum_grid_x = int(libero_cfg.get("collector_layout_grid_x", 14))
        collect_cli.layout_curriculum_grid_y = int(libero_cfg.get("collector_layout_grid_y", 10))
        collect_cli.layout_curriculum_jitter = float(libero_cfg.get("collector_layout_jitter", 0.004))
        collect_cli.layout_curriculum_phase_stride = int(libero_cfg.get("collector_layout_phase_stride", 1))
        collect_cli.layout_curriculum_cube_stride = int(libero_cfg.get("collector_layout_cube_stride", 19))
        collect_cli.layout_curriculum_phase_tries = int(libero_cfg.get("collector_layout_phase_tries", 96))
        collect_cli.layout_mode_policy = str(libero_cfg.get("collector_layout_mode_policy", "random"))
        collect_cli.layout_mirror_mode = str(libero_cfg.get("collector_layout_mirror_mode", "none" if is_tri_color else "seed_toggle"))
        collect_cli.layout_wrong_bin_prob = float(libero_cfg.get("collector_layout_wrong_bin_prob", 0.25))
        collect_cli.layout_rand_settle_steps = int(libero_cfg.get("collector_layout_rand_settle_steps", 6))
        collect_cli.layout_post_settle_retries = int(libero_cfg.get("collector_layout_post_settle_retries", 8))
        collect_cli.layout_sample_tries = int(libero_cfg.get("collector_layout_sample_tries", 1200))
        collect_cli.layout_side_margin = float(libero_cfg.get("collector_layout_side_margin", 0.03))
        collect_cli.layout_global_y_offset = float(libero_cfg.get("collector_layout_global_y_offset", 0.0))
        collect_cli.layout_min_bin_dist = float(libero_cfg.get("collector_layout_min_bin_dist", 0.18))
        collect_cli.layout_min_cube_dist = float(libero_cfg.get("collector_layout_min_cube_dist", 0.095))
        collect_cli.layout_min_cube_bin_dist = float(libero_cfg.get("collector_layout_min_cube_bin_dist", 0.12))
        collect_cli.balance_source_sides = str(libero_cfg.get("collector_balance_source_sides", False if is_tri_color else True)).lower()
        collect_cli.balance_side_tolerance = int(libero_cfg.get("collector_balance_side_tolerance", 2))
        collect_cli.curriculum_split = "all"
        for cfg_name in (
            "collector_layout_bin_x_min",
            "collector_layout_bin_x_max",
            "collector_layout_bin_y_min",
            "collector_layout_bin_y_max",
            "collector_layout_cube_x_min",
            "collector_layout_cube_x_max",
            "collector_layout_cube_y_min",
            "collector_layout_cube_y_max",
        ):
            value = libero_cfg.get(cfg_name)
            if value is not None:
                setattr(collect_cli, cfg_name.replace("collector_", ""), float(value))

        if is_tri_color:
            collect_args = build_internal_args(collect_cli)
            collector_layout_helper = SmolVLAUR5SortingCollector(collect_args)
        else:
            collect_args = collect_cli
            collector_layout_helper = UR5SortingCollector(collect_args)
        logging.info(
            "Remote eval collector layout randomization enabled | suite=%s randomization=%s mode=%s red=(%.3f,%.3f) green=(%.3f,%.3f)",
            task_suite,
            str(getattr(collect_args, "layout_randomization_mode", "legacy")),
            str(getattr(collect_args, "layout_curriculum_mode", "none")),
            collect_args.layout_curriculum_red_bin_x,
            collect_args.layout_curriculum_red_bin_y,
            collect_args.layout_curriculum_green_bin_x,
            collect_args.layout_curriculum_green_bin_y,
        )

    envs = None
    try:
        env_cfg = make_env_config(
            "libero",
            task=libero_cfg["task_suite"],
            camera_name=str(libero_cfg.get("camera_name", "agentview_image,robot0_eye_in_hand_image")),
            control_mode=str(libero_cfg.get("control_mode", "relative")),
            fps=int(libero_cfg.get("fps", 10)),
            episode_length=int(libero_cfg.get("episode_length", 250)),
            observation_width=int(libero_cfg.get("observation_width", libero_cfg.get("image_size", [256, 256])[1])),
            observation_height=int(libero_cfg.get("observation_height", libero_cfg.get("image_size", [256, 256])[0])),
            robot=libero_cfg.get("robot"),
            init_states=_cfg_bool(libero_cfg.get("init_states", False), default=False),
        )
        envs = make_env(env_cfg, n_envs=1, use_async_envs=False, trust_remote_code=False)

        if libero_cfg["task_suite"] not in envs:
            raise KeyError(f"Suite '{libero_cfg['task_suite']}' not found. Available: {list(envs.keys())}")
        if int(libero_cfg["task_id"]) not in envs[libero_cfg["task_suite"]]:
            raise KeyError(
                f"Task id {libero_cfg['task_id']} not found. "
                f"Available: {list(envs[libero_cfg['task_suite']].keys())}"
            )
        env = envs[libero_cfg["task_suite"]][int(libero_cfg["task_id"])]

        policy_errors = []
        policy_source = None
        model_dir = None
        repo_cfg = None
        policy_candidates = []
        model_repo = cfg["huggingface"].get("model_repo")
        base_policy = cfg["lerobot"]["policy"].get("path")
        for candidate in [model_repo, base_policy]:
            if candidate and candidate not in policy_candidates:
                policy_candidates.append(str(candidate))

        for candidate in policy_candidates:
            try:
                maybe_model_dir = resolve_model_dir(candidate)
                maybe_repo_cfg = _load_repo_config_json(maybe_model_dir)
                policy_source = candidate
                model_dir = maybe_model_dir
                repo_cfg = maybe_repo_cfg
                break
            except Exception as exc:
                policy_errors.append(f"{candidate}: {exc}")

        if policy_source is None or model_dir is None or repo_cfg is None:
            raise RuntimeError(
                "Unable to resolve a policy source for remote eval. Tried: " + "; ".join(policy_errors)
            )

        resolved_policy_type = str(repo_cfg.get("type", requested_policy_type))
        policy_cfg_obj = make_policy_config(policy_type=resolved_policy_type, pretrained_path=model_dir, device="cpu")
        policy_cfg = _unwrap_policy_cfg(policy_cfg_obj)
        policy_cfg = _patch_cfg_from_repo_json(policy_cfg, repo_cfg)
        if hasattr(policy_cfg, "pretrained_path"):
            _safe_setattr(policy_cfg, "pretrained_path", model_dir)
        if hasattr(policy_cfg, "path"):
            _safe_setattr(policy_cfg, "path", model_dir)
        if hasattr(policy_cfg, "device"):
            _safe_setattr(policy_cfg, "device", "cpu")
        if cfg["lerobot"]["policy"].get("n_action_steps") is not None and hasattr(policy_cfg, "n_action_steps"):
            _safe_setattr(policy_cfg, "n_action_steps", int(cfg["lerobot"]["policy"]["n_action_steps"]))
        policy_cfg = _coerce_feature_maps(policy_cfg)

        policy_cfg_for_processors = _coerce_feature_maps(policy_cfg)
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(
            env_cfg=env_cfg,
            policy_cfg=policy_cfg_for_processors,
        )
        state_mode, expected_state_dim = _infer_state_extractor_mode(policy_cfg_for_processors)
        if expected_state_dim is None:
            expected_state_dim = _load_expected_state_dim_from_train_config(Path(model_dir))
            if expected_state_dim == 8:
                state_mode = "observation.state(8d)"
        camera_keys, state_key = _infer_policy_observation_contract(
            policy_cfg_for_processors,
            [str(key) for key in libero_cfg.get("camera_keys", [])],
            str(libero_cfg.get("robot_state_key", "observation.state")),
        )
        logging.info("Remote eval contract | cameras=%s state_key=%s", camera_keys, state_key)
        logging.info("State extractor mode: %s | expected_state_dim=%s", state_mode, expected_state_dim)

        remote_policy = RemotePolicyClient(server_url, cfg, camera_keys=camera_keys, state_key=state_key)
        health = remote_policy.health()
        logging.info("Remote server health: %s", health)

        meta = {
            "run_dir": str(run_dir),
            "server_url": server_url,
            "model_dir": str(model_dir),
            "policy_source": policy_source,
            "env_cfg": _dump_config(env_cfg),
            "policy_cfg": _dump_config(policy_cfg_for_processors),
            "repo_config_json": repo_cfg,
            "resolved_policy_type": resolved_policy_type,
            "health": health,
            "libero_cfg": _jsonable(libero_cfg),
            "camera_keys": camera_keys,
            "state_key": state_key,
        }
        (run_dir / "run_meta.json").write_text(
            json.dumps(meta, indent=2, default=_jsonable),
            encoding="utf-8",
        )

        video_path = run_dir / "rollout.mp4" if _cfg_bool(libero_cfg.get("record_video", False), default=False) else None
        summary = run_episode(
            env,
            policy=remote_policy,
            env_preprocessor=env_preprocessor,
            env_postprocessor=env_postprocessor,
            preprocessor=IdentityProcessor(),
            postprocessor=IdentityProcessor(),
            prompt_override=_cfg_prompt_override(libero_cfg),
            max_steps=int(libero_cfg.get("max_steps_per_episode", 250)),
            jsonl_path=run_dir / f"episode_seed{int(libero_cfg.get('seed', 0))}_task{int(libero_cfg['task_id'])}.jsonl",
            print_every=int(libero_cfg.get("print_every", 1)),
            seed=int(libero_cfg.get("seed", 0)),
            use_amp=False,
            device=get_safe_torch_device("cpu", log=True),
            record_video=_cfg_bool(libero_cfg.get("record_video", False), default=False),
            video_path=video_path,
            video_camera=str(libero_cfg.get("video_camera", "agentview_image")),
            video_fps=int(libero_cfg.get("video_fps", 20)),
            video_max_seconds=float(libero_cfg.get("video_max_seconds", 5.0)),
            video_rotate=int(libero_cfg.get("video_rotate", 180)),
            frame_every=int(libero_cfg.get("frame_every", 1)),
            step_mode="continuous",
            sleep_sec=0.0,
            pause_every=50,
            state_mode=state_mode,
            collector_warmup_steps=int(libero_cfg.get("collector_warmup_steps", 1)),
            collector_warmup_gripper_cmd=float(libero_cfg.get("collector_warmup_gripper_cmd", -1.0)),
            collector_layout_helper=collector_layout_helper,
        )

        summary_out = {
            **summary,
            "video_path": str(video_path) if video_path is not None else None,
            "run_dir": str(run_dir),
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary_out, indent=2, default=_jsonable),
            encoding="utf-8",
        )
        logging.info("Remote eval complete: %s", summary_out)
        return summary_out
    finally:
        if envs is not None:
            close_envs(envs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server_url", required=True, help="ngrok URL of Kaggle inference server")
    args = parser.parse_args()

    cfg = load_config()
    run_eval(server_url=args.server_url, cfg=cfg)
