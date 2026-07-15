#!/usr/bin/env python3
"""
Run a SmolVLA policy in LIBERO.

Works with:
- HF repo id: HuggingFaceVLA/smolvla_libero
- Local snapshot dir (downloaded by snapshot_download)

Key fixes:
- Always resolve HF repo -> local directory first (avoids hf_hub_download local-path validation issues)
- Ensure we instantiate the *exact* architecture described by the repo's config.json (prevents 480↔720 mismatch)
- Convert cfg.input_features / cfg.output_features dict specs into objects that have `.type`
  (LeRobot's validate_visual_features_consistency expects v.type == FeatureType.VISUAL)
- Default LIBERO control-mode to `relative` (your libero wrapper rejects `delta`)


Run Command:
export MUJOCO_GL=egl

python -m lerobot.scripts.lerobot_run_smolvla \
  --policy-path HuggingFaceVLA/smolvla_libero \
  --env-type libero \
  --libero-suite libero_spatial \
  --libero-task-id 0 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --prompt "put the mug in the bowl" \
  --control-mode relative \
  --n-envs 1 \
  --print-every 1 \
  --outdir outputs/policy_runner_test \
  --device cuda \
  --amp

"""

from __future__ import annotations

import argparse
import json
import logging
import os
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

from lerobot.envs.factory import make_env, make_env_config, make_env_pre_post_processors
from lerobot.envs.utils import add_envs_task, close_envs, preprocess_observation
from lerobot.policies.factory import make_policy, make_policy_config, make_pre_post_processors
from lerobot.policies.utils import FeatureType  # IMPORTANT: must be the same enum used by validate_visual_features_consistency
from lerobot.utils.utils import get_safe_torch_device


# -----------------------------
# Utilities
# -----------------------------
def _is_valid_local_policy_dir(path: Path) -> bool:
    """A local policy dir must contain config + either full-model or PEFT adapter weights."""
    if not path.is_dir():
        return False
    has_cfg = (path / "config.json").is_file()
    has_full_weights = (path / "model.safetensors").is_file() or (path / "pytorch_model.bin").is_file()
    has_adapter_weights = (path / "adapter_model.safetensors").is_file() and (
        path / "adapter_config.json"
    ).is_file()
    return bool(has_cfg and (has_full_weights or has_adapter_weights))


def _sorted_local_policy_dirs(pattern: str) -> list[Path]:
    dirs = []
    for p in Path(".").glob(pattern):
        if _is_valid_local_policy_dir(p):
            dirs.append(p.resolve())
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return dirs


def _find_local_policy_fallback(path: str) -> Path | None:
    """
    Try to recover from missing/private HF repo ids by finding a local checkpoint.
    This is especially useful for local fine-tuned aliases such as
    `HuggingFaceVLA/smolvla_ur5_cube_sorting`.
    """
    candidates: list[Path] = []

    # If user passed a local path-like string, try it directly first.
    raw = Path(path).expanduser()
    if _is_valid_local_policy_dir(raw):
        candidates.append(raw.resolve())

    # If this specific alias is used, search common fine-tune output locations.
    if path.strip() == "HuggingFaceVLA/smolvla_ur5_cube_sorting":
        candidates.extend(_sorted_local_policy_dirs("outputs/train/*/checkpoints/last/pretrained_model"))
        candidates.extend(_sorted_local_policy_dirs("outputs/train/*/checkpoints/*/pretrained_model"))

    # Generic fallback for any missing HF path: most recent local SmolVLA checkpoint.
    if not candidates:
        candidates.extend(_sorted_local_policy_dirs("outputs/train/*/checkpoints/last/pretrained_model"))
        candidates.extend(_sorted_local_policy_dirs("outputs/train/*/checkpoints/*/pretrained_model"))

    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique: list[Path] = []
    for c in candidates:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique[0] if unique else None


def resolve_model_dir(path: str) -> str:
    """Resolve a model path robustly: local dir, local HF cache, HF repo, then local fallback."""
    local_path = Path(path).expanduser()
    if _is_valid_local_policy_dir(local_path):
        return str(local_path.resolve())

    # Prefer local cache first to avoid unnecessary auth/network failures.
    try:
        return snapshot_download(path, local_files_only=True)
    except Exception:
        pass

    try:
        return snapshot_download(path)
    except Exception as exc:
        fallback = _find_local_policy_fallback(path)
        if fallback is not None:
            logging.warning(
                "Could not resolve '%s' from Hugging Face (%s). Falling back to local checkpoint: %s",
                path,
                type(exc).__name__,
                str(fallback),
            )
            return str(fallback)

        raise RuntimeError(
            "Failed to resolve --policy-path.\n"
            f"  requested: {path}\n"
            "If this is a private/gated Hugging Face repo, login first (`huggingface-cli login`) "
            "or pass a local checkpoint directory containing either "
            "(config.json + model.safetensors) or "
            "(config.json + adapter_model.safetensors + adapter_config.json)."
        ) from exc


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
    )


def _now_ms() -> int:
    return int(time.time() * 1000)


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, Path):
        return str(x)
    return x


def _dump_config(cfg: Any) -> dict[str, Any]:
    if cfg is None:
        return {}
    if is_dataclass(cfg):
        return asdict(cfg)
    if hasattr(cfg, "to_dict"):
        try:
            return cfg.to_dict()
        except Exception:
            pass
    if isinstance(cfg, dict):
        return cfg
    return {"repr": repr(cfg)}


def _extract_success(info: dict) -> list[bool]:
    """
    Gymnasium VectorEnv stores success commonly under:
      info["final_info"]["is_success"]
    """
    if "final_info" in info and isinstance(info["final_info"], dict):
        fi = info["final_info"]
        if "is_success" in fi:
            xs = fi["is_success"]
            if isinstance(xs, (list, tuple, np.ndarray)):
                return [bool(v) for v in xs]
    return []


def _unwrap_policy_cfg(obj: Any) -> Any:
    """
    Some versions may return wrapper objects.
    We want the actual config object passed to make_policy().
    """
    if hasattr(obj, "policy"):
        return getattr(obj, "policy")
    if hasattr(obj, "config"):
        return getattr(obj, "config")
    return obj


def _safe_setattr(obj: Any, name: str, value: Any) -> None:
    try:
        setattr(obj, name, value)
    except Exception:
        # handles frozen dataclasses
        try:
            object.__setattr__(obj, name, value)
        except Exception:
            pass


def _coerce_feature_type(t: Any) -> Any:
    """
    Convert a string type ("visual", "state", "action") into FeatureType enum values.
    Leave FeatureType values unchanged.
    """
    if isinstance(t, FeatureType):
        return t
    if isinstance(t, str):
        key = t.strip().lower()
        if key in ("visual", "image", "pixels", "rgb"):
            return FeatureType.VISUAL
        if key in ("state", "low_dim", "vector", "scalar"):
            # some repos may call this STATE
            return getattr(FeatureType, "STATE", t)
        if key in ("action",):
            return getattr(FeatureType, "ACTION", t)
    return t


def _coerce_feature_spec(v: Any) -> Any:
    """
    Make sure `v` has attribute `.type` comparable to FeatureType.VISUAL.
    - If already has `.type`, keep it.
    - If dict, convert to SimpleNamespace and coerce `type`.
    """
    if hasattr(v, "type"):
        # might still be string; coerce if needed
        try:
            if isinstance(getattr(v, "type"), str):
                _safe_setattr(v, "type", _coerce_feature_type(getattr(v, "type")))
        except Exception:
            pass
        return v

    if isinstance(v, dict):
        d = dict(v)
        d["type"] = _coerce_feature_type(d.get("type"))
        return SimpleNamespace(**d)

    return v


def _coerce_feature_maps(cfg: Any) -> Any:
    """
    Ensure cfg.input_features / cfg.output_features values have `.type`.
    This fixes: AttributeError: 'dict' object has no attribute 'type'
    """
    for attr in ("input_features", "output_features"):
        if hasattr(cfg, attr):
            m = getattr(cfg, attr)
            if isinstance(m, Mapping):
                new_m = {k: _coerce_feature_spec(v) for k, v in m.items()}
                _safe_setattr(cfg, attr, new_m)
    return cfg


def _load_repo_config_json(model_dir: str) -> dict[str, Any]:
    """
    Load config.json from the resolved snapshot directory.
    This is the authoritative architecture definition for the checkpoint.
    """
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Missing config.json in model dir: {model_dir}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _patch_cfg_from_repo_json(policy_cfg: Any, repo_cfg: dict[str, Any]) -> Any:
    """
    Force the runner-constructed config object to match the repo's config.json.

    Why: some LeRobot versions start from defaults (base-like) and only partially override.
    That causes the classic 480↔720 expert width mismatch when loading smolvla_libero weights.
    """
    # Shallow patch: for every key in repo config, if the policy_cfg has that attribute, set it.
    # This is intentionally broad so we don't miss silent arch fields (expert_width_multiplier, num_vlm_layers, etc.).
    for k, v in repo_cfg.items():
        if k.startswith("_"):
            continue
        if hasattr(policy_cfg, k):
            _safe_setattr(policy_cfg, k, v)

    # Also ensure path/device fields are consistent
    if "pretrained_path" in repo_cfg and hasattr(policy_cfg, "pretrained_path"):
        _safe_setattr(policy_cfg, "pretrained_path", repo_cfg["pretrained_path"])
    return policy_cfg


def _log_arch_debug(policy_cfg: Any, repo_cfg: dict[str, Any]) -> None:
    """
    Print the 3 fields that most commonly reveal a base-vs-libero mismatch.
    """
    def g(obj: Any, name: str) -> Any:
        return getattr(obj, name, None)

    logging.info("=== ARCH DEBUG (runner cfg vs repo config.json) ===")
    for key in ("expert_width_multiplier", "vlm_model_name", "num_vlm_layers"):
        logging.info(f"runner.{key} = {g(policy_cfg, key)}")
        logging.info(f"repo  .{key} = {repo_cfg.get(key)}")
    logging.info("===============================================")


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
    print_every: int = 1,
    seed: int | None = None,
    use_amp: bool = False,
    device: torch.device | None = None,
) -> dict[str, Any]:
    device = device or torch.device("cpu")
    policy.reset()

    obs, info = env.reset(seed=seed)

    n_envs = env.num_envs
    max_env_steps = env.call("_max_episode_steps")[0]
    hard_max = max_steps if max_steps is not None else int(max_env_steps)

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(jsonl_path, "w", encoding="utf-8")

    done = np.array([False] * n_envs, dtype=bool)
    step = 0
    total_reward = np.zeros((n_envs,), dtype=np.float32)

    autocast_ctx = (
        torch.autocast(device_type=device.type) if (use_amp and device.type in ("cuda", "mps")) else nullcontext()
    )

    try:
        while (not np.all(done)) and step < hard_max:
            t0 = time.perf_counter()

            obs_t = preprocess_observation(obs)

            if prompt_override is not None:
                obs_t["task"] = [prompt_override] * n_envs
            else:
                obs_t = add_envs_task(env, obs_t)

            obs_t = env_preprocessor(obs_t)
            obs_t = preprocessor(obs_t)

            with torch.inference_mode(), autocast_ctx:
                action_t = policy.select_action(obs_t)

            action_t = postprocessor(action_t)
            tr = env_postprocessor({"action": action_t})
            action_t = tr["action"]

            action_np = action_t.detach().cpu().numpy()
            if action_np.ndim != 2:
                raise ValueError(f"Expected action shape (batch, action_dim), got {action_np.shape}")

            obs, reward, terminated, truncated, info = env.step(action_np)

            total_reward += reward.astype(np.float32)
            success = _extract_success(info)
            done = done | terminated | truncated

            dt_ms = (time.perf_counter() - t0) * 1000.0

            log_row = {
                "t_ms": _now_ms(),
                "step": step,
                "prompt": prompt_override,
                "action": _jsonable(action_np),
                "reward": _jsonable(reward),
                "terminated": _jsonable(terminated),
                "truncated": _jsonable(truncated),
                "done": _jsonable(done),
                "success": _jsonable(success),
                "latency_ms": dt_ms,
            }
            f.write(json.dumps(log_row) + "\n")
            f.flush()

            if (step % max(1, print_every)) == 0:
                logging.info(f'prompt="{prompt_override}" step={step} action[0]={action_np[0].tolist()}')

            step += 1

        return {
            "steps": step,
            "total_reward": total_reward.tolist(),
            "done": done.tolist(),
        }
    finally:
        f.close()


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--policy-path", required=True, help="HF repo id OR local directory")
    ap.add_argument("--device", default="cuda", help="cuda/cpu (or cuda:0, etc.)")
    ap.add_argument("--amp", action="store_true", help="Use autocast mixed precision during inference")

    ap.add_argument(
        "--env-type",
        default="libero",
        help="Simulation environment type (currently: libero only)",
    )
    ap.add_argument("--libero-suite", default="libero_spatial")
    ap.add_argument("--libero-task-id", type=int, default=0)
    ap.add_argument(
        "--camera-name",
        default="agentview_image,robot0_eye_in_hand_image",
        help="Comma-separated camera names",
    )
    ap.add_argument("--robot", default=None, help="Robot name override (e.g., Panda, UR5e, Sawyer)")
    ap.add_argument("--init-states", default="true", help="Use init states (true/false)")

    # IMPORTANT: your libero wrapper rejects 'delta'
    ap.add_argument("--control-mode", default="relative", choices=["relative", "absolute"])
    ap.add_argument("--episode-length", type=int, default=250)
    ap.add_argument("--n-envs", type=int, default=1)

    ap.add_argument("--prompt", default="put the mug in the bowl")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--outdir", default="outputs/policy_runner")
    ap.add_argument("--print-every", type=int, default=1)

    args = ap.parse_args()

    def _parse_bool(val: str) -> bool:
        v = str(val).strip().lower()
        if v in {"true", "1", "yes", "y"}:
            return True
        if v in {"false", "0", "no", "n"}:
            return False
        raise ValueError(f"Invalid boolean value: {val}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    _setup_logging(outdir / "runner.log")

    logging.info("Starting SmolVLA policy runner")
    logging.info(f"Args: {vars(args)}")

    device = get_safe_torch_device(args.device, log=True)

    if args.env_type != "libero":
        raise ValueError("This runner currently supports only --env-type libero")

    # ---- Env ----
    env_cfg = make_env_config(
        "libero",
        task=args.libero_suite,
        camera_name=args.camera_name,
        control_mode=args.control_mode,
        episode_length=args.episode_length,
        robot=args.robot,
        init_states=_parse_bool(args.init_states),
    )
    envs = make_env(env_cfg, n_envs=args.n_envs, use_async_envs=False, trust_remote_code=False)

    if args.libero_suite not in envs:
        raise KeyError(f"Suite '{args.libero_suite}' not found. Available: {list(envs.keys())}")
    if args.libero_task_id not in envs[args.libero_suite]:
        raise KeyError(f"Task id {args.libero_task_id} not found. Available: {list(envs[args.libero_suite].keys())}")

    env = envs[args.libero_suite][args.libero_task_id]

    # ---- Policy ----
    model_dir = resolve_model_dir(args.policy_path)
    logging.info(f"Resolved policy to local dir: {model_dir}")

    # Load authoritative repo config.json (this defines the checkpoint architecture)
    repo_cfg = _load_repo_config_json(model_dir)

    # Build a policy config object via factory (keeps compatibility with your LeRobot version)...
    policy_cfg_obj = make_policy_config(policy_type="smolvla", pretrained_path=model_dir, device=str(device))
    policy_cfg = _unwrap_policy_cfg(policy_cfg_obj)

    # ...but then PATCH it to exactly match the repo config.json (prevents base/libero mismatch).
    policy_cfg = _patch_cfg_from_repo_json(policy_cfg, repo_cfg)

    # Force critical fields that should never drift
    if hasattr(policy_cfg, "pretrained_path"):
        _safe_setattr(policy_cfg, "pretrained_path", model_dir)
    if hasattr(policy_cfg, "path"):
        _safe_setattr(policy_cfg, "path", model_dir)
    if hasattr(policy_cfg, "device"):
        _safe_setattr(policy_cfg, "device", str(device))

    # CRITICAL FIX: coerce input/output feature specs to have `.type`
    policy_cfg = _coerce_feature_maps(policy_cfg)

    # Debug checks (this is the fast “am I instantiating the right model?” proof)
    _log_arch_debug(policy_cfg, repo_cfg)

    logging.info(f"Policy cfg (post-patch): {_dump_config(policy_cfg)}")

    # Now instantiate using the patched cfg
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map={})
    policy.eval()

    # Processors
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

    # ---- Rollout ----
    jsonl_path = outdir / "episode_0.jsonl"
    summary = run_episode(
        env,
        policy=policy,
        env_preprocessor=env_preprocessor,
        env_postprocessor=env_postprocessor,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        prompt_override=args.prompt,
        max_steps=args.max_steps,
        jsonl_path=jsonl_path,
        print_every=args.print_every,
        seed=args.seed,
        use_amp=args.amp,
        device=device,
    )

    logging.info(f"Episode summary: {summary}")
    logging.info(f"Saved step log: {jsonl_path}")

    close_envs(envs)
    logging.info("Done.")


if __name__ == "__main__":
    main()
