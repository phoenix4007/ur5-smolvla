#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import copy
import inspect
import json
import logging
import math
import os
import re
import statistics
import sys
import textwrap
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover - optional
    Image = None
    ImageDraw = None
    ImageFont = None

from lerobot.configs.types import FeatureType, NormalizationMode
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.policies.factory import make_policy, make_policy_config, make_pre_post_processors
from lerobot.processor.converters import batch_to_transition, transition_to_batch
from lerobot.scripts.lerobot_run_smolvla import (
    _coerce_feature_maps,
    _load_repo_config_json,
    _patch_cfg_from_repo_json,
    _safe_setattr,
)
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class StageConclusion:
    status: str
    reason: str


@dataclass
class ArtifactPaths:
    dataset_path: Path
    checkpoint_path: Path
    config_path: Path
    train_config_path: Path | None
    output_dir: Path
    report_path: Path
    log_path: Path
    collection_run_config_path: Path | None = None
    collection_log_path: Path | None = None
    eval_log_path: Path | None = None
    eval_info_path: Path | None = None
    ur5_run_meta_path: Path | None = None
    ur5_runner_log_path: Path | None = None


@dataclass
class StageArtifacts:
    markdown_sections: list[str] = field(default_factory=list)
    stage_data: dict[str, Any] = field(default_factory=dict)
    conclusions: dict[int, StageConclusion] = field(default_factory=dict)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated SmolVLA pipeline debugger")
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--stages",
        default="all",
        help="Comma-separated list like 0,1,2 or 'all'",
    )
    parser.add_argument(
        "--video-backend",
        default="torchcodec",
        help="Video backend for LeRobotDataset",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(log_path: Path) -> logging.Logger:
    ensure_dir(log_path.parent)
    logger = logging.getLogger("debug_smolvla_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, set):
        return sorted(json_safe(v) for v in value)
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return repr(value)


def dump_json_safe(data: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(data), f, indent=2, ensure_ascii=False)


def relative_to_repo(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except Exception:
        return str(path.resolve())


def find_first_line(path: Path, pattern: str) -> int | None:
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return None
    for idx, line in enumerate(text.splitlines(), start=1):
        if pattern in line:
            return idx
    return None


def file_ref(path: Path, pattern: str | None = None) -> str:
    line = find_first_line(path, pattern) if pattern else None
    if line is None:
        return relative_to_repo(path)
    return f"{relative_to_repo(path)}:{line}"


def normalize_stage_selection(stages_arg: str) -> list[int]:
    if stages_arg.strip().lower() == "all":
        return list(range(12))
    out = []
    for item in stages_arg.split(","):
        item = item.strip()
        if not item:
            continue
        out.append(int(item))
    return sorted(set(out))


def find_latest(paths: list[Path]) -> Path | None:
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


def same_path(a: Path | None, b: Path | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return a.resolve() == b.resolve()
    except Exception:
        return str(a) == str(b)


def parse_eval_checkpoint_from_log(path: Path) -> Path | None:
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return None
    match = re.search(r"pretrained_path': PosixPath\('([^']+)'\)", text)
    if match:
        ckpt = Path(match.group(1))
        if ckpt.exists():
            return ckpt
    return None


def parse_eval_task_group_from_log(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return None
    match = re.search(r"'task': '([^']+)'", text)
    return match.group(1) if match else None


def parse_motion_profile_scales(log_path: Path | None) -> dict[str, float | None]:
    if log_path is None or not log_path.exists():
        return {"translation_action_scale": None, "rotation_action_scale": None}
    try:
        text = log_path.read_text(encoding="utf-8")
    except Exception:
        return {"translation_action_scale": None, "rotation_action_scale": None}
    match = re.search(r"trans_scale=([-+0-9.]+)\s+rot_scale=([-+0-9.]+)", text)
    if not match:
        return {"translation_action_scale": None, "rotation_action_scale": None}
    return {
        "translation_action_scale": float(match.group(1)),
        "rotation_action_scale": float(match.group(2)),
    }


def parse_boolish(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    return None


def extract_args_block(data: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    args = data.get("args")
    if isinstance(args, dict):
        return args
    return data


def discover_artifacts(args: argparse.Namespace) -> ArtifactPaths:
    outputs_dir = REPO_ROOT / "outputs"
    all_eval_logs = list(outputs_dir.rglob("eval.log"))
    latest_eval_log = find_latest(all_eval_logs)
    eval_ckpt = parse_eval_checkpoint_from_log(latest_eval_log) if latest_eval_log else None

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = eval_ckpt
    if checkpoint_path is None:
        checkpoint_candidates = list(outputs_dir.glob("**/checkpoints/*/pretrained_model"))
        checkpoint_path = find_latest([p for p in checkpoint_candidates if (p / "config.json").exists()])
    if checkpoint_path is None:
        raise FileNotFoundError("Could not auto-discover a checkpoint path.")
    checkpoint_path = checkpoint_path.resolve()

    matching_eval_logs = [p for p in all_eval_logs if same_path(parse_eval_checkpoint_from_log(p), checkpoint_path)]
    latest_eval_log = find_latest(matching_eval_logs) or latest_eval_log

    config_path = (args.config or (checkpoint_path / "config.json")).resolve()
    train_config_path = checkpoint_path / "train_config.json"
    if not train_config_path.exists():
        train_config_path = None

    dataset_path = args.dataset_path
    if dataset_path is None and train_config_path is not None:
        try:
            train_cfg = json.loads(train_config_path.read_text(encoding="utf-8"))
            dataset_root = train_cfg.get("dataset", {}).get("root")
            if dataset_root:
                candidate = Path(dataset_root)
                if not candidate.exists() and str(candidate).startswith("/workspace/"):
                    alt = REPO_ROOT / str(candidate).removeprefix("/workspace/")
                    if alt.exists():
                        candidate = alt
                if candidate.exists():
                    dataset_path = candidate
        except Exception:
            dataset_path = None
    if dataset_path is None:
        dataset_candidates = [p for p in (outputs_dir / "lerobot_datasets").glob("*") if (p / "meta").exists()]
        dataset_path = find_latest(dataset_candidates)
    if dataset_path is None:
        raise FileNotFoundError("Could not auto-discover a dataset path.")
    dataset_path = dataset_path.resolve()

    repo_id = dataset_path.name

    collection_candidates = list((outputs_dir / "libero_collection_artifacts").glob(f"{repo_id}*/run_config.json"))
    exact_collection_candidates = [p for p in collection_candidates if "__shard_" not in p.parent.name]
    collection_run_config_path = find_latest(exact_collection_candidates) or find_latest(collection_candidates)
    collection_log_path = (
        collection_run_config_path.with_name("collector.log") if collection_run_config_path else None
    )
    if collection_log_path is not None and not collection_log_path.exists():
        collection_log_path = None

    eval_log_path = latest_eval_log if latest_eval_log and same_path(parse_eval_checkpoint_from_log(latest_eval_log), checkpoint_path) else None
    eval_info_path = eval_log_path.with_name("eval_info.json") if eval_log_path else None
    if eval_info_path is not None and not eval_info_path.exists():
        eval_info_path = None

    ur5_run_meta_path = find_latest(list((outputs_dir / "policy_runner_libero_to_ur5").glob("*/run_meta.json")))
    ur5_runner_log_path = ur5_run_meta_path.with_name("runner.log") if ur5_run_meta_path else None
    if ur5_runner_log_path is not None and not ur5_runner_log_path.exists():
        ur5_runner_log_path = None

    if args.output_dir is None:
        run_name = (
            f"{dataset_path.name}_{checkpoint_path.parent.name}_{time.strftime('%Y%m%d_%H%M%S')}"
        )
        output_dir = ensure_dir(REPO_ROOT / "outputs" / "debug_smolvla_pipeline" / run_name)
    else:
        output_dir = ensure_dir(args.output_dir.resolve())

    return ArtifactPaths(
        dataset_path=dataset_path,
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        train_config_path=train_config_path.resolve() if train_config_path else None,
        output_dir=output_dir,
        report_path=output_dir / "debug_smolvla_report.md",
        log_path=output_dir / "debug_smolvla.log",
        collection_run_config_path=collection_run_config_path.resolve()
        if collection_run_config_path
        else None,
        collection_log_path=collection_log_path.resolve() if collection_log_path else None,
        eval_log_path=eval_log_path.resolve() if eval_log_path else None,
        eval_info_path=eval_info_path.resolve() if eval_info_path else None,
        ur5_run_meta_path=ur5_run_meta_path.resolve() if ur5_run_meta_path else None,
        ur5_runner_log_path=ur5_runner_log_path.resolve() if ur5_runner_log_path else None,
    )


def is_numeric_array(value: np.ndarray) -> bool:
    return np.issubdtype(value.dtype, np.number) or value.dtype == np.bool_


def guess_image_layout(shape: tuple[int, ...]) -> str:
    if len(shape) < 3:
        return "not_image"
    if shape[-1] in (1, 3, 4) and shape[0] not in (1, 3, 4):
        return "HWC"
    if shape[0] in (1, 3, 4):
        return "CHW"
    return "unknown"


def tensor_stats(value: torch.Tensor | np.ndarray | list[float] | list[int]) -> dict[str, Any]:
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy()
        device = str(value.device)
        dtype = str(value.dtype)
    else:
        arr = np.asarray(value)
        device = None
        dtype = str(arr.dtype)

    out: dict[str, Any] = {
        "shape": list(arr.shape),
        "dtype": dtype,
        "device": device,
    }

    if arr.size == 0:
        out["empty"] = True
        return out

    if is_numeric_array(arr):
        arr64 = arr.astype(np.float64)
        out.update(
            {
                "min": float(np.min(arr64)),
                "max": float(np.max(arr64)),
                "mean": float(np.mean(arr64)),
                "std": float(np.std(arr64)),
            }
        )
        if arr.size <= 32:
            out["values"] = arr.tolist()
        else:
            out["first_values"] = arr.reshape(-1)[:16].tolist()

    if len(arr.shape) >= 3:
        out["channel_order_guess"] = guess_image_layout(tuple(arr.shape))

    return out


def summarize_value(value: Any) -> dict[str, Any]:
    if isinstance(value, torch.Tensor):
        summary = {"type": "torch.Tensor"}
        summary.update(tensor_stats(value))
        return summary
    if isinstance(value, np.ndarray):
        summary = {"type": "numpy.ndarray"}
        summary.update(tensor_stats(value))
        return summary
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if isinstance(value, (bool, int, float, np.generic)):
        return {"type": type(value).__name__, "value": json_safe(value)}
    if isinstance(value, dict):
        return {
            "type": "dict",
            "keys": sorted(value.keys()),
            "items": {k: summarize_value(v) for k, v in value.items()},
        }
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, (int, float, bool, np.generic)) for v in value):
            arr = np.asarray(value)
            summary = {"type": type(value).__name__}
            summary.update(tensor_stats(arr))
            return summary
        return {
            "type": type(value).__name__,
            "length": len(value),
            "items": [summarize_value(v) for v in list(value)[:8]],
        }
    return {"type": type(value).__name__, "repr": repr(value)}


def flatten_summary_lines(value: Any, prefix: str = "") -> list[str]:
    lines: list[str] = []
    if isinstance(value, dict):
        for key, subvalue in value.items():
            lines.extend(flatten_summary_lines(subvalue, f"{prefix}.{key}" if prefix else str(key)))
        return lines

    summary = summarize_value(value)
    path = prefix or "<root>"
    line = f"{path}: {summary['type']}"
    if "shape" in summary:
        line += f" shape={tuple(summary['shape'])}"
    if "dtype" in summary:
        line += f" dtype={summary['dtype']}"
    if "device" in summary and summary["device"] is not None:
        line += f" device={summary['device']}"
    if "min" in summary:
        line += (
            f" min={summary['min']:.6f} max={summary['max']:.6f}"
            f" mean={summary['mean']:.6f} std={summary['std']:.6f}"
        )
    if "channel_order_guess" in summary:
        line += f" channel_order_guess={summary['channel_order_guess']}"
    if "value" in summary:
        line += f" value={summary['value']!r}"
    if "values" in summary:
        line += f" values={summary['values']!r}"
    elif "first_values" in summary:
        line += f" first_values={summary['first_values']!r}"
    lines.append(line)
    return lines


def print_nested_sample_summary(logger: logging.Logger, name: str, sample: dict[str, Any]) -> dict[str, Any]:
    logger.info("Recursive summary for %s", name)
    summary = summarize_value(sample)
    for line in flatten_summary_lines(sample):
        logger.info("  %s", line)
    return summary


def compare_dict_contracts(expected_keys: set[str], actual_keys: set[str]) -> dict[str, list[str]]:
    return {
        "missing": sorted(expected_keys - actual_keys),
        "extra": sorted(actual_keys - expected_keys),
        "common": sorted(expected_keys & actual_keys),
    }


def load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def parse_log_config_dict(log_path: Path) -> dict[str, Any] | None:
    try:
        text = log_path.read_text(encoding="utf-8")
    except Exception:
        return None
    match = re.search(r"bot_eval\.py:\d+\s+({.*?})\nINFO .*?Output dir:", text, re.S)
    if not match:
        return None
    config_str = match.group(1)
    config_str = re.sub(r"PosixPath\('([^']+)'\)", r"'\1'", config_str)
    config_str = re.sub(r"<FeatureType\.([A-Z_]+): '([A-Z_]+)'>", r"'FeatureType.\1'", config_str)
    config_str = re.sub(
        r"<NormalizationMode\.([A-Z_]+): '([A-Z_]+)'>",
        r"'NormalizationMode.\1'",
        config_str,
    )
    try:
        return ast.literal_eval(config_str)
    except Exception:
        return {"raw": config_str}


def array_from_image_tensor(image: torch.Tensor | np.ndarray) -> np.ndarray:
    arr = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
    if arr.ndim != 3:
        raise ValueError(f"Expected image tensor with 3 dims, got {arr.shape}")
    if arr.shape[0] in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
    return arr


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return None
    return float(np.dot(a, b) / (na * nb))


def make_contact_sheet(frames: list[np.ndarray], captions: list[str], path: Path) -> Path | None:
    if Image is None or ImageDraw is None:
        return None

    pil_frames = [Image.fromarray(frame) for frame in frames]
    width = max(frame.width for frame in pil_frames)
    height = max(frame.height for frame in pil_frames)
    caption_height = 52
    sheet = Image.new("RGB", (width * len(pil_frames), height + caption_height), color=(20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default() if ImageFont is not None else None

    for idx, frame in enumerate(pil_frames):
        x = idx * width
        sheet.paste(frame, (x, 0))
        draw.rectangle([x, height, x + width, height + caption_height], fill=(30, 30, 30))
        draw.text((x + 8, height + 8), captions[idx], fill=(255, 255, 255), font=font)

    ensure_dir(path.parent)
    sheet.save(path)
    return path


class DebugSession:
    def __init__(self, artifacts: ArtifactPaths, args: argparse.Namespace, logger: logging.Logger):
        self.artifacts = artifacts
        self.args = args
        self.logger = logger
        self.repo_id = artifacts.dataset_path.name
        self._meta: LeRobotDatasetMetadata | None = None
        self._raw_dataset: LeRobotDataset | None = None
        self._policy_cfg: Any | None = None
        self._train_dataset: LeRobotDataset | None = None
        self._preprocessor = None
        self._postprocessor = None
        self._policy = None
        self._eval_log_config: dict[str, Any] | None = None

    @property
    def meta(self) -> LeRobotDatasetMetadata:
        if self._meta is None:
            self._meta = LeRobotDatasetMetadata(self.repo_id, root=self.artifacts.dataset_path)
        return self._meta

    @property
    def raw_dataset(self) -> LeRobotDataset:
        if self._raw_dataset is None:
            self._raw_dataset = LeRobotDataset(
                self.repo_id,
                root=self.artifacts.dataset_path,
                video_backend=self.args.video_backend,
            )
        return self._raw_dataset

    @property
    def policy_cfg(self) -> Any:
        if self._policy_cfg is None:
            repo_cfg = _load_repo_config_json(str(self.artifacts.checkpoint_path))
            cfg = make_policy_config(
                policy_type="smolvla",
                pretrained_path=self.artifacts.checkpoint_path,
                device=self.args.device,
            )
            cfg = _patch_cfg_from_repo_json(cfg, repo_cfg)
            cfg = _coerce_feature_maps(cfg)
            _safe_setattr(cfg, "device", self.args.device)
            _safe_setattr(cfg, "pretrained_path", self.artifacts.checkpoint_path)
            self._policy_cfg = cfg
        return self._policy_cfg

    @property
    def train_dataset(self) -> LeRobotDataset:
        if self._train_dataset is None:
            delta_timestamps = resolve_delta_timestamps(self.policy_cfg, self.meta)
            self._train_dataset = LeRobotDataset(
                self.repo_id,
                root=self.artifacts.dataset_path,
                delta_timestamps=delta_timestamps,
                video_backend=self.args.video_backend,
            )
        return self._train_dataset

    @property
    def preprocessor(self):
        if self._preprocessor is None or self._postprocessor is None:
            self._preprocessor, self._postprocessor = make_pre_post_processors(
                policy_cfg=self.policy_cfg,
                pretrained_path=str(self.artifacts.checkpoint_path),
                preprocessor_overrides={"device_processor": {"device": self.args.device}},
            )
        return self._preprocessor

    @property
    def postprocessor(self):
        _ = self.preprocessor
        return self._postprocessor

    @property
    def policy(self):
        if self._policy is None:
            cfg = copy.deepcopy(self.policy_cfg)
            _safe_setattr(cfg, "device", self.args.device)
            self._policy = make_policy(cfg=cfg, ds_meta=self.meta)
            self._policy.eval()
        return self._policy

    @property
    def eval_log_config(self) -> dict[str, Any] | None:
        if self._eval_log_config is None and self.artifacts.eval_log_path:
            self._eval_log_config = parse_log_config_dict(self.artifacts.eval_log_path)
        return self._eval_log_config

    def raw_episode_bounds(self, episode_index: int) -> tuple[int, int]:
        ep = self.meta.episodes[episode_index]
        return int(ep["dataset_from_index"]), int(ep["dataset_to_index"])

    def select_raw_indices(self, episode_index: int, sample_index: int, window: int = 3) -> list[int]:
        start, end = self.raw_episode_bounds(episode_index)
        base_idx = sample_index
        if base_idx < start or base_idx >= end:
            base_idx = start
        return [idx for idx in range(base_idx, min(base_idx + window, end))]

    def select_train_indices_for_episode(self, episode_index: int, sample_index: int, count: int = 3) -> list[int]:
        start, end = self.raw_episode_bounds(episode_index)
        base_idx = sample_index
        if base_idx < start or base_idx >= end:
            base_idx = start
        return [idx for idx in range(base_idx, min(base_idx + count, end))]

    def sample_training_indices_uniform(self, n: int) -> list[int]:
        total = len(self.train_dataset)
        if total == 0:
            return []
        if n >= total:
            return list(range(total))
        idxs = np.linspace(0, total - 1, n, dtype=int).tolist()
        return sorted(set(int(i) for i in idxs))


def add_markdown_section(artifacts: StageArtifacts, title: str, body_lines: list[str]) -> None:
    section = [f"## {title}", ""]
    section.extend(body_lines)
    section.append("")
    artifacts.markdown_sections.append("\n".join(section))


def finalize_report(artifacts: StageArtifacts, report_path: Path) -> None:
    preamble = [
        "# SmolVLA Pipeline Debug Report",
        "",
        f"Generated: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "",
        "## Stage Summary",
        "",
    ]
    for stage_idx in sorted(artifacts.conclusions):
        conclusion = artifacts.conclusions[stage_idx]
        preamble.append(f"- Stage {stage_idx}: **{conclusion.status}** - {conclusion.reason}")
    preamble.append("")
    body = "\n".join(preamble + artifacts.markdown_sections)
    report_path.write_text(body, encoding="utf-8")


def stage0_repository_discovery(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    repo_summary = {
        "training_scripts": [
            file_ref(REPO_ROOT / "lerobot/src/lerobot/scripts/lerobot_train.py", "def train("),
        ],
        "rollout_eval_scripts": [
            file_ref(REPO_ROOT / "lerobot/src/lerobot/scripts/lerobot_eval.py", "def rollout("),
            file_ref(
                REPO_ROOT / "lerobot/src/lerobot/scripts/lerobot_run_smolvla.py",
                "def run_episode(",
            ),
            file_ref(
                REPO_ROOT / "lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py",
                "def run_policy_rollout(",
            ),
        ],
        "dataset_loading": [
            file_ref(REPO_ROOT / "lerobot/src/lerobot/datasets/factory.py", "def make_dataset("),
            file_ref(REPO_ROOT / "lerobot/src/lerobot/datasets/lerobot_dataset.py", "class LeRobotDataset"),
            file_ref(
                REPO_ROOT / "lerobot/src/lerobot/datasets/lerobot_dataset.py",
                "def __getitem__(self, idx) -> dict:",
            ),
        ],
        "policy_loading": [
            file_ref(REPO_ROOT / "lerobot/src/lerobot/policies/factory.py", "def make_policy("),
            file_ref(
                REPO_ROOT / "lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py",
                "class SmolVLAPolicy",
            ),
        ],
        "processor_pipeline": [
            file_ref(
                REPO_ROOT / "lerobot/src/lerobot/policies/smolvla/processor_smolvla.py",
                "def make_smolvla_pre_post_processors(",
            ),
            file_ref(REPO_ROOT / "lerobot/src/lerobot/processor/env_processor.py", "class LiberoProcessorStep"),
            file_ref(REPO_ROOT / "lerobot/src/lerobot/envs/utils.py", "def preprocess_observation("),
        ],
        "rename_normalize_tokenize_locations": [
            file_ref(REPO_ROOT / "lerobot/src/lerobot/processor/rename_processor.py", "class RenameObservationsProcessorStep"),
            file_ref(REPO_ROOT / "lerobot/src/lerobot/processor/batch_processor.py", "class AddBatchDimensionProcessorStep"),
            file_ref(REPO_ROOT / "lerobot/src/lerobot/policies/smolvla/processor_smolvla.py", "class SmolVLANewLineProcessor"),
            file_ref(REPO_ROOT / "lerobot/src/lerobot/processor/tokenizer_processor.py", "class TokenizerProcessorStep"),
            file_ref(REPO_ROOT / "lerobot/src/lerobot/processor/device_processor.py", "class DeviceProcessorStep"),
            file_ref(REPO_ROOT / "lerobot/src/lerobot/processor/normalize_processor.py", "class NormalizerProcessorStep"),
        ],
        "current_artifacts": {
            "dataset_path": str(session.artifacts.dataset_path),
            "checkpoint_path": str(session.artifacts.checkpoint_path),
            "config_path": str(session.artifacts.config_path),
            "train_config_path": str(session.artifacts.train_config_path) if session.artifacts.train_config_path else None,
            "collection_run_config_path": str(session.artifacts.collection_run_config_path)
            if session.artifacts.collection_run_config_path
            else None,
            "eval_log_path": str(session.artifacts.eval_log_path) if session.artifacts.eval_log_path else None,
            "ur5_run_meta_path": str(session.artifacts.ur5_run_meta_path) if session.artifacts.ur5_run_meta_path else None,
        },
        "dataset_feature_names": session.meta.names,
        "dataset_feature_shapes": session.meta.shapes,
        "expected_model_input_keys": {
            "images": sorted(session.policy_cfg.image_features.keys()),
            "state": OBS_STATE,
            "language_tokens": OBS_LANGUAGE_TOKENS,
            "language_attention_mask": OBS_LANGUAGE_ATTENTION_MASK,
            "training_action_target": ACTION,
            "action_padding_key_present_in_batch": "action_is_pad",
            "action_padding_key_read_by_model": "actions_id_pad",
        },
        "action_semantics_from_dataset": {
            "names": session.meta.features[ACTION]["names"],
            "shape": session.meta.features[ACTION]["shape"],
            "control_mode_visible_in_code": "relative",
        },
        "model_config": {
            "chunk_size": session.policy_cfg.chunk_size,
            "n_action_steps": session.policy_cfg.n_action_steps,
            "tokenizer_max_length": session.policy_cfg.tokenizer_max_length,
            "resize_imgs_with_padding": session.policy_cfg.resize_imgs_with_padding,
            "max_state_dim": session.policy_cfg.max_state_dim,
            "max_action_dim": session.policy_cfg.max_action_dim,
            "vlm_model_name": session.policy_cfg.vlm_model_name,
        },
    }

    dump_json_safe(repo_summary, session.artifacts.output_dir / "stage00_repository_discovery.json")
    artifacts.stage_data["stage0"] = repo_summary

    lines = [
        f"- Dataset path: `{session.artifacts.dataset_path}`",
        f"- Checkpoint path: `{session.artifacts.checkpoint_path}`",
        f"- Training entry point: `{repo_summary['training_scripts'][0]}`",
        f"- Rollout/eval entry points: `{', '.join(repo_summary['rollout_eval_scripts'])}`",
        f"- Dataset loaders: `{', '.join(repo_summary['dataset_loading'])}`",
        f"- Policy loading path: `{', '.join(repo_summary['policy_loading'])}`",
        f"- Processor path: `{', '.join(repo_summary['processor_pipeline'])}`",
        f"- Observation keys expected by model: `{', '.join(sorted(session.policy_cfg.image_features.keys()) + [OBS_STATE, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK])}`",
        f"- Action key/shape: `{ACTION}` shape={tuple(session.meta.features[ACTION]['shape'])} names={session.meta.features[ACTION]['names']}",
        f"- Visible control mode: `relative`",
        f"- Config chunk_size/n_action_steps: `{session.policy_cfg.chunk_size}/{session.policy_cfg.n_action_steps}`",
        f"- Tokenizer max length: `{session.policy_cfg.tokenizer_max_length}`",
        f"- Resize with padding: `{session.policy_cfg.resize_imgs_with_padding}`",
        "- Important discrepancy already visible: dataset/preprocessor expose `action_is_pad`, but SmolVLA forward reads `actions_id_pad`.",
    ]
    add_markdown_section(artifacts, "Stage 0 - Repository Discovery", lines)
    return StageConclusion("PASS", "Repository paths, local artifacts, and expected SmolVLA contracts were resolved.")


def stage1_raw_sample_inspection(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    raw_sample = session.raw_dataset[session.args.sample_index]
    episode_index = int(raw_sample["episode_index"].item())
    raw_indices = session.select_raw_indices(episode_index, session.args.sample_index, window=3)
    window = []
    for idx in raw_indices:
        item = session.raw_dataset[idx]
        window.append(
            {
                "index": idx,
                "episode_index": int(item["episode_index"].item()),
                "frame_index": int(item["frame_index"].item()),
                "timestamp": float(item["timestamp"].item()),
                "task": item.get("task"),
                "action_summary": summarize_value(item.get("action")),
                "state_summary": summarize_value(item.get("observation.state")),
            }
        )

    raw_summary = print_nested_sample_summary(session.logger, "raw_dataset_sample", raw_sample)
    dump_json_safe(raw_summary, session.artifacts.output_dir / "stage01_raw_sample_summary.json")
    dump_json_safe(window, session.artifacts.output_dir / "stage01_episode_window_summary.json")

    required_checks = {
        "observation.state": tuple(raw_sample["observation.state"].shape) == (8,),
        "observation.images.image": tuple(raw_sample["observation.images.image"].shape) == (3, 256, 256),
        "observation.images.image2": tuple(raw_sample["observation.images.image2"].shape) == (3, 256, 256),
        "task": isinstance(raw_sample["task"], str),
        "action": tuple(raw_sample["action"].shape) == (7,),
    }
    missing_optional = [
        key
        for key in ("done", "reward", "success")
        if key not in raw_sample
    ]

    lines = [
        f"- Raw sample index/episode/frame: `{session.args.sample_index}/{episode_index}/{int(raw_sample['frame_index'].item())}`",
        f"- Raw sample keys: `{', '.join(sorted(raw_sample.keys()))}`",
        f"- Consecutive raw indices inspected: `{raw_indices}`",
        f"- Optional keys not present in dataset sample: `{missing_optional}`",
        f"- Full recursive dump: `{session.artifacts.output_dir / 'stage01_raw_sample_summary.json'}`",
        f"- Episode window dump: `{session.artifacts.output_dir / 'stage01_episode_window_summary.json'}`",
    ]
    add_markdown_section(artifacts, "Stage 1 - Raw Sample Inspection", lines)
    artifacts.stage_data["stage1"] = {
        "raw_sample_summary": raw_summary,
        "episode_window": window,
        "required_checks": required_checks,
        "missing_optional": missing_optional,
    }

    if all(required_checks.values()):
        return StageConclusion("PASS", "Raw dataset sample contains the expected state, image, task, and 7D action keys.")
    return StageConclusion("FAIL", f"Missing or malformed raw sample keys: {required_checks}")


def stage2_processor_pipeline_inspection(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    train_item = session.train_dataset[session.args.sample_index]
    preprocessor = session.preprocessor
    transition = batch_to_transition(train_item)
    snapshots = []
    previous_batch = transition_to_batch(copy.deepcopy(transition))
    snapshots.append(
        {
            "name": "initial",
            "transition_summary": summarize_value(transition),
            "batch_summary": summarize_value(previous_batch),
        }
    )

    for idx, step in enumerate(preprocessor.steps):
        step_name = getattr(step.__class__, "_registry_name", step.__class__.__name__)
        transition = step(transition)
        batch_view = transition_to_batch(copy.deepcopy(transition))
        contract_diff = compare_dict_contracts(set(previous_batch.keys()), set(batch_view.keys()))
        session.logger.info("Processor step %d - %s", idx, step_name)
        for line in flatten_summary_lines(batch_view):
            session.logger.info("  %s", line)
        session.logger.info("  key_diff=%s", contract_diff)
        snapshots.append(
            {
                "index": idx,
                "name": step_name,
                "transition_summary": summarize_value(transition),
                "batch_summary": summarize_value(batch_view),
                "key_diff_vs_previous": contract_diff,
            }
        )
        previous_batch = batch_view

    final_batch = previous_batch
    dump_json_safe(snapshots, session.artifacts.output_dir / "stage02_pipeline_steps.json")
    artifacts.stage_data["stage2"] = {"snapshots": snapshots, "final_batch": summarize_value(final_batch)}

    lines = [
        f"- Training-view sample keys before preprocessing: `{', '.join(sorted(train_item.keys()))}`",
        f"- Processor step count: `{len(preprocessor.steps)}`",
        f"- Final preprocessed keys: `{', '.join(sorted(final_batch.keys()))}`",
        f"- Full per-step dump: `{session.artifacts.output_dir / 'stage02_pipeline_steps.json'}`",
    ]
    add_markdown_section(artifacts, "Stage 2 - Processor Pipeline Inspection", lines)

    required_final_keys = {
        ACTION,
        "action_is_pad",
        OBS_STATE,
        "observation.images.image",
        "observation.images.image2",
        OBS_LANGUAGE_TOKENS,
        OBS_LANGUAGE_ATTENTION_MASK,
    }
    missing = sorted(required_final_keys - set(final_batch.keys()))
    if missing:
        return StageConclusion("FAIL", f"Preprocessor final batch is missing required keys: {missing}")
    return StageConclusion("PASS", "Training preprocessor produced the expected batched, tokenized, normalized sample.")


def stage3_final_model_input_inspection(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    if "stage2" not in artifacts.stage_data:
        raise RuntimeError("Stage 2 data is required before Stage 3.")
    snapshots = artifacts.stage_data["stage2"]["snapshots"]
    final_batch_summary = snapshots[-1]["batch_summary"]
    final_batch = transition_to_batch(
        copy.deepcopy(session.preprocessor.steps and batch_to_transition(session.train_dataset[session.args.sample_index]))
    )
    # Rebuild using the real preprocessor call to avoid relying on serialized summaries.
    final_batch = session.preprocessor(session.train_dataset[session.args.sample_index])

    expected_model_keys = set(session.policy_cfg.image_features.keys()) | {
        OBS_STATE,
        OBS_LANGUAGE_TOKENS,
        OBS_LANGUAGE_ATTENTION_MASK,
        ACTION,
    }
    actual_keys = set(final_batch.keys())
    contract = compare_dict_contracts(expected_model_keys, actual_keys)

    input_summary = {k: summarize_value(v) for k, v in final_batch.items()}
    dump_json_safe(input_summary, session.artifacts.output_dir / "stage03_final_model_input.json")
    artifacts.stage_data["stage3"] = {
        "input_summary": input_summary,
        "contract": contract,
    }

    lines = [
        f"- Final batch keys before SmolVLA call: `{', '.join(sorted(actual_keys))}`",
        f"- Missing expected keys: `{contract['missing']}`",
        f"- Extra keys: `{contract['extra']}`",
        f"- Language token length in this sample: `{tuple(final_batch[OBS_LANGUAGE_TOKENS].shape)}`",
        f"- Image layout/value range: `observation.images.image` {summarize_value(final_batch['observation.images.image'])}",
        f"- State shape: `{tuple(final_batch[OBS_STATE].shape)}`",
        f"- Action padding key present: `{'action_is_pad' in final_batch}`",
        f"- Batch dump: `{session.artifacts.output_dir / 'stage03_final_model_input.json'}`",
    ]
    add_markdown_section(artifacts, "Stage 3 - Final Model Input Inspection", lines)

    if contract["missing"]:
        return StageConclusion("FAIL", f"Final model batch is missing keys: {contract['missing']}")
    return StageConclusion("PASS", "Actual final model input keys and tensor shapes are explicit and internally consistent.")


def stage4_config_checkpoint_feature_contract(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    config_json = load_json(session.artifacts.config_path) or {}
    policy_cfg = session.policy_cfg
    model_forward_line = file_ref(
        REPO_ROOT / "lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py",
        'actions_is_pad = batch.get("actions_id_pad")',
    )

    dataset_action_dim = int(session.meta.features[ACTION]["shape"][0])
    dataset_state_dim = int(session.meta.features[OBS_STATE]["shape"][0])
    configured_action_dim = int(policy_cfg.action_feature.shape[0]) if policy_cfg.action_feature else -1
    configured_state_dim = int(policy_cfg.robot_state_feature.shape[0]) if policy_cfg.robot_state_feature else -1

    pad_bug = {
        "batch_padding_key": "action_is_pad",
        "model_reads_key": "actions_id_pad",
        "source": model_forward_line,
        "samples_with_any_padding_estimate": sum(min(int(ep["length"]), policy_cfg.chunk_size - 1) for ep in session.meta.episodes),
        "dataset_total_samples": session.meta.total_frames,
    }
    pad_bug["fraction_samples_with_any_padding_estimate"] = (
        float(pad_bug["samples_with_any_padding_estimate"]) / float(pad_bug["dataset_total_samples"])
    )

    contract = {
        "model_class": file_ref(
            REPO_ROOT / "lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py",
            "class SmolVLAPolicy",
        ),
        "config_values": {
            "chunk_size": policy_cfg.chunk_size,
            "n_action_steps": policy_cfg.n_action_steps,
            "tokenizer_max_length": policy_cfg.tokenizer_max_length,
            "resize_imgs_with_padding": policy_cfg.resize_imgs_with_padding,
            "max_state_dim": policy_cfg.max_state_dim,
            "max_action_dim": policy_cfg.max_action_dim,
            "normalization_mapping": json_safe(policy_cfg.normalization_mapping),
        },
        "expected_image_features": sorted(policy_cfg.image_features.keys()),
        "expected_state_dim": configured_state_dim,
        "expected_action_dim": configured_action_dim,
        "dataset_state_dim": dataset_state_dim,
        "dataset_action_dim": dataset_action_dim,
        "padding_mask_bug": pad_bug,
        "config_json": config_json,
    }
    dump_json_safe(contract, session.artifacts.output_dir / "stage04_config_contract.json")
    artifacts.stage_data["stage4"] = contract

    lines = [
        f"- Model class: `{contract['model_class']}`",
        f"- Expected image features: `{contract['expected_image_features']}`",
        f"- Expected state/action dims: `{configured_state_dim}/{configured_action_dim}`",
        f"- Dataset state/action dims: `{dataset_state_dim}/{dataset_action_dim}`",
        f"- Chunk size / n_action_steps: `{policy_cfg.chunk_size}/{policy_cfg.n_action_steps}`",
        f"- Tokenizer max length / actual padding mode: `{policy_cfg.tokenizer_max_length}` / `{policy_cfg.pad_language_to}`",
        f"- Padding mask bug source: `{pad_bug['source']}`",
        f"- Estimated fraction of samples with any future-action padding: `{pad_bug['fraction_samples_with_any_padding_estimate']:.3f}`",
        f"- Contract dump: `{session.artifacts.output_dir / 'stage04_config_contract.json'}`",
    ]
    add_markdown_section(artifacts, "Stage 4 - Config Checkpoint Feature Contract", lines)

    if configured_action_dim != dataset_action_dim or configured_state_dim != dataset_state_dim:
        return StageConclusion("FAIL", "Dataset state/action dims do not match checkpoint config.")
    if pad_bug["batch_padding_key"] != pad_bug["model_reads_key"]:
        return StageConclusion(
            "SUSPICIOUS",
            "SmolVLA forward reads `actions_id_pad` while the training batch exposes `action_is_pad`; tail padding is likely unmasked.",
        )
    return StageConclusion("PASS", "Checkpoint config matches dataset feature dims.")


def stage5_stats_normalization_check(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    dataset_stats = session.meta.stats
    normalizer = session.preprocessor.steps[-1]
    normalizer_stats = getattr(normalizer, "_tensor_stats", {})
    raw_batch = session.train_dataset[session.args.sample_index]
    model_features = {**session.policy_cfg.input_features, **session.policy_cfg.output_features}
    normalized_feature_keys = sorted(
        key
        for key, feature in model_features.items()
        if session.policy_cfg.normalization_mapping.get(feature.type) != NormalizationMode.IDENTITY
    )
    ignored_non_model_zero_std_keys = []

    # Grab the batch just before normalizer and after normalizer.
    transition = batch_to_transition(raw_batch)
    pre_norm_batch = transition_to_batch(copy.deepcopy(transition))
    for step in session.preprocessor.steps[:-1]:
        transition = step(transition)
    before_normalizer = transition_to_batch(copy.deepcopy(transition))
    after_normalizer = session.preprocessor(raw_batch)

    std_flags = []
    for key, stats in dataset_stats.items():
        std = np.asarray(stats.get("std", []), dtype=np.float64)
        if std.size == 0:
            continue
        if key not in normalized_feature_keys:
            if np.any(std == 0.0):
                ignored_non_model_zero_std_keys.append({"key": key, "std": std.tolist()})
            continue
        if np.any(std == 0.0):
            std_flags.append({"key": key, "issue": "zero_std", "std": std.tolist()})
        elif np.any(np.abs(std) < 5e-3):
            std_flags.append({"key": key, "issue": "tiny_std", "std": std.tolist()})

    stats_summary = {
        "normalized_feature_keys": normalized_feature_keys,
        "dataset_stats_keys": sorted(dataset_stats.keys()),
        "normalizer_stats_keys": sorted(normalizer_stats.keys()),
        "std_flags": std_flags,
        "ignored_non_model_zero_std_keys": ignored_non_model_zero_std_keys,
        "before_normalizer": {
            OBS_STATE: summarize_value(before_normalizer[OBS_STATE]),
            ACTION: summarize_value(before_normalizer[ACTION]),
        },
        "after_normalizer": {
            OBS_STATE: summarize_value(after_normalizer[OBS_STATE]),
            ACTION: summarize_value(after_normalizer[ACTION]),
        },
    }
    dump_json_safe(stats_summary, session.artifacts.output_dir / "stage05_stats_normalization.json")
    artifacts.stage_data["stage5"] = stats_summary

    lines = [
        f"- Normalized model feature keys: `{stats_summary['normalized_feature_keys']}`",
        f"- Dataset stats keys: `{stats_summary['dataset_stats_keys']}`",
        f"- Normalizer stats keys: `{stats_summary['normalizer_stats_keys']}`",
        f"- Std flags: `{stats_summary['std_flags']}`",
        f"- Ignored non-model zero-std keys: `{stats_summary['ignored_non_model_zero_std_keys']}`",
        f"- Raw vs normalized state summary: `{stats_summary['before_normalizer'][OBS_STATE]}` -> `{stats_summary['after_normalizer'][OBS_STATE]}`",
        f"- Raw vs normalized action summary: `{stats_summary['before_normalizer'][ACTION]}` -> `{stats_summary['after_normalizer'][ACTION]}`",
        f"- Stats dump: `{session.artifacts.output_dir / 'stage05_stats_normalization.json'}`",
    ]
    add_markdown_section(artifacts, "Stage 5 - Dataset Stats And Normalization", lines)

    if any(flag["issue"] == "zero_std" for flag in std_flags):
        return StageConclusion("FAIL", "At least one normalization std is exactly zero.")
    if std_flags:
        return StageConclusion(
            "SUSPICIOUS",
            "Normalized model features include unusually small std values that can amplify rollout deviations.",
        )
    return StageConclusion("PASS", "Stats keys align and normalization looks numerically sane.")


def stage6_temporal_alignment(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    raw_indices = session.select_raw_indices(session.args.episode_index, session.args.sample_index, window=5)
    rows = []
    frames = []
    captions = []
    for idx in raw_indices[:-1]:
        item = session.raw_dataset[idx]
        nxt = session.raw_dataset[idx + 1]
        action = item[ACTION].detach().cpu().numpy().astype(np.float64)
        state = item[OBS_STATE].detach().cpu().numpy().astype(np.float64)
        next_state = nxt[OBS_STATE].detach().cpu().numpy().astype(np.float64)
        delta_state = next_state[:6] - state[:6]
        xyz_cos = cosine_similarity(action[:3], delta_state[:3])
        rot_cos = cosine_similarity(action[3:6], delta_state[3:6])
        rows.append(
            {
                "index": idx,
                "frame_index": int(item["frame_index"].item()),
                "timestamp": float(item["timestamp"].item()),
                "action": action.tolist(),
                "state": state.tolist(),
                "next_state": next_state.tolist(),
                "delta_state": delta_state.tolist(),
                "xyz_cosine_similarity": xyz_cos,
                "rot_cosine_similarity": rot_cos,
            }
        )

    for idx in raw_indices[:3]:
        item = session.raw_dataset[idx]
        frames.append(array_from_image_tensor(item["observation.images.image"]))
        captions.append(
            f"idx={idx} frame={int(item['frame_index'].item())}\naction={np.round(item[ACTION].numpy(), 3).tolist()}"
        )
    sheet_path = make_contact_sheet(
        frames,
        captions,
        session.artifacts.output_dir / f"stage06_episode_{session.args.episode_index:03d}_window.png",
    )

    dump_json_safe(rows, session.artifacts.output_dir / "stage06_temporal_alignment.json")
    artifacts.stage_data["stage6"] = {"rows": rows, "contact_sheet": str(sheet_path) if sheet_path else None}

    lines = [
        f"- Episode/window indices: `{raw_indices}`",
        f"- Contact sheet: `{sheet_path}`" if sheet_path else "- Contact sheet: unavailable (PIL not installed)",
        f"- Temporal dump: `{session.artifacts.output_dir / 'stage06_temporal_alignment.json'}`",
    ]
    add_markdown_section(artifacts, "Stage 6 - Temporal Alignment", lines)

    suspicious = []
    for row in rows:
        xyz = row["xyz_cosine_similarity"]
        if xyz is not None and xyz < 0.0:
            suspicious.append(row["index"])
    if suspicious:
        return StageConclusion("SUSPICIOUS", f"Some action/state transitions have negative xyz cosine similarity: {suspicious}")
    return StageConclusion("PASS", "Consecutive raw samples look temporally aligned; action and next-state deltas are directionally plausible.")


def compare_prediction_to_target(
    session: DebugSession,
    train_index: int,
) -> dict[str, Any]:
    item = session.train_dataset[train_index]
    proc = session.preprocessor(item)
    obs_only = {k: v for k, v in proc.items() if k != ACTION}
    session.policy.reset()
    with torch.inference_mode():
        pred_norm = session.policy.predict_action_chunk(obs_only)
    pred = session.postprocessor(pred_norm)
    pred = pred[:, :, : session.meta.features[ACTION]["shape"][0]]

    gt = item[ACTION].to(pred.device)
    mask = (~item["action_is_pad"]).to(pred.device)
    valid_pred = pred[0, : gt.shape[0], :]
    valid_err = (valid_pred - gt[:, : valid_pred.shape[-1]]).abs()
    valid_err_masked = valid_err[mask[: valid_pred.shape[0]]]
    first_step_err = valid_err[0]

    return {
        "train_index": train_index,
        "episode_index": int(item["episode_index"].item()),
        "frame_index": int(item["frame_index"].item()),
        "predicted_action_shape": list(pred.shape),
        "ground_truth_shape": list(gt.shape),
        "predicted_action_summary": summarize_value(pred),
        "ground_truth_summary": summarize_value(gt),
        "overall_chunk_mae": float(valid_err_masked.mean().item()),
        "per_dim_mae": valid_err_masked.mean(dim=0).detach().cpu().tolist(),
        "first_step_mae": float(first_step_err.mean().item()),
        "first_step_predicted": pred[0, 0, :].detach().cpu().tolist(),
        "first_step_ground_truth": gt[0, :].detach().cpu().tolist(),
        "first_two_predicted_steps": pred[0, :2, :].detach().cpu().tolist(),
        "first_two_ground_truth_steps": gt[:2, :].detach().cpu().tolist(),
        "action_is_pad": item["action_is_pad"].detach().cpu().tolist(),
        "comparison_note": "Prediction uses `policy.predict_action_chunk` on the observation at t; comparison is against dataset future-action target layout generated from delta_timestamps action[0..49].",
    }


def stage7_offline_model_forward(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    indices = session.select_train_indices_for_episode(
        session.args.episode_index,
        session.args.sample_index,
        count=3,
    )
    comparisons = [compare_prediction_to_target(session, idx) for idx in indices]
    dump_json_safe(comparisons, session.artifacts.output_dir / "stage07_offline_forward.json")
    artifacts.stage_data["stage7"] = {"comparisons": comparisons}

    mean_mae = statistics.mean(comp["overall_chunk_mae"] for comp in comparisons)
    lines = [
        f"- Consecutive training indices compared: `{indices}`",
        f"- Mean masked chunk MAE across those samples: `{mean_mae:.6f}`",
        f"- Dump: `{session.artifacts.output_dir / 'stage07_offline_forward.json'}`",
    ]
    add_markdown_section(artifacts, "Stage 7 - Offline Model Forward On Training Samples", lines)

    if mean_mae < 0.08:
        return StageConclusion("PASS", f"Offline train-sample chunk MAE is low ({mean_mae:.4f}); the model has learned local action imitation on seen data.")
    return StageConclusion("SUSPICIOUS", f"Offline train-sample chunk MAE is still high ({mean_mae:.4f}).")


def stage8_memorization_sanity(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    indices = session.sample_training_indices_uniform(session.args.num_samples)
    comparisons = [compare_prediction_to_target(session, idx) for idx in indices]
    overall = [comp["overall_chunk_mae"] for comp in comparisons]
    first_step = [comp["first_step_mae"] for comp in comparisons]
    per_dim = np.asarray([comp["per_dim_mae"] for comp in comparisons], dtype=np.float64)
    summary = {
        "indices": indices,
        "overall_chunk_mae": overall,
        "first_step_mae": first_step,
        "mean_overall_chunk_mae": float(np.mean(overall)),
        "mean_first_step_mae": float(np.mean(first_step)),
        "mean_per_dim_mae": per_dim.mean(axis=0).tolist(),
        "split_notes": {
            "train": "Available and evaluated.",
            "validation": "Not available in this dataset (meta/info.json exposes only train split).",
        },
    }
    dump_json_safe({"summary": summary, "comparisons": comparisons}, session.artifacts.output_dir / "stage08_memorization.json")
    artifacts.stage_data["stage8"] = {"summary": summary, "comparisons": comparisons}

    lines = [
        f"- Uniform training indices: `{indices}`",
        f"- Mean chunk MAE: `{summary['mean_overall_chunk_mae']:.6f}`",
        f"- Mean first-step MAE: `{summary['mean_first_step_mae']:.6f}`",
        f"- Validation split: `{summary['split_notes']['validation']}`",
        f"- Dump: `{session.artifacts.output_dir / 'stage08_memorization.json'}`",
    ]
    add_markdown_section(artifacts, "Stage 8 - Memorization Sanity Check", lines)

    if summary["mean_overall_chunk_mae"] < 0.08:
        return StageConclusion(
            "PASS",
            f"Across {len(indices)} training samples the masked chunk MAE stays low ({summary['mean_overall_chunk_mae']:.4f}), so training-time schema alignment is likely not catastrophically broken.",
        )
    return StageConclusion("SUSPICIOUS", f"Training-set memorization is weak ({summary['mean_overall_chunk_mae']:.4f}).")


def stage9_rollout_contract_mismatch(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    eval_cfg = session.eval_log_config or {}
    eval_env = eval_cfg.get("env") if isinstance(eval_cfg, dict) else {}
    ur5_meta = load_json(session.artifacts.ur5_run_meta_path) or {}
    ur5_args = extract_args_block(ur5_meta)
    collector_cfg = load_json(session.artifacts.collection_run_config_path) or {}
    collector_args = extract_args_block(collector_cfg)

    train_contract = {
        "input_keys": sorted(
            set(session.policy_cfg.image_features.keys())
            | {OBS_STATE, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, ACTION, "action_is_pad"}
        ),
        "image_features": sorted(session.policy_cfg.image_features.keys()),
        "state_shape": list(session.meta.features[OBS_STATE]["shape"]),
        "action_shape": list(session.meta.features[ACTION]["shape"]),
        "action_names": session.meta.features[ACTION]["names"],
        "task_source": "dataset task string stored in tasks.parquet",
    }

    eval_contract = {
        "eval_log_path": str(session.artifacts.eval_log_path) if session.artifacts.eval_log_path else None,
        "env_type": (eval_env or {}).get("task"),
        "camera_name": (eval_env or {}).get("camera_name"),
        "control_mode": (eval_env or {}).get("control_mode"),
        "episode_length": (eval_env or {}).get("episode_length"),
        "init_states": (eval_env or {}).get("init_states"),
        "raw_pixels_to_model": {
            "pixels/agentview_image": "observation.images.image",
            "pixels/robot0_eye_in_hand_image": "observation.images.image2",
            "robot_state.*": OBS_STATE,
        },
        "task_source": "env.task_description/task via add_envs_task()",
        "rollout_code_path": file_ref(
            REPO_ROOT / "lerobot/src/lerobot/scripts/lerobot_eval.py",
            "observation = preprocess_observation(observation)",
        ),
    }

    ur5_contract = {
        "run_meta_path": str(session.artifacts.ur5_run_meta_path) if session.artifacts.ur5_run_meta_path else None,
        "runner_log_path": str(session.artifacts.ur5_runner_log_path)
        if session.artifacts.ur5_runner_log_path
        else None,
        "mapping_mode": ur5_args.get("mapping_mode"),
        "trajectory_command_mode": ur5_args.get("trajectory_command_mode"),
        "pos_scale": ur5_args.get("pos_scale"),
        "rot_scale": ur5_args.get("rot_scale"),
        "panda_pose_source": ur5_args.get("panda_pose_source"),
        "control_mode": ur5_args.get("control_mode"),
        "init_states": parse_boolish(ur5_args.get("init_states")),
        "prompt_source": "prompt override or canonical env task string",
        "execution_mode": "UR5 runner either maps direct deltas or follows mapped Panda absolute pose after stepping LIBERO.",
        "runner_code_path": file_ref(
            REPO_ROOT / "lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py",
            "if mapping_mode == \"action_delta\":",
        ),
    }

    collector_contract = {
        "run_config_path": str(session.artifacts.collection_run_config_path)
        if session.artifacts.collection_run_config_path
        else None,
        "collector_log_path": str(session.artifacts.collection_log_path)
        if session.artifacts.collection_log_path
        else None,
        "suite": collector_cfg.get("suite"),
        "control_mode": collector_args.get("control_mode"),
        "init_states": parse_boolish(collector_args.get("init_states")),
        "translation_action_scale": collector_args.get("translation_action_scale"),
        "rotation_action_scale": collector_args.get("rotation_action_scale"),
    }

    mismatch_flags = [
        "Eval task text source is environment-generated, not dataset-stored.",
        "UR5 runner can execute `panda_absolute_next`, which is not the same contract as directly replaying 7D relative actions.",
        "UR5 runner scales are separate runtime parameters rather than being loaded from dataset collection config.",
    ]
    if collector_contract["init_states"] is not None and ur5_contract["init_states"] is not None:
        if collector_contract["init_states"] != ur5_contract["init_states"]:
            mismatch_flags.append(
                f"Collector init_states={collector_contract['init_states']} but UR5 runner init_states={ur5_contract['init_states']}."
            )
    if eval_contract["init_states"] is not None and ur5_contract["init_states"] is not None:
        if eval_contract["init_states"] != ur5_contract["init_states"]:
            mismatch_flags.append(
                f"LIBERO eval init_states={eval_contract['init_states']} but UR5 runner init_states={ur5_contract['init_states']}."
            )
    if eval_contract["control_mode"] and ur5_contract["control_mode"]:
        if eval_contract["control_mode"] != ur5_contract["control_mode"]:
            mismatch_flags.append(
                f"LIBERO eval control_mode={eval_contract['control_mode']} but UR5 runner control_mode={ur5_contract['control_mode']}."
            )

    result = {
        "training_contract": train_contract,
        "eval_contract": eval_contract,
        "collector_contract": collector_contract,
        "ur5_contract": ur5_contract,
        "mismatch_flags": mismatch_flags,
    }
    dump_json_safe(result, session.artifacts.output_dir / "stage09_rollout_contract.json")
    artifacts.stage_data["stage9"] = result

    lines = [
        f"- Eval rollout path: `{eval_contract['rollout_code_path']}`",
        f"- Eval control_mode/init_states/episode_length: `{eval_contract['control_mode']}/{eval_contract['init_states']}/{eval_contract['episode_length']}`",
        f"- Collector init_states/scales: `{collector_contract['init_states']}` trans=`{collector_contract['translation_action_scale']}` rot=`{collector_contract['rotation_action_scale']}`",
        f"- UR5 runner path: `{ur5_contract['runner_code_path']}`",
        f"- UR5 runner control_mode/init_states/mapping/scale: `{ur5_contract['control_mode']}` / `{ur5_contract['init_states']}` / `{ur5_contract['mapping_mode']}` pos_scale=`{ur5_contract['pos_scale']}` rot_scale=`{ur5_contract['rot_scale']}`",
        f"- Rollout contract dump: `{session.artifacts.output_dir / 'stage09_rollout_contract.json'}`",
    ]
    add_markdown_section(artifacts, "Stage 9 - Rollout Contract Mismatch Check", lines)

    return StageConclusion(
        "SUSPICIOUS",
        "Pure LIBERO eval input shapes match training, but the custom UR5 rollout path uses a different execution contract and runtime scaling parameters.",
    )


def stage10_action_semantics_audit(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    collector_cfg = load_json(session.artifacts.collection_run_config_path) or {}
    collector_args = extract_args_block(collector_cfg)
    collector_log_scales = parse_motion_profile_scales(session.artifacts.collection_log_path)
    ur5_meta = load_json(session.artifacts.ur5_run_meta_path) or {}
    ur5_args = extract_args_block(ur5_meta)
    collection_scale = {
        "translation_action_scale": collector_args.get("translation_action_scale")
        or collector_log_scales["translation_action_scale"],
        "rotation_action_scale": collector_args.get("rotation_action_scale")
        or collector_log_scales["rotation_action_scale"],
    }
    ur5_scale = {
        "pos_scale": ur5_args.get("pos_scale"),
        "rot_scale": ur5_args.get("rot_scale"),
    }

    audit = {
        "dataset_action_names": session.meta.features[ACTION]["names"],
        "dataset_state_names": session.meta.features[OBS_STATE]["names"],
        "collector_action_generation_source": file_ref(
            REPO_ROOT / "lerobot/src/lerobot/scripts/lerobot_record_ur5_cube_sorting.py",
            "raw_rot = (rot_vec_err / rot_scale).astype(np.float32)",
        ),
        "collector_runtime_config": collection_scale,
        "collector_log_path": str(session.artifacts.collection_log_path) if session.artifacts.collection_log_path else None,
        "rollout_action_mapping_source": file_ref(
            REPO_ROOT / "lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py",
            "delta_pos = np.asarray(action[0:3], dtype=np.float64) * float(pos_scale)",
        ),
        "rollout_runtime_config": ur5_scale,
        "evidence": [
            "Dataset names actions as dx, dy, dz, drot_x, drot_y, drot_z, gripper.",
            "Collector config stores translation/rotation action scales used to encode the teacher policy.",
            "UR5 runner applies its own pos_scale/rot_scale at execution time.",
        ],
    }
    if collection_scale["translation_action_scale"] is not None and ur5_scale["pos_scale"] is not None:
        audit["translation_scale_ratio"] = float(ur5_scale["pos_scale"]) / float(
            collection_scale["translation_action_scale"]
        )
    if collection_scale["rotation_action_scale"] is not None and ur5_scale["rot_scale"] is not None:
        audit["rotation_scale_ratio"] = float(ur5_scale["rot_scale"]) / float(
            collection_scale["rotation_action_scale"]
        )
        audit["rotation_scale_abs_ratio"] = float(abs(ur5_scale["rot_scale"])) / float(
            collection_scale["rotation_action_scale"]
        )

    dump_json_safe(audit, session.artifacts.output_dir / "stage10_action_semantics.json")
    artifacts.stage_data["stage10"] = audit

    lines = [
        f"- Dataset action names: `{audit['dataset_action_names']}`",
        f"- Collector scales: `{collection_scale}`",
        f"- UR5 runner scales: `{ur5_scale}`",
        f"- Translation scale ratio (runner / collector): `{audit.get('translation_scale_ratio')}`",
        f"- Rotation scale ratio (runner / collector): `{audit.get('rotation_scale_ratio')}`",
        f"- Action semantics dump: `{session.artifacts.output_dir / 'stage10_action_semantics.json'}`",
    ]
    add_markdown_section(artifacts, "Stage 10 - Action Semantics Audit", lines)

    if (
        collection_scale.get("translation_action_scale") is not None
        and ur5_scale.get("pos_scale") is not None
        and collection_scale.get("rotation_action_scale") is not None
        and ur5_scale.get("rot_scale") is not None
    ):
        translation_match = math.isclose(
            float(collection_scale["translation_action_scale"]),
            float(ur5_scale["pos_scale"]),
            rel_tol=1e-6,
            abs_tol=1e-6,
        )
        rotation_match = math.isclose(
            float(collection_scale["rotation_action_scale"]),
            float(ur5_scale["rot_scale"]),
            rel_tol=1e-6,
            abs_tol=1e-6,
        )
        if not translation_match or not rotation_match:
            return StageConclusion(
                "FAIL",
                "Collector and UR5 rollout use materially different action scales/signs; custom rollout action semantics do not match dataset encoding.",
            )
    return StageConclusion("PASS", "Action semantics evidence is internally consistent.")


def stage11_final_diagnosis(session: DebugSession, artifacts: StageArtifacts) -> StageConclusion:
    stage4 = artifacts.stage_data.get("stage4", {})
    stage8 = artifacts.stage_data.get("stage8", {})
    stage10 = artifacts.stage_data.get("stage10", {})

    ranked = []

    if stage4:
        ranked.append(
            {
                "rank": 1,
                "cause": "Training-time padding mask bug in SmolVLA forward.",
                "evidence": [
                    f"Batch carries `action_is_pad` but model reads `actions_id_pad` at {stage4['padding_mask_bug']['source']}.",
                    f"Estimated fraction of training samples with any future-action padding: {stage4['padding_mask_bug']['fraction_samples_with_any_padding_estimate']:.3f}.",
                ],
                "files": [
                    file_ref(
                        REPO_ROOT / "lerobot/src/lerobot/datasets/lerobot_dataset.py",
                        'f"{key}_is_pad": torch.BoolTensor(',
                    ),
                    file_ref(
                        REPO_ROOT / "lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py",
                        'actions_is_pad = batch.get("actions_id_pad")',
                    ),
                ],
                "next_fix": "Change SmolVLA forward to read `action_is_pad`, then rerun a small overfit training and this debugger.",
            }
        )

    if stage10:
        ranked.append(
            {
                "rank": 2,
                "cause": "Custom UR5 rollout action semantics do not match the dataset collector scales.",
                "evidence": [
                    f"Collector scales: translation={stage10['collector_runtime_config']['translation_action_scale']} rotation={stage10['collector_runtime_config']['rotation_action_scale']}.",
                    f"UR5 runner scales: pos={stage10['rollout_runtime_config']['pos_scale']} rot={stage10['rollout_runtime_config']['rot_scale']}.",
                    f"Translation ratio={stage10.get('translation_scale_ratio')}, rotation ratio={stage10.get('rotation_scale_ratio')}.",
                ],
                "files": [
                    stage10["collector_action_generation_source"],
                    stage10["rollout_action_mapping_source"],
                ],
                "next_fix": "If you use the UR5 rollout path, align `--pos-scale`/`--rot-scale` with the dataset collector or export those scales directly from the collector config.",
            }
        )

    if stage8:
        ranked.append(
            {
                "rank": 3,
                "cause": "The checkpoint can imitate seen training chunks offline, so the dominant failure is likely rollout/behavior gap rather than raw schema breakage.",
                "evidence": [
                    f"Mean training-sample chunk MAE over {len(stage8['summary']['indices'])} samples: {stage8['summary']['mean_overall_chunk_mae']:.4f}.",
                    "Yet the discovered eval artifact for checkpoint 004000 reports 0/5 success.",
                ],
                "files": [
                    str(session.artifacts.eval_log_path) if session.artifacts.eval_log_path else "eval log unavailable",
                    str(session.artifacts.eval_info_path) if session.artifacts.eval_info_path else "eval info unavailable",
                ],
                "next_fix": "After fixing the padding-mask bug, compare offline MAE and rollout success again on the same checkpoint and dataset.",
            }
        )

    ranked.append(
        {
            "rank": 4,
            "cause": "Task/prompt and reset-state sources differ between dataset collection and rollout.",
            "evidence": [
                "Dataset carries task text from tasks.parquet, while eval injects env.task_description/task at runtime.",
                "Eval artifact uses `init_states=False`; collector/runtime parity was not dynamically verified in this run because LIBERO import prompted for interactive dataset-path setup.",
            ],
            "files": [
                file_ref(REPO_ROOT / "lerobot/src/lerobot/scripts/lerobot_eval.py", "observation = add_envs_task(env, observation)"),
                str(session.artifacts.eval_log_path) if session.artifacts.eval_log_path else "eval log unavailable",
            ],
            "next_fix": "Log the exact runtime task string and reset config during your custom rollout, then compare it to the dataset task text and collector config.",
        }
    )

    ranked.append(
        {
            "rank": 5,
            "cause": "State normalization has very small std values on orientation dimensions, which can magnify modest rollout drift.",
            "evidence": [
                "observation.state std contains small values around 0.0017 to 0.0041 on axis-angle dimensions.",
                "This is not a smoking gun by itself, but it increases sensitivity once the policy leaves the demo manifold.",
            ],
            "files": [str(session.artifacts.dataset_path / "meta" / "stats.json")],
            "next_fix": "Plot normalized state trajectories for rollout observations; if they leave the training range quickly, consider clipping or more robust normalization for state.",
        }
    )

    follow_up_commands = [
        f"docker exec lerobot-ur5sim python3 /workspace/scripts/debug_smolvla_pipeline.py --dataset-path {session.artifacts.dataset_path} --checkpoint {session.artifacts.checkpoint_path} --device cuda --num-samples 8",
        f"docker exec lerobot-ur5sim python3 /workspace/scripts/debug_smolvla_pipeline.py --dataset-path /workspace/outputs/lerobot_datasets/stageC_t0_det1ep --checkpoint /path/to/your/stageC/checkpoint/pretrained_model --device cuda",
        "After fixing the padding key, rerun the smallest overfit experiment first, then rerun this debugger stages 7-11.",
    ]

    diagnosis = {"ranked_root_causes": ranked, "follow_up_commands": follow_up_commands}
    dump_json_safe(diagnosis, session.artifacts.output_dir / "stage11_final_diagnosis.json")
    artifacts.stage_data["stage11"] = diagnosis

    lines = ["### Top 5 Most Likely Root Causes", ""]
    for item in ranked:
        lines.append(f"{item['rank']}. {item['cause']}")
        for evidence in item["evidence"]:
            lines.append(f"   - {evidence}")
        lines.append(f"   - Next fix: {item['next_fix']}")
        lines.append(f"   - Files: {', '.join(item['files'])}")
        lines.append("")
    lines.append("### Follow-up Commands")
    lines.append("")
    for cmd in follow_up_commands:
        lines.append(f"- `{cmd}`")
    add_markdown_section(artifacts, "Stage 11 - Final Diagnosis", lines)

    return StageConclusion("PASS", "Final ranked diagnosis generated.")


STAGE_FUNCS = {
    0: stage0_repository_discovery,
    1: stage1_raw_sample_inspection,
    2: stage2_processor_pipeline_inspection,
    3: stage3_final_model_input_inspection,
    4: stage4_config_checkpoint_feature_contract,
    5: stage5_stats_normalization_check,
    6: stage6_temporal_alignment,
    7: stage7_offline_model_forward,
    8: stage8_memorization_sanity,
    9: stage9_rollout_contract_mismatch,
    10: stage10_action_semantics_audit,
    11: stage11_final_diagnosis,
}


def main() -> None:
    args = parse_args()
    selected_stages = normalize_stage_selection(args.stages)
    discovered_artifacts = discover_artifacts(args)
    logger = setup_logging(discovered_artifacts.log_path)

    logger.info("Repository root: %s", REPO_ROOT)
    logger.info("Selected stages: %s", selected_stages)
    logger.info("Dataset path: %s", discovered_artifacts.dataset_path)
    logger.info("Checkpoint path: %s", discovered_artifacts.checkpoint_path)
    logger.info("Output dir: %s", discovered_artifacts.output_dir)

    session = DebugSession(discovered_artifacts, args, logger)
    artifacts = StageArtifacts()

    for stage_idx in selected_stages:
        logger.info("")
        logger.info("========== STAGE %02d ==========", stage_idx)
        try:
            conclusion = STAGE_FUNCS[stage_idx](session, artifacts)
        except Exception as exc:
            logger.exception("Stage %02d failed", stage_idx)
            conclusion = StageConclusion("FAIL", f"{type(exc).__name__}: {exc}")
            dump_json_safe(
                {
                    "stage": stage_idx,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                },
                discovered_artifacts.output_dir / f"stage{stage_idx:02d}_error.json",
            )
        artifacts.conclusions[stage_idx] = conclusion
        logger.info("STAGE %02d CONCLUSION: %s - %s", stage_idx, conclusion.status, conclusion.reason)

    finalize_report(artifacts, discovered_artifacts.report_path)
    dump_json_safe(artifacts.stage_data, discovered_artifacts.output_dir / "debug_smolvla_stage_data.json")
    logger.info("Markdown report written to %s", discovered_artifacts.report_path)
    logger.info("Raw stage data written to %s", discovered_artifacts.output_dir / "debug_smolvla_stage_data.json")


if __name__ == "__main__":
    main()
