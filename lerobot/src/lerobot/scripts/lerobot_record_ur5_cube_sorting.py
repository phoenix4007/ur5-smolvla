#!/usr/bin/env python3

"""
Record autonomous UR5e cube-sorting datasets in simulation.

Highlights:
1) `init_states=false` randomized layout collection (seeded per-episode).
2) Procedural per-episode bin/cube placement randomization with geometric constraints.
3) Explicit layout scenarios (edge/middle/side-by-side/in-line/left-right/wrong-bin) with optional deterministic cycling.
4) Optional randomization analysis + coverage verification (spread stats + seed reproducibility + mode coverage checks).
5) Scripted UR5e expert pick-place teacher (no VLA dependency during collection).
6) Optional sim2real-oriented domain randomization hooks.
7) Direct LeRobotDataset v3 recording with per-episode videos.

Dataset keys produced by this script:
- observation.state              (8,) = [eef_pos(3), eef_axis_angle(3), gripper_qpos(2)]
- observation.images.image       (H,W,3) saved as video feature
- observation.images.image2      (H2,W2,3) saved as video feature
- action                         (7,)
- task                           (string)

Task-language is generated dynamically per reset from actual geometry (robot-relative,
bin-relative, and two-cue templates).

Important processing convention (aligned with official LeRobot LIBERO processor):
- camera frames are stored with a 180-degree rotation
- state stores axis-angle (not quaternion) + two gripper joints
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.factory import make_env, make_env_config
from lerobot.envs.utils import close_envs
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE


DEFAULT_LAYOUT_OUTER_RECT_WIDTH_M = 0.49
DEFAULT_LAYOUT_OUTER_RECT_HEIGHT_M = 0.43
DEFAULT_CUBE_LAYOUT_CENTER_X_M = -0.11
DEFAULT_CUBE_LAYOUT_CENTER_Y_M = -0.06
DEFAULT_BIN_LAYOUT_CENTER_X_M = -0.11
DEFAULT_BIN_LAYOUT_CENTER_Y_M = -0.03
DEFAULT_CUBE_HALF_EXTENT_X_M = 0.0285
DEFAULT_CUBE_HALF_EXTENT_Y_M = 0.0285
DEFAULT_BIN_HALF_EXTENT_X_M = 0.075
DEFAULT_BIN_HALF_EXTENT_Y_M = 0.075
DEFAULT_LAYOUT_ROBOT_REF_EXTRA_Y_M = 0.08


def _bounds_from_center_span(center_x: float, center_y: float, span_x: float, span_y: float) -> dict[str, float]:
    half_x = 0.5 * float(span_x)
    half_y = 0.5 * float(span_y)
    return {
        "x_min": float(center_x) - half_x,
        "x_max": float(center_x) + half_x,
        "y_min": float(center_y) - half_y,
        "y_max": float(center_y) + half_y,
    }


def _bounds_from_outer_footprint_rect(
    center_x: float,
    center_y: float,
    outer_width: float,
    outer_height: float,
    half_extent_x: float,
    half_extent_y: float,
) -> dict[str, float]:
    """Convert an absolute outer-footprint rectangle into legal object-center bounds."""
    half_outer_x = 0.5 * float(outer_width)
    half_outer_y = 0.5 * float(outer_height)
    if half_outer_x <= float(half_extent_x) or half_outer_y <= float(half_extent_y):
        raise ValueError(
            "Outer footprint rectangle is too small for the requested object footprint: "
            f"outer=({outer_width:.4f}, {outer_height:.4f}) object_half=({half_extent_x:.4f}, {half_extent_y:.4f})"
        )
    return {
        "x_min": float(center_x) - half_outer_x + float(half_extent_x),
        "x_max": float(center_x) + half_outer_x - float(half_extent_x),
        "y_min": float(center_y) - half_outer_y + float(half_extent_y),
        "y_max": float(center_y) + half_outer_y - float(half_extent_y),
    }


def _outer_footprint_bounds_from_center_bounds(
    center_bounds: dict[str, float],
    half_extent_x: float,
    half_extent_y: float,
) -> dict[str, float]:
    """Recover the absolute outer-footprint rectangle implied by legal object-center bounds."""
    return {
        "x_min": float(center_bounds["x_min"]) - float(half_extent_x),
        "x_max": float(center_bounds["x_max"]) + float(half_extent_x),
        "y_min": float(center_bounds["y_min"]) - float(half_extent_y),
        "y_max": float(center_bounds["y_max"]) + float(half_extent_y),
    }


DEFAULT_CUBE_LAYOUT_BOUNDS = _bounds_from_outer_footprint_rect(
    DEFAULT_CUBE_LAYOUT_CENTER_X_M,
    DEFAULT_CUBE_LAYOUT_CENTER_Y_M,
    DEFAULT_LAYOUT_OUTER_RECT_WIDTH_M,
    DEFAULT_LAYOUT_OUTER_RECT_HEIGHT_M,
    DEFAULT_CUBE_HALF_EXTENT_X_M,
    DEFAULT_CUBE_HALF_EXTENT_Y_M,
)
DEFAULT_BIN_LAYOUT_BOUNDS = _bounds_from_outer_footprint_rect(
    DEFAULT_BIN_LAYOUT_CENTER_X_M,
    DEFAULT_BIN_LAYOUT_CENTER_Y_M,
    DEFAULT_LAYOUT_OUTER_RECT_WIDTH_M,
    DEFAULT_LAYOUT_OUTER_RECT_HEIGHT_M,
    DEFAULT_BIN_HALF_EXTENT_X_M,
    DEFAULT_BIN_HALF_EXTENT_Y_M,
)


def parse_bool(value: str) -> bool:
    v = str(value).strip().lower()
    if v in {"1", "true", "t", "yes", "y"}:
        return True
    if v in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def parse_int_csv(value: str | None) -> tuple[int, ...]:
    if value is None:
        return tuple()
    text = str(value).strip()
    if not text:
        return tuple()
    vals: list[int] = []
    for part in text.split(","):
        token = part.strip()
        if token:
            vals.append(int(token))
    return tuple(vals)


def curriculum_signature_bucket(signature: str, modulus: int) -> int:
    digest = hashlib.sha1(str(signature).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % int(modulus)


def load_seed_list_file(path: str | Path | None) -> list[int]:
    if path is None:
        return []
    p = Path(path)
    seeds: list[int] = []
    for raw_line in p.read_text().splitlines():
        line = str(raw_line).strip()
        if not line or line.startswith("#"):
            continue
        seeds.append(int(line))
    return seeds


def get_libero_dummy_action(action_dim: int) -> list[float]:
    """Return a no-op action compatible with LIBERO control loops."""
    action = np.zeros((action_dim,), dtype=np.float32)
    if action_dim > 0:
        action[-1] = -1.0
    return action.tolist()


def _parse_chunk_file_indices(path: Path) -> tuple[int, int]:
    chunk_part = path.parent.name.replace("chunk-", "")
    file_part = path.name.replace("file-", "").replace(".parquet", "")
    return int(chunk_part), int(file_part)


def _list_data_parquet_files(dataset_root: Path) -> list[Path]:
    data_dir = dataset_root / "data"
    if not data_dir.exists():
        return []
    files = sorted(data_dir.glob("chunk-*/file-*.parquet"), key=_parse_chunk_file_indices)
    return [p for p in files if p.is_file()]


def _read_total_frames_from_meta(dataset_root: Path) -> int:
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing dataset metadata file: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return int(info.get("total_frames", 0))


def _sum_data_rows(dataset_root: Path) -> int:
    total = 0
    for path in _list_data_parquet_files(dataset_root):
        total += int(pq.ParquetFile(path).metadata.num_rows)
    return total


def _repair_dataset_orphan_rows(dataset_root: Path) -> dict[str, int]:
    """
    Repair interrupted episode writes where data rows were appended but meta episode rows were not.

    We enforce: sum(data parquet rows) == meta/info.json total_frames by trimming orphan tail rows.
    """
    dataset_root = Path(dataset_root)
    expected_rows = _read_total_frames_from_meta(dataset_root)
    actual_rows = _sum_data_rows(dataset_root)
    repaired_rows = 0
    removed_files = 0

    if actual_rows <= expected_rows:
        return {
            "expected_rows": int(expected_rows),
            "actual_rows_before": int(actual_rows),
            "actual_rows_after": int(actual_rows),
            "repaired_rows": int(repaired_rows),
            "removed_files": int(removed_files),
        }

    overflow = int(actual_rows - expected_rows)
    data_files = _list_data_parquet_files(dataset_root)
    if len(data_files) == 0:
        raise RuntimeError("Dataset has overflow rows but data parquet files were not found.")

    for path in reversed(data_files):
        if overflow <= 0:
            break
        row_count = int(pq.ParquetFile(path).metadata.num_rows)
        if overflow >= row_count:
            path.unlink(missing_ok=True)
            repaired_rows += row_count
            removed_files += 1
            overflow -= row_count
            chunk_dir = path.parent
            if chunk_dir.exists() and not any(chunk_dir.iterdir()):
                chunk_dir.rmdir()
            continue

        keep_rows = int(row_count - overflow)
        if keep_rows <= 0:
            raise RuntimeError(f"Invalid trim target for {path} (keep_rows={keep_rows}).")
        table = pq.read_table(path)
        trimmed = table.slice(0, keep_rows)
        tmp_path = path.with_suffix(".parquet.tmp")
        pq.write_table(trimmed, tmp_path, compression="snappy")
        tmp_path.replace(path)
        repaired_rows += int(overflow)
        overflow = 0

    if overflow != 0:
        raise RuntimeError(f"Dataset overflow repair incomplete (remaining overflow={overflow}).")

    actual_rows_after = _sum_data_rows(dataset_root)
    if actual_rows_after != expected_rows:
        raise RuntimeError(
            f"Post-repair mismatch: expected_rows={expected_rows}, actual_rows={actual_rows_after}"
        )

    return {
        "expected_rows": int(expected_rows),
        "actual_rows_before": int(actual_rows),
        "actual_rows_after": int(actual_rows_after),
        "repaired_rows": int(repaired_rows),
        "removed_files": int(removed_files),
    }


def _remove_cli_arg(tokens: list[str], flag: str) -> None:
    while True:
        try:
            idx = tokens.index(flag)
        except ValueError:
            break
        del tokens[idx]
        if idx < len(tokens) and not str(tokens[idx]).startswith("--"):
            del tokens[idx]


def _upsert_cli_arg(tokens: list[str], flag: str, value: Any) -> None:
    _remove_cli_arg(tokens, flag)
    tokens.extend([flag, str(value)])


def _split_episode_counts(total_episodes: int, n_workers: int) -> list[int]:
    if total_episodes <= 0:
        return []
    n_workers = max(1, int(n_workers))
    base = total_episodes // n_workers
    rem = total_episodes % n_workers
    return [base + (1 if i < rem else 0) for i in range(n_workers)]


def _read_tail_lines(path: Path, n: int = 40) -> list[str]:
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []
    return lines[-max(1, int(n)) :]


def _run_parallel_collection_parent(
    args: argparse.Namespace,
    parent_argv_tokens: list[str],
    artifact_run_dir: Path,
) -> bool:
    if int(args.num_collector_workers) <= 1:
        return False
    if bool(args.analysis_only):
        raise ValueError("--num-collector-workers > 1 is not supported with --analysis-only true.")
    if bool(args.log_randomization_stats) or bool(args.verify_seed_behavior) or bool(args.verify_layout_coverage):
        logging.warning(
            "Parallel collection requested with analysis/verification flags enabled. "
            "Auto-disabling analysis flags for worker collection."
        )
        args.log_randomization_stats = False
        args.verify_seed_behavior = False
        args.verify_layout_coverage = False

    target_workers = min(int(args.num_collector_workers), int(args.num_episodes))
    if target_workers <= 1:
        return False

    episode_counts = _split_episode_counts(int(args.num_episodes), target_workers)
    root_parent = Path(args.root).expanduser().resolve()
    final_dataset_root = root_parent / str(args.repo_id)

    if final_dataset_root.exists():
        if not bool(args.overwrite):
            raise FileExistsError(
                f"Parallel target dataset path exists: {final_dataset_root}. "
                "Use --overwrite true or choose another --repo-id."
            )
        shutil.rmtree(final_dataset_root)

    worker_log_dir = artifact_run_dir / "parallel_workers"
    worker_log_dir.mkdir(parents=True, exist_ok=True)

    worker_specs: list[tuple[int, int, str, subprocess.Popen, Path, Any]] = []
    shard_repo_ids: list[str] = []
    for worker_idx, n_eps in enumerate(episode_counts):
        if int(n_eps) <= 0:
            continue
        shard_repo_id = f"{args.repo_id}__shard_{worker_idx:02d}"
        shard_repo_ids.append(shard_repo_id)

        worker_tokens = list(parent_argv_tokens)
        _upsert_cli_arg(worker_tokens, "--repo-id", shard_repo_id)
        _upsert_cli_arg(worker_tokens, "--num-episodes", int(n_eps))
        _upsert_cli_arg(
            worker_tokens,
            "--seed",
            int(args.seed) + worker_idx * int(args.parallel_worker_seed_stride),
        )
        _upsert_cli_arg(worker_tokens, "--num-collector-workers", 1)
        _upsert_cli_arg(worker_tokens, "--parallel-merge-shards", "false")
        _upsert_cli_arg(worker_tokens, "--cleanup-shard-datasets", "false")
        _upsert_cli_arg(worker_tokens, "--overwrite", "true")
        _upsert_cli_arg(worker_tokens, "--analysis-only", "false")
        _upsert_cli_arg(worker_tokens, "--log-randomization-stats", "false")
        _upsert_cli_arg(worker_tokens, "--verify-seed-behavior", "false")
        _upsert_cli_arg(worker_tokens, "--verify-layout-coverage", "false")

        log_path = worker_log_dir / f"worker_{worker_idx:02d}.log"
        log_fh = open(log_path, "w", encoding="utf-8")
        cmd = [sys.executable, "-m", "lerobot.scripts.lerobot_record_ur5_cube_sorting", *worker_tokens]
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            cwd=str(Path.cwd()),
            env=dict(os.environ),
        )
        worker_specs.append((worker_idx, int(n_eps), shard_repo_id, proc, log_path, log_fh))
        logging.info(
            "Started parallel collector worker %d/%d | episodes=%d | seed=%d | repo_id=%s | log=%s",
            worker_idx + 1,
            target_workers,
            int(n_eps),
            int(args.seed) + worker_idx * int(args.parallel_worker_seed_stride),
            shard_repo_id,
            log_path,
        )

    failed_workers: list[dict[str, Any]] = []
    for worker_idx, n_eps, shard_repo_id, proc, log_path, log_fh in worker_specs:
        rc = proc.wait()
        log_fh.close()
        if rc != 0:
            failed_workers.append(
                {
                    "worker_idx": int(worker_idx),
                    "episodes": int(n_eps),
                    "repo_id": shard_repo_id,
                    "returncode": int(rc),
                    "log_path": str(log_path),
                    "log_tail": _read_tail_lines(log_path, n=60),
                }
            )
            continue
        logging.info(
            "Parallel worker %d completed | episodes=%d | repo_id=%s",
            worker_idx + 1,
            int(n_eps),
            shard_repo_id,
        )

    if failed_workers:
        for fw in failed_workers:
            logging.error(
                "Parallel worker failed | idx=%d repo_id=%s returncode=%d log=%s",
                int(fw["worker_idx"]),
                str(fw["repo_id"]),
                int(fw["returncode"]),
                str(fw["log_path"]),
            )
            for line in fw["log_tail"]:
                logging.error("[worker %d] %s", int(fw["worker_idx"]), line)
        raise RuntimeError(
            f"Parallel collection failed in {len(failed_workers)} worker(s). "
            f"See logs under {worker_log_dir}."
        )

    if not bool(args.parallel_merge_shards):
        logging.info("All parallel worker shards completed. Shard merge disabled (--parallel-merge-shards false).")
        if bool(args.cleanup_shard_datasets):
            logging.warning(
                "Ignoring --cleanup-shard-datasets=true because shard merge is disabled; "
                "keeping shards for manual inspection/use."
            )
        summary = {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "parallel_sharded_collect_only",
            "repo_id": str(args.repo_id),
            "num_collector_workers": int(target_workers),
            "worker_episode_counts": [int(x) for x in episode_counts],
            "shard_repo_ids": shard_repo_ids,
            "root_parent": str(root_parent),
        }
        (artifact_run_dir / "parallel_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return True

    logging.info("All parallel worker shards completed. Starting shard merge into %s", final_dataset_root)

    shard_datasets = [
        LeRobotDataset(repo_id=shard_repo_id, root=root_parent / shard_repo_id)
        for shard_repo_id in shard_repo_ids
    ]
    merged_dataset = merge_datasets(
        datasets=shard_datasets,
        output_repo_id=str(args.repo_id),
        output_dir=final_dataset_root,
    )

    merged_episodes = int(merged_dataset.meta.total_episodes)
    merged_frames = int(merged_dataset.meta.total_frames)
    logging.info(
        "Parallel merge complete | repo_id=%s | episodes=%d | frames=%d | root=%s",
        str(args.repo_id),
        merged_episodes,
        merged_frames,
        final_dataset_root,
    )

    if bool(args.push_to_hub):
        merged_dataset.push_to_hub()
        logging.info("Pushed merged parallel dataset to hub: %s", str(args.repo_id))

    if bool(args.cleanup_shard_datasets):
        for shard_repo_id in shard_repo_ids:
            shard_root = root_parent / shard_repo_id
            if shard_root.exists():
                shutil.rmtree(shard_root)
        logging.info("Cleaned up shard datasets under %s", root_parent)

    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "parallel_sharded_collect_and_merge",
        "repo_id": str(args.repo_id),
        "num_collector_workers": int(target_workers),
        "worker_episode_counts": [int(x) for x in episode_counts],
        "shard_repo_ids": shard_repo_ids,
        "merged_dataset_root": str(final_dataset_root),
        "merged_total_episodes": int(merged_episodes),
        "merged_total_frames": int(merged_frames),
    }
    (artifact_run_dir / "parallel_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return True


def _discover_libero_benchmark_root() -> Path | None:
    """Best-effort discovery of local LIBERO benchmark root without importing libero."""
    def _is_valid_root(p: Path) -> bool:
        return p.exists() and (p / "bddl_files").exists() and (p / "init_files").exists()

    env_root = os.environ.get("LIBERO_BENCHMARK_ROOT")
    if env_root:
        p = Path(env_root).expanduser().resolve()
        if _is_valid_root(p):
            return p

    candidates: list[Path] = []

    # Common repo-local layout from this script location.
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / "sim_libero/lerobot-libero/libero/libero")

    # Common layout from the current working directory.
    candidates.append(Path.cwd() / "sim_libero/lerobot-libero/libero/libero")

    for p in candidates:
        if _is_valid_root(p):
            return p.resolve()
    return None


def ensure_libero_config_non_interactive() -> None:
    """Create LIBERO config.yaml when missing so imports never block on input()."""
    cfg_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser().resolve()
    cfg_file = cfg_dir / "config.yaml"
    if cfg_file.exists():
        return

    benchmark_root = _discover_libero_benchmark_root()
    if benchmark_root is None:
        logging.warning(
            "LIBERO config missing at %s and benchmark root could not be auto-discovered. "
            "Set LIBERO_CONFIG_PATH/LIBERO_BENCHMARK_ROOT or pre-create config.yaml.",
            cfg_file,
        )
        return

    cfg_dir.mkdir(parents=True, exist_ok=True)
    text = (
        f"benchmark_root: {benchmark_root}\n"
        f"bddl_files: {benchmark_root / 'bddl_files'}\n"
        f"init_states: {benchmark_root / 'init_files'}\n"
        f"datasets: {benchmark_root.parent / 'datasets'}\n"
        f"assets: {benchmark_root / 'assets'}\n"
    )
    cfg_file.write_text(text, encoding="utf-8")
    logging.info("Created LIBERO config for non-interactive runs: %s", cfg_file)


def _sanitize_token(value: str) -> str:
    s = str(value).strip().replace("/", "__").replace("\\", "__")
    out = []
    for ch in s:
        if ch.isalnum() or ch in {"-", "_", "."}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "run"


def _pad_to_height(image: np.ndarray, target_h: int) -> np.ndarray:
    h, w = image.shape[:2]
    if h == target_h:
        return image
    pad_h = target_h - h
    pad = np.zeros((pad_h, w, 3), dtype=np.uint8)
    return np.concatenate([image, pad], axis=0)


def _normalize_frame_uint8_hwc(frame: np.ndarray, rotate_deg: int) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[2] == 3:
        out = arr
    elif arr.ndim == 3 and arr.shape[0] == 3:
        out = np.transpose(arr, (1, 2, 0))
    else:
        raise ValueError(f"Unexpected frame shape {arr.shape}, expected HxWx3 or 3xHxW.")

    if out.dtype != np.uint8:
        if np.issubdtype(out.dtype, np.floating):
            scale = 255.0 if float(np.nanmax(out)) <= 1.5 else 1.0
            out = np.clip(out * scale, 0.0, 255.0).astype(np.uint8)
        else:
            out = out.astype(np.uint8)

    rot = int(rotate_deg) % 360
    if rot not in (0, 90, 180, 270):
        raise ValueError(f"rotate_deg must be one of 0,90,180,270. Got {rotate_deg}.")
    if rot != 0:
        out = np.rot90(out, k=(rot // 90) % 4).copy()
    return out


def _build_episode_video_frames(frames: list[dict[str, Any]], view: str, rotate_deg: int = 0) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for frame in frames:
        # Dataset frames are stored with canonical 180deg rotation (LIBERO/SmolVLA convention).
        # Additional rotation here is only for artifact MP4 viewing convenience.
        main = _normalize_frame_uint8_hwc(np.asarray(frame[f"{OBS_IMAGES}.image"]), rotate_deg=rotate_deg)
        wrist = _normalize_frame_uint8_hwc(np.asarray(frame[f"{OBS_IMAGES}.image2"]), rotate_deg=rotate_deg)

        if view == "main":
            composed = main
        elif view == "wrist":
            composed = wrist
        else:
            h = max(main.shape[0], wrist.shape[0])
            main_p = _pad_to_height(main, h)
            wrist_p = _pad_to_height(wrist, h)
            composed = np.concatenate([main_p, wrist_p], axis=1)
        out.append(composed)
    return out


def _write_episode_mp4(
    frames: list[dict[str, Any]],
    out_path: Path,
    fps: int,
    view: str,
    rotate_deg: int = 0,
) -> None:
    if not frames:
        return
    import imageio.v2 as imageio  # local import to keep collector import-light

    out_path.parent.mkdir(parents=True, exist_ok=True)
    video_frames = _build_episode_video_frames(frames=frames, view=view, rotate_deg=rotate_deg)
    with imageio.get_writer(str(out_path), fps=fps, codec="libx264", macro_block_size=None) as writer:
        for f in video_frames:
            writer.append_data(f)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=True) + "\n")


@dataclass
class ActionDisturbance:
    delay_steps: int
    noise_std: float
    motion_queue: list[np.ndarray] = field(default_factory=list)


class ExponentialTemporalEnsembler:
    """Temporal ensembling using exponential weights (ACT-like coefficient semantics)."""

    def __init__(self, coeff: float, horizon: int) -> None:
        self.coeff = float(max(0.0, coeff))
        self.horizon = int(max(1, horizon))
        self._history: list[np.ndarray] = []

    def reset(self) -> None:
        self._history = []

    def update(self, action6: np.ndarray) -> np.ndarray:
        a = np.asarray(action6, dtype=np.float32).reshape(6)
        self._history.append(a.copy())
        if len(self._history) > self.horizon:
            self._history.pop(0)
        n = len(self._history)
        weights = np.exp(-self.coeff * np.arange(n, dtype=np.float32))
        weights = weights / max(1e-8, float(weights.sum()))
        stacked = np.stack(self._history, axis=0)
        return np.sum(stacked * weights[:, None], axis=0).astype(np.float32)


@dataclass
class RolloutResult:
    frames: list[dict[str, Any]]
    success: bool
    steps: int
    reason: str
    task_text: str
    task_id: int
    seed: int
    open_cmd: float
    close_cmd: float
    applied_delay_steps: int
    applied_noise_std: float
    layout_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimHandles:
    cube_names: list[str]
    cube_body_ids: list[int]
    cube_collision_geom_ids: list[int]
    cube_visual_geom_ids: list[int]
    table_collision_geom_ids: list[int]
    table_visual_geom_ids: list[int]
    gripper_collision_geom_ids: list[int]
    light_ids: list[int]
    base_geom_friction: np.ndarray
    base_body_mass: np.ndarray
    base_light_diffuse: np.ndarray
    base_light_ambient: np.ndarray
    base_light_specular: np.ndarray
    base_geom_rgba: np.ndarray


@dataclass
class LayoutObjectHandle:
    name: str
    body_id: int
    pose_mode: str  # "qpos" or "body"
    qpos_adr: int | None
    dof_adr: int | None
    base_z: float
    base_quat: np.ndarray


@dataclass
class LayoutHandles:
    cube_names: list[str]
    bin_names: list[str]
    objects: dict[str, LayoutObjectHandle]


class UR5SortingCollector:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self._sim_handles_cache: dict[int, SimHandles] = {}
        self._layout_handles_cache: dict[int, LayoutHandles] = {}
        self._last_layout_meta: dict[str, Any] = {}
        self._temporal_ensembler: ExponentialTemporalEnsembler | None = None
        self._last_ensemble_gripper_cmd: float | None = None

    def language_filter_stats(self) -> dict[str, Any]:
        return {
            "task_text_mode": "canonical_task_description",
            "bddl_language_vocab_size": 0,
            "language_filter_hits": 0,
            "language_filter_misses": 0,
        }

    def _reset_temporal_ensembler(self) -> None:
        if self._temporal_ensembler is not None:
            self._temporal_ensembler.reset()
        self._last_ensemble_gripper_cmd = None

    def _apply_temporal_ensemble(self, desired_action: np.ndarray) -> np.ndarray:
        # This collector uses a scripted closed-loop Cartesian teacher (single-step actions),
        # not chunked policy outputs. Temporal ensembling is intentionally disabled here
        # to avoid cross-phase lag that can break grasp/place stability.
        return np.asarray(desired_action, dtype=np.float32)

    @staticmethod
    def _action_dim(libero_env) -> int:
        direct = getattr(libero_env, "action_dim", None)
        if direct is not None:
            return int(direct)

        inner = getattr(libero_env, "_env", None)
        if inner is not None:
            inner_dim = getattr(inner, "action_dim", None)
            if inner_dim is not None:
                return int(inner_dim)

        action_space = getattr(libero_env, "action_space", None)
        shape = getattr(action_space, "shape", None)
        if shape and len(shape) > 0:
            return int(shape[0])

        raise RuntimeError("Could not infer LIBERO action dimension from the environment.")

    @staticmethod
    def _quat_xyzw_to_axis_angle(quat_xyzw: np.ndarray) -> np.ndarray:
        quat = np.asarray(quat_xyzw, dtype=np.float32).reshape(4)
        # Input convention is (x, y, z, w), matching LIBERO + LeRobot processor.
        quat = quat / max(float(np.linalg.norm(quat)), 1e-8)
        w = float(np.clip(quat[3], -1.0, 1.0))
        den = float(np.sqrt(max(0.0, 1.0 - (w * w))))
        if den <= 1e-10:
            return np.zeros((3,), dtype=np.float32)
        angle = float(2.0 * np.arccos(w))
        axis = quat[:3] / den
        return (axis * angle).astype(np.float32)

    @staticmethod
    def _quat_xyzw_normalize(quat_xyzw: np.ndarray) -> np.ndarray:
        quat = np.asarray(quat_xyzw, dtype=np.float32).reshape(4)
        norm = float(np.linalg.norm(quat))
        if norm < 1e-8:
            return np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return (quat / norm).astype(np.float32)

    @staticmethod
    def _quat_xyzw_conjugate(quat_xyzw: np.ndarray) -> np.ndarray:
        q = UR5SortingCollector._quat_xyzw_normalize(quat_xyzw)
        return np.asarray([-q[0], -q[1], -q[2], q[3]], dtype=np.float32)

    @staticmethod
    def _quat_xyzw_mul(q1_xyzw: np.ndarray, q2_xyzw: np.ndarray) -> np.ndarray:
        x1, y1, z1, w1 = UR5SortingCollector._quat_xyzw_normalize(q1_xyzw)
        x2, y2, z2, w2 = UR5SortingCollector._quat_xyzw_normalize(q2_xyzw)
        x = (w1 * x2) + (x1 * w2) + (y1 * z2) - (z1 * y2)
        y = (w1 * y2) - (x1 * z2) + (y1 * w2) + (z1 * x2)
        z = (w1 * z2) + (x1 * y2) - (y1 * x2) + (z1 * w2)
        w = (w1 * w2) - (x1 * x2) - (y1 * y2) - (z1 * z2)
        return UR5SortingCollector._quat_xyzw_normalize(np.asarray([x, y, z, w], dtype=np.float32))

    @staticmethod
    def _obs_state8(obs: dict[str, Any]) -> np.ndarray:
        eef_pos = np.asarray(obs["robot_state"]["eef"]["pos"][0], dtype=np.float32)
        eef_quat = np.asarray(obs["robot_state"]["eef"]["quat"][0], dtype=np.float32)
        eef_axis_angle = UR5SortingCollector._quat_xyzw_to_axis_angle(eef_quat)
        gripper_qpos = np.asarray(obs["robot_state"]["gripper"]["qpos"][0], dtype=np.float32).reshape(-1)
        if gripper_qpos.shape[0] < 2:
            gripper_qpos = np.pad(gripper_qpos, (0, 2 - gripper_qpos.shape[0]), mode="constant")
        gripper_qpos = gripper_qpos[:2].astype(np.float32)
        return np.concatenate([eef_pos, eef_axis_angle, gripper_qpos], axis=0).astype(np.float32)

    @staticmethod
    def _eef_pos(obs: dict[str, Any]) -> np.ndarray:
        return np.asarray(obs["robot_state"]["eef"]["pos"][0], dtype=np.float32)

    @staticmethod
    def _eef_quat(obs: dict[str, Any]) -> np.ndarray:
        return UR5SortingCollector._quat_xyzw_normalize(
            np.asarray(obs["robot_state"]["eef"]["quat"][0], dtype=np.float32)
        )

    def _rotvec_error_to_target(self, current_quat_xyzw: np.ndarray, target_quat_xyzw: np.ndarray) -> np.ndarray:
        current = self._quat_xyzw_normalize(current_quat_xyzw)
        target = self._quat_xyzw_normalize(target_quat_xyzw)
        # q and -q represent the same orientation; pick shortest branch.
        if float(np.dot(current, target)) < 0.0:
            target = -target
        q_err = self._quat_xyzw_mul(target, self._quat_xyzw_conjugate(current))
        return self._quat_xyzw_to_axis_angle(q_err)

    @staticmethod
    def _with_leading_batch_dim(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: UR5SortingCollector._with_leading_batch_dim(v) for k, v in value.items()}
        if value is None:
            return None
        arr = np.asarray(value)
        return np.expand_dims(arr, axis=0)

    @staticmethod
    def _body_pos(libero_env, object_name: str) -> np.ndarray:
        sim = libero_env._env.sim
        body_name = f"{object_name}_main"
        body_id = sim.model.body_name2id(body_name)
        return np.asarray(sim.data.body_xpos[body_id], dtype=np.float32).copy()

    @staticmethod
    def _cube_positions(libero_env) -> dict[str, np.ndarray]:
        sim = libero_env._env.sim
        out: dict[str, np.ndarray] = {}
        for bid in range(sim.model.nbody):
            name = sim.model.body_id2name(bid)
            if not name:
                continue
            if name.startswith("sorting_cube_") and name.endswith("_main"):
                out[name[:-5]] = np.asarray(sim.data.body_xpos[bid], dtype=np.float32).copy()
        return out

    @staticmethod
    def _bin_positions(libero_env) -> dict[str, np.ndarray]:
        sim = libero_env._env.sim
        out: dict[str, np.ndarray] = {}
        for bid in range(sim.model.nbody):
            name = sim.model.body_id2name(bid)
            if not name:
                continue
            if name.startswith("sorting_bin_") and name.endswith("_main"):
                out[name[:-5]] = np.asarray(sim.data.body_xpos[bid], dtype=np.float32).copy()
        return out

    @staticmethod
    def _friction_triplet(sliding: float) -> np.ndarray:
        torsional = max(0.002, sliding * 0.28)
        rolling = max(0.0001, sliding * 0.09)
        return np.asarray([sliding, torsional, rolling], dtype=np.float64)

    @staticmethod
    def _cube_color(name: str) -> str:
        for color in ("red", "green", "blue"):
            if f"_{color}_" in name:
                return color
        return "unknown"

    @staticmethod
    def _bin_color(name: str) -> str:
        for color in ("red", "green", "blue"):
            if f"_{color}_" in name:
                return color
        return "unknown"

    @staticmethod
    def _sample_xy(
        rng: np.random.Generator,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        existing: list[np.ndarray],
        min_dist: float,
        tries: int = 1200,
    ) -> np.ndarray:
        for _ in range(tries):
            p = np.asarray(
                [float(rng.uniform(x_min, x_max)), float(rng.uniform(y_min, y_max))],
                dtype=np.float64,
            )
            if all(float(np.linalg.norm(p - q)) >= min_dist for q in existing):
                return p
        raise RuntimeError("Failed to sample XY point with constraints.")

    @staticmethod
    def _clip_xy(point: np.ndarray, x_min: float, x_max: float, y_min: float, y_max: float) -> np.ndarray:
        p = np.asarray(point, dtype=np.float64).copy()
        p[0] = float(np.clip(p[0], x_min, x_max))
        p[1] = float(np.clip(p[1], y_min, y_max))
        return p

    def _sample_layout_curriculum_positions(
        self,
        handles: LayoutHandles,
        rng: np.random.Generator,
        seed_hint: int | None = None,
        source_cube: str | None = None,
        target_bin: str | None = None,
        reach_ref_xy: np.ndarray | None = None,
        task_text: str | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
        if len(handles.bin_names) < 2:
            raise RuntimeError("Curriculum layout expects at least 2 bins.")
        if len(handles.cube_names) < 2:
            raise RuntimeError("Curriculum layout expects at least 2 cubes.")

        red_bin = next((n for n in handles.bin_names if "_red_" in n), handles.bin_names[0])
        green_bin = next(
            (n for n in handles.bin_names if "_green_" in n and n != red_bin),
            handles.bin_names[1],
        )
        bx_min, bx_max, by_min, by_max = self._effective_bin_bounds()
        cx_min, cx_max, cy_min, cy_max = self._effective_cube_bounds()

        bins: dict[str, np.ndarray] = {
            red_bin: np.asarray(
                [
                    float(self.args.layout_curriculum_red_bin_x),
                    float(self.args.layout_curriculum_red_bin_y),
                ],
                dtype=np.float64,
            ),
            green_bin: np.asarray(
                [
                    float(self.args.layout_curriculum_green_bin_x),
                    float(self.args.layout_curriculum_green_bin_y),
                ],
                dtype=np.float64,
            ),
        }
        bins[red_bin] = self._clip_xy(bins[red_bin], bx_min, bx_max, by_min, by_max)
        bins[green_bin] = self._clip_xy(bins[green_bin], bx_min, bx_max, by_min, by_max)
        if float(np.linalg.norm(bins[red_bin] - bins[green_bin])) < float(self.args.layout_min_bin_dist):
            raise RuntimeError("Curriculum fixed-bin positions violate --layout-min-bin-dist.")

        for extra_bin in handles.bin_names:
            if extra_bin in bins:
                continue
            bins[extra_bin] = self._sample_xy(
                rng,
                bx_min,
                bx_max,
                by_min,
                by_max,
                existing=list(bins.values()),
                min_dist=float(self.args.layout_min_bin_dist),
                tries=300,
            )

        gx = max(2, int(self.args.layout_curriculum_grid_x))
        gy = max(2, int(self.args.layout_curriculum_grid_y))
        x_pad = float(min(0.02, max(0.004, 0.05 * (cx_max - cx_min))))
        y_pad = float(min(0.02, max(0.004, 0.05 * (cy_max - cy_min))))
        xs = np.linspace(cx_min + x_pad, cx_max - x_pad, num=gx, dtype=np.float64)
        ys = np.linspace(cy_min + y_pad, cy_max - y_pad, num=gy, dtype=np.float64)
        bin_clearance = float(self.args.layout_min_cube_bin_dist) + 0.01
        grid_points: list[np.ndarray] = []
        for row_i, y in enumerate(ys):
            cols = range(gx) if (row_i % 2 == 0) else range(gx - 1, -1, -1)
            for col_i in cols:
                p = np.asarray([float(xs[col_i]), float(y)], dtype=np.float64)
                if any(float(np.linalg.norm(p - bp)) < bin_clearance for bp in bins.values()):
                    continue
                grid_points.append(p)
        if len(grid_points) < len(handles.cube_names):
            raise RuntimeError(
                "Curriculum grid has too few valid points. "
                "Increase --layout-curriculum-grid-x/--layout-curriculum-grid-y or relax constraints."
            )

        phase_stride = max(1, int(self.args.layout_curriculum_phase_stride))
        cube_stride = max(1, int(self.args.layout_curriculum_cube_stride))
        jitter = max(0.0, float(self.args.layout_curriculum_jitter))
        phase_base = int(seed_hint if seed_hint is not None else 0)
        names = sorted(handles.cube_names)
        max_phase_tries = min(len(grid_points), max(32, int(self.args.layout_curriculum_phase_tries)))

        for phase_shift in range(max_phase_tries):
            cubes: dict[str, np.ndarray] = {}
            occupied: list[np.ndarray] = []
            anchor_indices: dict[str, int] = {}
            anchor_points: dict[str, list[float]] = {}
            base_idx = (phase_base * phase_stride + phase_shift) % len(grid_points)
            feasible = True

            for i, name in enumerate(names):
                start_idx = (base_idx + i * cube_stride) % len(grid_points)
                placed = False
                for hop in range(len(grid_points)):
                    anchor_idx = (start_idx + hop) % len(grid_points)
                    anchor = np.asarray(grid_points[anchor_idx], dtype=np.float64)
                    for _ in range(4):
                        p = anchor.copy()
                        if jitter > 0.0:
                            p += rng.uniform(-jitter, jitter, size=2)
                        p = self._clip_xy(p, cx_min, cx_max, cy_min, cy_max)
                        if any(float(np.linalg.norm(p - bp)) < float(self.args.layout_min_cube_bin_dist) for bp in bins.values()):
                            continue
                        if any(float(np.linalg.norm(p - q)) < float(self.args.layout_min_cube_dist) for q in occupied):
                            continue
                        cubes[name] = p
                        occupied.append(p)
                        anchor_indices[name] = int(anchor_idx)
                        anchor_points[name] = [float(anchor[0]), float(anchor[1])]
                        placed = True
                        break
                    if placed:
                        break
                if not placed:
                    feasible = False
                    break

            if not feasible:
                continue
            resolved = self._resolve_task_entities_from_layout(
                task_text="" if task_text is None else str(task_text),
                bins=bins,
                cubes=cubes,
                source_cube_hint=source_cube,
                target_bin_hint=target_bin,
                reach_ref_xy=reach_ref_xy,
            )
            if resolved is None:
                continue
            resolved_source_cube = str(resolved["source_cube"])
            resolved_target_bin = str(resolved["target_bin"])
            if self._source_too_close_to_target_bin(
                bins=bins,
                cubes=cubes,
                source_cube=resolved_source_cube,
                target_bin=resolved_target_bin,
            ):
                continue
            if not self._validate_layout(bins=bins, cubes=cubes, allow_near_bin=set()):
                continue
            if not self._validate_reach_constraints(
                bins=bins,
                cubes=cubes,
                reach_ref_xy=reach_ref_xy,
                source_cube=resolved_source_cube,
                target_bin=resolved_target_bin,
            ):
                continue
            if not self._satisfies_instruction_constraints(
                task_text="" if task_text is None else str(task_text),
                bins=bins,
                cubes=cubes,
                source_cube=resolved_source_cube,
                reach_ref_xy=reach_ref_xy,
            ):
                continue

            signature_names = sorted(anchor_indices)
            cell_signature = "|".join(f"{name}:{int(anchor_indices[name])}" for name in signature_names)

            return bins, cubes, {
                "scenario_index": int(phase_shift),
                "scenario_name": "curriculum_fixed_bins_cube_sweep",
                "bin_mode": "fixed_bins",
                "cube_mode": "curriculum_sweep",
                "seed_hint": None if seed_hint is None else int(seed_hint),
                "mirrored": False,
                "mirror_mode": "none",
                "curriculum_phase_base": int(phase_base),
                "curriculum_phase_stride": int(phase_stride),
                "curriculum_cube_stride": int(cube_stride),
                "curriculum_base_idx": int(base_idx),
                "curriculum_grid_points": int(len(grid_points)),
                "curriculum_anchor_indices": {name: int(anchor_indices[name]) for name in signature_names},
                "curriculum_anchor_points": {name: anchor_points[name] for name in signature_names},
                "curriculum_cell_signature": cell_signature,
                "source_cube": resolved_source_cube,
                "target_bin": resolved_target_bin,
                "source_color": str(resolved["source_color"]),
                "target_color": str(resolved["target_color"]),
                "task_text": str(resolved["task_text"]),
            }

        raise RuntimeError(
            "Failed to sample curriculum layout; try increasing grid size or reducing spacing constraints."
        )

    def _get_layout_handles(self, libero_env) -> LayoutHandles:
        sim = libero_env._env.sim
        key = id(sim.model)
        if key in self._layout_handles_cache:
            return self._layout_handles_cache[key]

        objects: dict[str, LayoutObjectHandle] = {}
        cube_names: list[str] = []
        bin_names: list[str] = []

        for bid in range(sim.model.nbody):
            bname = sim.model.body_id2name(bid)
            if not bname or not bname.endswith("_main"):
                continue

            if bname.startswith("sorting_cube_"):
                obj_name = bname[:-5]
                cube_names.append(obj_name)
            elif bname.startswith("sorting_bin_"):
                obj_name = bname[:-5]
                bin_names.append(obj_name)
            else:
                continue

            pose_mode = "body"
            qpos_adr: int | None = None
            dof_adr: int | None = None

            if int(sim.model.body_jntnum[bid]) > 0:
                jid = int(sim.model.body_jntadr[bid])
                jtype = int(sim.model.jnt_type[jid])
                if jtype == 0:  # mjJNT_FREE
                    pose_mode = "qpos"
                    qpos_adr = int(sim.model.jnt_qposadr[jid])
                    dof_adr = int(sim.model.jnt_dofadr[jid])

            if pose_mode == "qpos":
                base_quat = np.asarray(sim.data.qpos[qpos_adr + 3 : qpos_adr + 7], dtype=np.float64).copy()
            else:
                base_quat = np.asarray(sim.model.body_quat[bid], dtype=np.float64).copy()

            if float(np.linalg.norm(base_quat)) < 1e-8:
                base_quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            else:
                base_quat = base_quat / float(np.linalg.norm(base_quat))

            objects[obj_name] = LayoutObjectHandle(
                name=obj_name,
                body_id=bid,
                pose_mode=pose_mode,
                qpos_adr=qpos_adr,
                dof_adr=dof_adr,
                base_z=float(sim.data.body_xpos[bid][2]),
                base_quat=base_quat,
            )

        handles = LayoutHandles(
            cube_names=sorted(cube_names),
            bin_names=sorted(bin_names),
            objects=objects,
        )
        self._layout_handles_cache[key] = handles

        logging.info(
            "Layout handles | cubes=%d bins=%d qpos_objects=%d body_objects=%d",
            len(handles.cube_names),
            len(handles.bin_names),
            sum(1 for x in handles.objects.values() if x.pose_mode == "qpos"),
            sum(1 for x in handles.objects.values() if x.pose_mode == "body"),
        )
        return handles

    def _annotate_curriculum_split_meta(self, layout_meta: dict[str, Any]) -> None:
        if str(layout_meta.get("cube_mode", "")).strip().lower() != "curriculum_sweep":
            return
        signature = str(layout_meta.get("curriculum_cell_signature", "")).strip()
        if not signature:
            return
        bucket = curriculum_signature_bucket(signature, int(self.args.curriculum_split_modulus))
        split_sets = {
            "train": set(int(x) for x in self.args.curriculum_split_train_buckets),
            "val": set(int(x) for x in self.args.curriculum_split_val_buckets),
            "test": set(int(x) for x in self.args.curriculum_split_test_buckets),
        }
        label = "other"
        for split_name in ("train", "val", "test"):
            if bucket in split_sets[split_name]:
                label = split_name
                break
        layout_meta["curriculum_split_bucket"] = int(bucket)
        layout_meta["curriculum_split_label"] = str(label)

    @staticmethod
    def _set_object_xy(sim, obj: LayoutObjectHandle, x: float, y: float) -> None:
        quat = obj.base_quat
        if obj.pose_mode == "qpos":
            assert obj.qpos_adr is not None
            sim.data.qpos[obj.qpos_adr : obj.qpos_adr + 3] = np.asarray([x, y, obj.base_z], dtype=np.float64)
            sim.data.qpos[obj.qpos_adr + 3 : obj.qpos_adr + 7] = quat
            if obj.dof_adr is not None:
                sim.data.qvel[obj.dof_adr : obj.dof_adr + 6] = 0.0
        else:
            sim.model.body_pos[obj.body_id, :3] = np.asarray([x, y, obj.base_z], dtype=np.float64)
            sim.model.body_quat[obj.body_id, :4] = quat

    @staticmethod
    def _in_xy_bounds(point: np.ndarray, x_min: float, x_max: float, y_min: float, y_max: float) -> bool:
        return bool(x_min <= float(point[0]) <= x_max and y_min <= float(point[1]) <= y_max)

    def _should_mirror_layout(self, rng: np.random.Generator, seed_hint: int | None) -> bool:
        mode = str(getattr(self.args, "layout_mirror_mode", "seed_toggle")).strip().lower()
        if mode == "none":
            return False
        if mode == "seed_toggle" and seed_hint is not None:
            # Deterministic parity mirror gives exact left-right alternation over sequential seeds.
            return bool(int(seed_hint) % 2 == 1)
        return bool(float(rng.uniform(0.0, 1.0)) < 0.5)

    @staticmethod
    def _mirror_xy_positions(points: dict[str, np.ndarray], x_center: float) -> dict[str, np.ndarray]:
        return {
            name: np.asarray([(2.0 * float(x_center)) - float(p[0]), float(p[1])], dtype=np.float64)
            for name, p in points.items()
        }

    @staticmethod
    def _x_side(x: float, ref_x: float, margin: float) -> str:
        if float(x) < float(ref_x) - float(margin):
            return "left"
        if float(x) > float(ref_x) + float(margin):
            return "right"
        return "between"

    @staticmethod
    def _xy_dist(point_xy: np.ndarray, ref_xy: np.ndarray) -> float:
        p = np.asarray(point_xy, dtype=np.float64).reshape(2)
        r = np.asarray(ref_xy, dtype=np.float64).reshape(2)
        return float(np.linalg.norm(p - r))

    def _layout_global_y_offset(self) -> float:
        return float(getattr(self.args, "layout_global_y_offset", 0.0))

    def _effective_bin_bounds(self) -> tuple[float, float, float, float]:
        y_off = self._layout_global_y_offset()
        return (
            float(self.args.layout_bin_x_min),
            float(self.args.layout_bin_x_max),
            float(self.args.layout_bin_y_min) + y_off,
            float(self.args.layout_bin_y_max) + y_off,
        )

    def _effective_cube_bounds(self) -> tuple[float, float, float, float]:
        y_off = self._layout_global_y_offset()
        return (
            float(self.args.layout_cube_x_min),
            float(self.args.layout_cube_x_max),
            float(self.args.layout_cube_y_min) + y_off,
            float(self.args.layout_cube_y_max) + y_off,
        )

    def _layout_scenarios(self) -> list[dict[str, str]]:
        return [
            {"name": "edge_lr_scatter", "bin_mode": "edge_lr", "cube_mode": "scatter"},
            {"name": "edge_lr_both_sides", "bin_mode": "edge_lr", "cube_mode": "both_sides"},
            {"name": "middle_side_by_side_line", "bin_mode": "middle_side_by_side", "cube_mode": "line_horizontal"},
            {"name": "middle_in_line_scatter", "bin_mode": "middle_in_line", "cube_mode": "scatter"},
            {"name": "left_cluster_both_sides", "bin_mode": "left_cluster", "cube_mode": "both_sides"},
            {"name": "right_cluster_both_sides", "bin_mode": "right_cluster", "cube_mode": "both_sides"},
            {"name": "front_back_left_cubes", "bin_mode": "front_back_split", "cube_mode": "left_only"},
            {"name": "front_back_right_cubes", "bin_mode": "front_back_split", "cube_mode": "right_only"},
            {"name": "diagonal_edge_scatter", "bin_mode": "diagonal_corners", "cube_mode": "edge_scatter"},
            {"name": "middle_side_by_side_wrong_bin", "bin_mode": "middle_side_by_side", "cube_mode": "wrong_bin"},
            {"name": "edge_lr_wrong_bin", "bin_mode": "edge_lr", "cube_mode": "wrong_bin"},
            {"name": "middle_in_line_pair_clusters", "bin_mode": "middle_in_line", "cube_mode": "pair_clusters"},
        ]

    def _scenario_order(
        self, scenarios: list[dict[str, str]], rng: np.random.Generator, seed_hint: int | None
    ) -> list[int]:
        num_scenarios = len(scenarios)
        if num_scenarios <= 0:
            return []
        policy = str(getattr(self.args, "layout_mode_policy", "seed_cycle")).strip().lower()
        if policy == "seed_cycle" and seed_hint is not None:
            return [int(int(seed_hint) % num_scenarios)]
        order = [int(x) for x in range(num_scenarios)]
        rng.shuffle(order)

        wrong_idxs = [i for i, s in enumerate(scenarios) if str(s.get("cube_mode", "")) == "wrong_bin"]
        other_idxs = [i for i in range(num_scenarios) if i not in wrong_idxs]
        wrong_prob = float(np.clip(getattr(self.args, "layout_wrong_bin_prob", 0.25), 0.0, 1.0))
        if wrong_idxs and other_idxs:
            choose_wrong = bool(float(rng.uniform(0.0, 1.0)) < wrong_prob)
            first = int(rng.choice(wrong_idxs if choose_wrong else other_idxs))
            rest = [i for i in order if i != first]
            return [first] + rest
        return order

    def _sample_bins_for_mode(
        self,
        rng: np.random.Generator,
        red_bin: str,
        green_bin: str,
        bin_mode: str,
    ) -> dict[str, np.ndarray]:
        x_min, x_max, y_min, y_max = self._effective_bin_bounds()
        min_dist = float(self.args.layout_min_bin_dist)

        x_span = x_max - x_min
        y_span = y_max - y_min
        x_edge = min(0.045, max(0.02, x_span * 0.22))
        y_edge = min(0.03, max(0.015, y_span * 0.20))

        for _ in range(300):
            if bin_mode == "edge_lr":
                y_center = float(rng.uniform(y_min + y_edge, y_max - y_edge))
                red_xy = np.asarray(
                    [
                        float(rng.uniform(x_min + 0.008, x_min + x_edge)),
                        y_center + float(rng.uniform(-0.018, 0.018)),
                    ],
                    dtype=np.float64,
                )
                green_xy = np.asarray(
                    [
                        float(rng.uniform(x_max - x_edge, x_max - 0.008)),
                        y_center + float(rng.uniform(-0.018, 0.018)),
                    ],
                    dtype=np.float64,
                )
            elif bin_mode == "middle_side_by_side":
                min_spacing = min_dist + 0.012
                max_spacing = min((x_max - x_min) - 0.03, 0.24)
                if max_spacing <= min_spacing:
                    continue
                spacing = float(rng.uniform(min_spacing, max_spacing))
                cx_lo = x_min + (spacing / 2.0) + 0.01
                cx_hi = x_max - (spacing / 2.0) - 0.01
                if cx_lo >= cx_hi:
                    continue
                cx = float(rng.uniform(cx_lo, cx_hi))
                cy = float(rng.uniform(y_min + y_edge, y_max - y_edge))
                red_xy = np.asarray(
                    [cx - (spacing / 2.0), cy + float(rng.uniform(-0.01, 0.01))],
                    dtype=np.float64,
                )
                green_xy = np.asarray(
                    [cx + (spacing / 2.0), cy + float(rng.uniform(-0.01, 0.01))],
                    dtype=np.float64,
                )
            elif bin_mode == "middle_in_line":
                x_lo = max(x_min + 0.04, -0.05)
                x_hi = min(x_max - 0.04, 0.05)
                if x_lo >= x_hi:
                    continue
                cx = float(rng.uniform(x_lo, x_hi))
                y_lo = y_min + 0.01
                y_hi = y_max - 0.01
                if y_hi - y_lo < min_dist:
                    continue
                red_y = float(rng.uniform(y_lo, y_hi - min_dist))
                green_y = float(rng.uniform(red_y + min_dist, y_hi))
                red_xy = np.asarray([cx + float(rng.uniform(-0.012, 0.012)), red_y], dtype=np.float64)
                green_xy = np.asarray([cx + float(rng.uniform(-0.012, 0.012)), green_y], dtype=np.float64)
            elif bin_mode == "left_cluster":
                x_center = float(rng.uniform(x_min + 0.03, min(x_min + 0.09, x_max - 0.03)))
                y_lo = y_min + 0.01
                y_hi = y_max - 0.01
                if y_hi - y_lo < min_dist:
                    continue
                red_y = float(rng.uniform(y_lo, y_hi - min_dist))
                green_y = float(rng.uniform(red_y + min_dist, y_hi))
                red_xy = np.asarray(
                    [x_center + float(rng.uniform(-0.018, 0.018)), red_y],
                    dtype=np.float64,
                )
                green_xy = np.asarray(
                    [x_center + float(rng.uniform(-0.018, 0.018)), green_y],
                    dtype=np.float64,
                )
            elif bin_mode == "right_cluster":
                x_center = float(rng.uniform(max(x_max - 0.09, x_min + 0.03), x_max - 0.03))
                y_lo = y_min + 0.01
                y_hi = y_max - 0.01
                if y_hi - y_lo < min_dist:
                    continue
                red_y = float(rng.uniform(y_lo, y_hi - min_dist))
                green_y = float(rng.uniform(red_y + min_dist, y_hi))
                red_xy = np.asarray(
                    [x_center + float(rng.uniform(-0.018, 0.018)), red_y],
                    dtype=np.float64,
                )
                green_xy = np.asarray(
                    [x_center + float(rng.uniform(-0.018, 0.018)), green_y],
                    dtype=np.float64,
                )
            elif bin_mode == "front_back_split":
                front_y = float(rng.uniform(y_min + 0.01, y_min + y_edge))
                back_y = float(rng.uniform(y_max - y_edge, y_max - 0.01))
                red_xy = np.asarray(
                    [float(rng.uniform(x_min + 0.04, x_max - 0.04)), front_y],
                    dtype=np.float64,
                )
                green_xy = np.asarray(
                    [float(rng.uniform(x_min + 0.04, x_max - 0.04)), back_y],
                    dtype=np.float64,
                )
            elif bin_mode == "diagonal_corners":
                red_xy = np.asarray(
                    [
                        float(rng.uniform(x_min + 0.008, x_min + x_edge)),
                        float(rng.uniform(y_min + 0.008, y_min + y_edge)),
                    ],
                    dtype=np.float64,
                )
                green_xy = np.asarray(
                    [
                        float(rng.uniform(x_max - x_edge, x_max - 0.008)),
                        float(rng.uniform(y_max - y_edge, y_max - 0.008)),
                    ],
                    dtype=np.float64,
                )
            else:
                red_xy = self._sample_xy(
                    rng,
                    x_min,
                    x_max,
                    y_min,
                    y_max,
                    existing=[],
                    min_dist=0.0,
                    tries=200,
                )
                green_xy = self._sample_xy(
                    rng,
                    x_min,
                    x_max,
                    y_min,
                    y_max,
                    existing=[red_xy],
                    min_dist=min_dist,
                    tries=300,
                )

            if not self._in_xy_bounds(red_xy, x_min, x_max, y_min, y_max):
                continue
            if not self._in_xy_bounds(green_xy, x_min, x_max, y_min, y_max):
                continue
            if float(np.linalg.norm(red_xy - green_xy)) < min_dist:
                continue

            if float(rng.uniform(0.0, 1.0)) < 0.5:
                red_xy, green_xy = green_xy, red_xy

            return {red_bin: red_xy, green_bin: green_xy}

        raise RuntimeError(f"Failed to sample bins for mode={bin_mode}")

    def _sample_cubes_for_mode(
        self,
        rng: np.random.Generator,
        handles: LayoutHandles,
        bins: dict[str, np.ndarray],
        red_bin: str,
        green_bin: str,
        cube_mode: str,
        source_cube: str | None = None,
        target_bin: str | None = None,
    ) -> tuple[dict[str, np.ndarray], set[str], dict[str, Any]]:
        x_min, x_max, y_min, y_max = self._effective_cube_bounds()
        min_cube_dist = float(self.args.layout_min_cube_dist)
        min_cube_bin_dist = float(self.args.layout_min_cube_bin_dist)
        side_margin = float(self.args.layout_side_margin)

        cube_names = sorted(handles.cube_names)
        red_cubes = [n for n in cube_names if self._cube_color(n) == "red"]
        green_cubes = [n for n in cube_names if self._cube_color(n) == "green"]
        ref_x = float(np.mean([p[0] for p in bins.values()]))

        allow_near_bin: set[str] = set()
        layout_meta: dict[str, Any] = {}
        cubes: dict[str, np.ndarray] = {}

        left_x_max = min(ref_x - side_margin - 0.01, x_max - 0.02)
        right_x_min = max(ref_x + side_margin + 0.01, x_min + 0.02)

        def _is_valid(name: str, p: np.ndarray) -> bool:
            if not self._in_xy_bounds(p, x_min, x_max, y_min, y_max):
                return False
            if any(float(np.linalg.norm(p - q)) < min_cube_dist for q in cubes.values()):
                return False
            if name not in allow_near_bin and any(
                float(np.linalg.norm(p - bp)) < min_cube_bin_dist for bp in bins.values()
            ):
                return False
            return True

        def _add_random(names: list[str], zone: tuple[float, float, float, float], tries: int = 300) -> bool:
            zx_min, zx_max, zy_min, zy_max = zone
            if zx_min >= zx_max or zy_min >= zy_max:
                return False
            for name in names:
                placed = False
                for _ in range(tries):
                    p = np.asarray(
                        [float(rng.uniform(zx_min, zx_max)), float(rng.uniform(zy_min, zy_max))],
                        dtype=np.float64,
                    )
                    if _is_valid(name, p):
                        cubes[name] = p
                        placed = True
                        break
                if not placed:
                    return False
            return True

        def _add_anchor(name: str, p: np.ndarray) -> bool:
            if _is_valid(name, p):
                cubes[name] = p
                return True
            return False

        if cube_mode == "wrong_bin":
            if (red_cubes and green_bin in bins) or (green_cubes and red_bin in bins):
                forced_wrong_cube: str | None = None
                forced_wrong_bin: str | None = None

                # Prefer "source cube starts in incorrect-color bin" when it does not
                # create an already-solved initial state for the current task.
                if source_cube is not None and source_cube in cube_names:
                    src_color = self._cube_color(source_cube)
                    if src_color == "red":
                        candidate_wrong_bin = green_bin
                    elif src_color == "green":
                        candidate_wrong_bin = red_bin
                    else:
                        candidate_wrong_bin = None
                    if candidate_wrong_bin is not None and (
                        target_bin is None or str(candidate_wrong_bin) != str(target_bin)
                    ):
                        forced_wrong_cube = str(source_cube)
                        forced_wrong_bin = str(candidate_wrong_bin)

                if forced_wrong_cube is not None and forced_wrong_bin is not None:
                    wrong_cube = forced_wrong_cube
                    wrong_bin = forced_wrong_bin
                    layout_meta["wrong_bin_is_source_cube"] = True
                else:
                    choose_red_wrong = bool(rng.uniform(0.0, 1.0) < 0.5 and len(red_cubes) > 0) or len(green_cubes) == 0
                    if choose_red_wrong and red_cubes:
                        wrong_cube = str(rng.choice(red_cubes))
                        wrong_bin = green_bin
                    else:
                        wrong_cube = str(rng.choice(green_cubes if green_cubes else cube_names))
                        wrong_bin = red_bin
                    layout_meta["wrong_bin_is_source_cube"] = bool(source_cube is not None and wrong_cube == source_cube)

                for _ in range(200):
                    jitter = rng.uniform(-0.012, 0.012, size=2)
                    p = np.asarray(
                        [float(bins[wrong_bin][0] + jitter[0]), float(bins[wrong_bin][1] + jitter[1])],
                        dtype=np.float64,
                    )
                    if not self._in_xy_bounds(p, x_min, x_max, y_min, y_max):
                        continue
                    if any(float(np.linalg.norm(p - q)) < min_cube_dist for q in cubes.values()):
                        continue
                    cubes[wrong_cube] = p
                    allow_near_bin.add(wrong_cube)
                    layout_meta["wrong_bin_cube"] = wrong_cube
                    layout_meta["wrong_bin_target_bin"] = wrong_bin
                    layout_meta["wrong_bin_source_cube_name"] = None if source_cube is None else str(source_cube)
                    break
                if "wrong_bin_cube" not in layout_meta:
                    raise RuntimeError("Failed to place wrong-bin initialization cube.")

            remaining = [n for n in cube_names if n not in cubes]
            if not _add_random(remaining, (x_min, x_max, y_min, y_max)):
                raise RuntimeError("Failed to place remaining cubes in wrong_bin mode.")
        elif cube_mode == "left_only":
            zone = (x_min, left_x_max, y_min, y_max)
            if not _add_random(cube_names, zone):
                raise RuntimeError("Failed to place cubes for left_only mode.")
        elif cube_mode == "right_only":
            zone = (right_x_min, x_max, y_min, y_max)
            if not _add_random(cube_names, zone):
                raise RuntimeError("Failed to place cubes for right_only mode.")
        elif cube_mode == "both_sides":
            if len(red_cubes) >= 1 and len(green_cubes) >= 1 and len(cube_names) >= 4:
                left_names = [
                    str(rng.choice(red_cubes)),
                    str(rng.choice(green_cubes)),
                ]
                right_names = [n for n in cube_names if n not in left_names]
                if len(right_names) == 0:
                    raise RuntimeError("both_sides mode requires cubes on both sides.")
            else:
                order = list(cube_names)
                rng.shuffle(order)
                split = len(order) // 2
                left_names = order[:split]
                right_names = order[split:]
            if len(left_names) == 0 or len(right_names) == 0:
                raise RuntimeError("both_sides mode requires at least 2 cubes.")
            if not _add_random(left_names, (x_min, left_x_max, y_min, y_max)):
                raise RuntimeError("Failed left-side placement for both_sides mode.")
            if not _add_random(right_names, (right_x_min, x_max, y_min, y_max)):
                raise RuntimeError("Failed right-side placement for both_sides mode.")
        elif cube_mode == "line_horizontal":
            xs = np.linspace(x_min + 0.025, x_max - 0.025, num=len(cube_names), dtype=np.float64)
            y_center = float(rng.uniform(y_min + 0.02, y_max - 0.02))
            order = list(cube_names)
            rng.shuffle(order)
            for idx, name in enumerate(order):
                p = np.asarray(
                    [float(xs[idx] + rng.uniform(-0.009, 0.009)), float(y_center + rng.uniform(-0.008, 0.008))],
                    dtype=np.float64,
                )
                if not _add_anchor(name, p):
                    raise RuntimeError("Failed horizontal line placement.")
        elif cube_mode == "pair_clusters":
            if len(cube_names) < 4:
                raise RuntimeError("pair_clusters mode expects at least 4 cubes.")
            order = list(cube_names)
            rng.shuffle(order)
            pair_a = order[:2]
            pair_b = order[2:4]
            rest = order[4:]
            placed_pairs = False
            for _ in range(280):
                # Keep pair clusters in a low tabletop band to stay clear of bins.
                y_line = float(rng.uniform(y_min + 0.015, y_min + 0.03))
                anchors = [
                    np.asarray([x_min + 0.03, y_line], dtype=np.float64),
                    np.asarray([x_min + 0.13, y_line], dtype=np.float64),
                    np.asarray([x_max - 0.13, y_line], dtype=np.float64),
                    np.asarray([x_max - 0.03, y_line], dtype=np.float64),
                ]

                pair_names = pair_a + pair_b
                candidate_points: dict[str, np.ndarray] = {}
                ok = True
                for i, name in enumerate(pair_names):
                    p = np.asarray(anchors[i] + rng.uniform(-0.003, 0.003, size=2), dtype=np.float64)
                    if not _is_valid(name, p):
                        ok = False
                        break
                    candidate_points[name] = p
                if not ok:
                    continue

                cubes.update(candidate_points)
                placed_pairs = True
                break
            if not placed_pairs:
                raise RuntimeError("Failed pair-cluster placement.")
            if rest and not _add_random(rest, (x_min, x_max, y_min, y_max)):
                raise RuntimeError("Failed additional cube placement for pair_clusters mode.")
        elif cube_mode == "edge_scatter":
            band = min(0.055, max(0.03, (x_max - x_min) * 0.18))
            for name in cube_names:
                placed = False
                for _ in range(350):
                    edge_selector = int(rng.integers(0, 4))
                    if edge_selector == 0:
                        p = np.asarray(
                            [
                                float(rng.uniform(x_min, min(x_min + band, x_max))),
                                float(rng.uniform(y_min, y_max)),
                            ],
                            dtype=np.float64,
                        )
                    elif edge_selector == 1:
                        p = np.asarray(
                            [
                                float(rng.uniform(max(x_max - band, x_min), x_max)),
                                float(rng.uniform(y_min, y_max)),
                            ],
                            dtype=np.float64,
                        )
                    elif edge_selector == 2:
                        p = np.asarray(
                            [
                                float(rng.uniform(x_min, x_max)),
                                float(rng.uniform(y_min, min(y_min + band, y_max))),
                            ],
                            dtype=np.float64,
                        )
                    else:
                        p = np.asarray(
                            [
                                float(rng.uniform(x_min, x_max)),
                                float(rng.uniform(max(y_max - band, y_min), y_max)),
                            ],
                            dtype=np.float64,
                        )
                    if _is_valid(name, p):
                        cubes[name] = p
                        placed = True
                        break
                if not placed:
                    raise RuntimeError("Failed edge_scatter placement.")
        else:
            if not _add_random(cube_names, (x_min, x_max, y_min, y_max)):
                raise RuntimeError("Failed scatter placement.")

        if len(cubes) != len(cube_names):
            raise RuntimeError(
                f"Incomplete cube placement for mode={cube_mode}: {len(cubes)} / {len(cube_names)}"
            )

        left_count = sum(1 for p in cubes.values() if p[0] < ref_x - side_margin)
        right_count = sum(1 for p in cubes.values() if p[0] > ref_x + side_margin)
        middle_count = len(cubes) - left_count - right_count
        layout_meta["cube_side_counts"] = {
            "left": int(left_count),
            "right": int(right_count),
            "middle": int(middle_count),
        }
        table_ref_x = 0.5 * (x_min + x_max)
        table_left = sum(1 for p in cubes.values() if p[0] < table_ref_x - side_margin)
        table_right = sum(1 for p in cubes.values() if p[0] > table_ref_x + side_margin)
        table_middle = len(cubes) - table_left - table_right
        layout_meta["cube_side_counts_table"] = {
            "left": int(table_left),
            "right": int(table_right),
            "middle": int(table_middle),
        }
        return cubes, allow_near_bin, layout_meta

    def _validate_layout(
        self,
        bins: dict[str, np.ndarray],
        cubes: dict[str, np.ndarray],
        allow_near_bin: set[str],
    ) -> bool:
        bin_points = list(bins.values())
        cube_points = list(cubes.values())

        for i in range(len(bin_points)):
            for j in range(i + 1, len(bin_points)):
                if float(np.linalg.norm(bin_points[i] - bin_points[j])) < float(self.args.layout_min_bin_dist):
                    return False

        for i in range(len(cube_points)):
            for j in range(i + 1, len(cube_points)):
                if float(np.linalg.norm(cube_points[i] - cube_points[j])) < float(self.args.layout_min_cube_dist):
                    return False

        bx_min, bx_max, by_min, by_max = self._effective_bin_bounds()
        cx_min, cx_max, cy_min, cy_max = self._effective_cube_bounds()

        for p in bin_points:
            if not self._in_xy_bounds(p, bx_min, bx_max, by_min, by_max):
                return False
        for cube_name, p in cubes.items():
            if not self._in_xy_bounds(p, cx_min, cx_max, cy_min, cy_max):
                return False
            if cube_name in allow_near_bin:
                continue
            if any(float(np.linalg.norm(p - bp)) < float(self.args.layout_min_cube_bin_dist) for bp in bin_points):
                return False
        return True

    def _source_too_close_to_target_bin(
        self,
        bins: dict[str, np.ndarray],
        cubes: dict[str, np.ndarray],
        source_cube: str | None,
        target_bin: str | None,
    ) -> bool:
        if source_cube is None or target_bin is None:
            return False
        if source_cube not in cubes or target_bin not in bins:
            return False
        dist = float(
            np.linalg.norm(
                np.asarray(cubes[source_cube][:2], dtype=np.float64)
                - np.asarray(bins[target_bin][:2], dtype=np.float64)
            )
        )
        return dist < float(self.args.layout_min_cube_bin_dist)

    def _language_constraints_from_task_text(self, task_text: str) -> dict[str, Any]:
        text = str(task_text or "").strip().lower()
        robot_pref: str | None = None
        if "closest to the robot" in text:
            robot_pref = "closest"
        elif "farthest from the robot" in text:
            robot_pref = "farthest"

        source_color: str | None = None
        for color in ("red", "green", "blue"):
            if f"{color} cube" in text:
                source_color = color
                break

        bin_pref: str | None = None
        bin_color: str | None = None
        for color in ("red", "green", "blue"):
            if f"closest to the {color} bin" in text:
                bin_pref = "closest"
                bin_color = color
                break
            if f"farthest from the {color} bin" in text:
                bin_pref = "farthest"
                bin_color = color
                break

        target_color: str | None = None
        for color in ("red", "green", "blue"):
            if f"in the {color} bin" in text:
                target_color = color
                break

        return {
            "robot_pref": robot_pref,
            "bin_pref": bin_pref,
            "bin_color": bin_color,
            "source_color": source_color,
            "target_color": target_color,
        }

    def _find_bin_by_color(self, bins: dict[str, np.ndarray], color: str) -> str | None:
        color = str(color).strip().lower()
        exact = [name for name in bins if self._bin_color(str(name)) == color]
        if len(exact) > 0:
            return str(exact[0])
        fallback = [name for name in bins if color in str(name).lower()]
        if len(fallback) > 0:
            return str(fallback[0])
        return None

    def _satisfies_instruction_constraints(
        self,
        task_text: str,
        bins: dict[str, np.ndarray],
        cubes: dict[str, np.ndarray],
        source_cube: str | None,
        reach_ref_xy: np.ndarray | None,
    ) -> bool:
        if source_cube is None or source_cube not in cubes:
            return True

        cues = self._language_constraints_from_task_text(task_text)
        robot_pref = cues["robot_pref"]
        bin_pref = cues["bin_pref"]
        bin_color = cues["bin_color"]
        if robot_pref is None and (bin_pref is None or bin_color is None):
            return True

        source_name = str(source_cube)
        source_color = self._cube_color(source_name)
        same_color = [name for name in cubes.keys() if self._cube_color(str(name)) == source_color]
        if len(same_color) <= 1:
            return True

        tol = 1e-3

        if robot_pref is not None:
            robot_ok, _ = self._satisfies_robot_relation(
                cubes=cubes,
                source_name=source_name,
                same_color=same_color,
                robot_pref=robot_pref,
                reach_ref_xy=reach_ref_xy,
                tol=tol,
            )
            if not robot_ok:
                return False

        if bin_pref is not None and bin_color is not None:
            bin_name = self._find_bin_by_color(bins, bin_color)
            if bin_name is None:
                return False
            bin_xy = np.asarray(bins[bin_name][:2], dtype=np.float64)
            dists = {
                name: float(np.linalg.norm(np.asarray(cubes[name][:2], dtype=np.float64) - bin_xy))
                for name in same_color
            }
            src_dist = dists[source_name]
            other_dists = [v for name, v in dists.items() if name != source_name]
            if len(other_dists) == 0:
                return True
            min_other = min(other_dists)
            max_other = max(other_dists)
            if bin_pref == "closest" and src_dist > (min_other + tol):
                return False
            if bin_pref == "farthest" and src_dist < (max_other - tol):
                return False

        return True

    def _robot_relation_mode(self) -> str:
        mode = str(getattr(self.args, "layout_robot_relation_mode", "table_y_axis")).strip().lower()
        if mode != "table_y_axis":
            raise ValueError(
                "Unsupported layout_robot_relation_mode: "
                f"{mode}. The active pipeline uses only table_y_axis."
            )
        return mode

    def _robot_relation_scores(
        self,
        cubes: dict[str, np.ndarray],
        same_color: list[str],
        reach_ref_xy: np.ndarray | None,
    ) -> tuple[dict[str, float], bool, np.ndarray | None]:
        _ = reach_ref_xy
        self._robot_relation_mode()
        # In the tabletop frame used by the UR5 sorting suite:
        # lower y = closer to the robot, higher y = farther from the robot.
        return {
            name: float(np.asarray(cubes[name][:2], dtype=np.float64)[1])
            for name in same_color
        }, True, None

    def _robot_relation_summary(
        self,
        cubes: dict[str, np.ndarray],
        source_name: str,
        same_color: list[str],
        robot_pref: str,
        reach_ref_xy: np.ndarray | None,
    ) -> dict[str, Any]:
        scores, smaller_is_closer, ref_xy = self._robot_relation_scores(cubes, same_color, reach_ref_xy)
        src_score = float(scores[source_name])
        other_scores = [float(v) for name, v in scores.items() if name != source_name]
        if len(other_scores) == 0:
            margin = float("inf")
        elif robot_pref == "closest":
            margin = float(min(other_scores) - src_score) if smaller_is_closer else float(min(other_scores) - src_score)
        elif robot_pref == "farthest":
            margin = float(src_score - max(other_scores))
        else:
            raise ValueError(f"Unsupported robot_pref: {robot_pref}")
        return {
            "mode": self._robot_relation_mode(),
            "smaller_is_closer": bool(smaller_is_closer),
            "source_score": float(src_score),
            "other_scores": [float(v) for v in other_scores],
            "margin": float(margin),
            "reference_xy": None if ref_xy is None else [float(ref_xy[0]), float(ref_xy[1])],
            "source_y": float(np.asarray(cubes[source_name][:2], dtype=np.float64)[1]),
            "other_y_values": [
                float(np.asarray(cubes[name][:2], dtype=np.float64)[1])
                for name in same_color
                if name != source_name
            ],
        }

    def _default_task_text_from_entities(
        self,
        source_color: str | None,
        target_color: str | None,
        robot_pref: str | None,
        bin_pref: str | None,
        bin_color: str | None,
    ) -> str:
        src = str(source_color or "target")
        dst = str(target_color or source_color or "target")
        if robot_pref == "closest":
            return f"Pick the {src} cube closest to the robot and place it in the {dst} bin"
        if robot_pref == "farthest":
            return f"Pick the {src} cube farthest from the robot and place it in the {dst} bin"
        if bin_pref == "closest" and bin_color is not None:
            return f"Pick the {src} cube closest to the {bin_color} bin and place it in the {dst} bin"
        if bin_pref == "farthest" and bin_color is not None:
            return f"Pick the {src} cube farthest from the {bin_color} bin and place it in the {dst} bin"
        return f"Pick the {src} cube and place it in the {dst} bin"

    def _resolve_task_entities_from_layout(
        self,
        task_text: str,
        bins: dict[str, np.ndarray],
        cubes: dict[str, np.ndarray],
        source_cube_hint: str | None,
        target_bin_hint: str | None,
        reach_ref_xy: np.ndarray | None,
    ) -> dict[str, Any] | None:
        if not cubes or not bins:
            return None

        cues = self._language_constraints_from_task_text(task_text)
        source_color = cues.get("source_color")
        if source_color is None and source_cube_hint is not None:
            source_color = self._cube_color(str(source_cube_hint))
        candidate_cubes = [
            str(name)
            for name in sorted(cubes.keys())
            if source_color is None or self._cube_color(str(name)) == source_color
        ]
        if len(candidate_cubes) == 0:
            return None

        target_color = cues.get("target_color")
        if target_color is None and target_bin_hint is not None:
            target_color = self._bin_color(str(target_bin_hint))
        if target_color is None:
            target_color = source_color

        target_bin = None
        if target_color is not None:
            target_bin = self._find_bin_by_color(bins, str(target_color))
        if target_bin is None and target_bin_hint is not None and str(target_bin_hint) in bins:
            target_bin = str(target_bin_hint)
        if target_bin is None:
            target_bin = str(sorted(bins.keys())[0])

        robot_pref = cues.get("robot_pref")
        robot_summary = None
        robot_selected: list[str] = []
        if robot_pref is not None:
            scores, _, ref_xy = self._robot_relation_scores(cubes, candidate_cubes, reach_ref_xy)
            if robot_pref == "closest":
                best = min(float(v) for v in scores.values())
                robot_selected = [name for name in candidate_cubes if abs(float(scores[name]) - best) <= 1e-9]
            elif robot_pref == "farthest":
                best = max(float(v) for v in scores.values())
                robot_selected = [name for name in candidate_cubes if abs(float(scores[name]) - best) <= 1e-9]
            robot_summary = {
                "scores": {str(k): float(v) for k, v in scores.items()},
                "reference_xy": None if ref_xy is None else [float(ref_xy[0]), float(ref_xy[1])],
            }

        bin_pref = cues.get("bin_pref")
        bin_selected: list[str] = []
        bin_summary = None
        if bin_pref is not None and target_bin is not None:
            bin_xy = np.asarray(bins[str(target_bin)][:2], dtype=np.float64)
            bin_scores = {
                name: float(np.linalg.norm(np.asarray(cubes[name][:2], dtype=np.float64) - bin_xy))
                for name in candidate_cubes
            }
            if bin_pref == "closest":
                best = min(float(v) for v in bin_scores.values())
                bin_selected = [name for name in candidate_cubes if abs(float(bin_scores[name]) - best) <= 1e-9]
            elif bin_pref == "farthest":
                best = max(float(v) for v in bin_scores.values())
                bin_selected = [name for name in candidate_cubes if abs(float(bin_scores[name]) - best) <= 1e-9]
            bin_summary = {"scores": {str(k): float(v) for k, v in bin_scores.items()}}

        selected_cube: str | None = None
        if robot_selected and bin_selected:
            shared = sorted(set(robot_selected).intersection(bin_selected))
            if shared:
                selected_cube = str(shared[0])
        if selected_cube is None and robot_selected:
            selected_cube = str(sorted(robot_selected)[0])
        if selected_cube is None and bin_selected:
            selected_cube = str(sorted(bin_selected)[0])
        if selected_cube is None and source_cube_hint is not None and str(source_cube_hint) in candidate_cubes:
            selected_cube = str(source_cube_hint)
        if selected_cube is None:
            selected_cube = str(sorted(candidate_cubes)[0])

        effective_task_text = str(task_text or "").strip()
        if len(effective_task_text) == 0:
            effective_task_text = self._default_task_text_from_entities(
                source_color=source_color,
                target_color=target_color,
                robot_pref=robot_pref,
                bin_pref=bin_pref,
                bin_color=cues.get("bin_color"),
            )

        return {
            "source_cube": selected_cube,
            "target_bin": str(target_bin),
            "source_color": source_color if source_color is not None else self._cube_color(str(selected_cube)),
            "target_color": target_color if target_color is not None else self._bin_color(str(target_bin)),
            "task_text": effective_task_text,
            "robot_pref": robot_pref,
            "bin_pref": bin_pref,
            "robot_summary": robot_summary,
            "bin_summary": bin_summary,
        }

    def _bind_runtime_task_to_env(
        self,
        libero_env,
        source_cube: str,
        target_bin: str,
        task_text: str,
    ) -> None:
        source_cube = str(source_cube)
        target_bin = str(target_bin)
        task_text = str(task_text).strip()
        contain_region = f"{target_bin}_contain_region"

        if hasattr(libero_env, "task_description"):
            libero_env.task_description = task_text

        wrapper_env = getattr(libero_env, "_env", None)
        if wrapper_env is not None and hasattr(wrapper_env, "language_instruction"):
            wrapper_env.language_instruction = task_text

        domain_env = getattr(wrapper_env, "env", None) if wrapper_env is not None else None
        if domain_env is None:
            return

        domain_env.obj_of_interest = [source_cube, target_bin]
        parsed = getattr(domain_env, "parsed_problem", None)
        if isinstance(parsed, dict):
            parsed["obj_of_interest"] = [source_cube, target_bin]
            parsed["goal_state"] = [["in", source_cube, contain_region]]
            parsed["language_instruction"] = task_text
            parsed["language"] = task_text

    def bind_task_to_current_layout(
        self,
        libero_env,
        task_text: str,
        reach_ref_xy: np.ndarray | None,
        source_cube_hint: str | None = None,
        target_bin_hint: str | None = None,
    ) -> dict[str, Any]:
        bins = self._bin_positions(libero_env)
        cubes = self._cube_positions(libero_env)
        resolved = self._resolve_task_entities_from_layout(
            task_text=task_text,
            bins=bins,
            cubes=cubes,
            source_cube_hint=source_cube_hint,
            target_bin_hint=target_bin_hint,
            reach_ref_xy=reach_ref_xy,
        )
        if resolved is None:
            raise RuntimeError("Failed to resolve runtime task entities from current layout.")
        self._bind_runtime_task_to_env(
            libero_env=libero_env,
            source_cube=str(resolved["source_cube"]),
            target_bin=str(resolved["target_bin"]),
            task_text=str(resolved["task_text"]),
        )
        return resolved

    def _satisfies_robot_relation(
        self,
        cubes: dict[str, np.ndarray],
        source_name: str,
        same_color: list[str],
        robot_pref: str,
        reach_ref_xy: np.ndarray | None,
        tol: float = 1e-3,
    ) -> tuple[bool, dict[str, Any]]:
        summary = self._robot_relation_summary(
            cubes=cubes,
            source_name=source_name,
            same_color=same_color,
            robot_pref=robot_pref,
            reach_ref_xy=reach_ref_xy,
        )
        margin = float(summary["margin"])
        min_gap = float(max(0.0, getattr(self.args, "layout_robot_relation_min_gap", 0.0)))
        return margin >= (min_gap - tol), summary

    def _sample_layout_positions(
        self,
        handles: LayoutHandles,
        rng: np.random.Generator,
        seed_hint: int | None = None,
        source_cube: str | None = None,
        target_bin: str | None = None,
        preferred_source_side: str | None = None,
        reach_ref_xy: np.ndarray | None = None,
        task_text: str | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
        if len(handles.bin_names) < 2:
            raise RuntimeError("Expected at least 2 bins for sorting layout randomization.")
        if len(handles.cube_names) < 2:
            raise RuntimeError("Expected at least 2 cubes for sorting layout randomization.")

        red_bin = next((n for n in handles.bin_names if "_red_" in n), handles.bin_names[0])
        green_bin = next(
            (n for n in handles.bin_names if "_green_" in n and n != red_bin),
            handles.bin_names[1],
        )
        bx_min, bx_max, by_min, by_max = self._effective_bin_bounds()
        cx_min, cx_max, cy_min, cy_max = self._effective_cube_bounds()

        if str(getattr(self.args, "layout_curriculum_mode", "none")).strip().lower() == "cubes_sweep":
            return self._sample_layout_curriculum_positions(
                handles=handles,
                rng=rng,
                seed_hint=seed_hint,
                source_cube=source_cube,
                target_bin=target_bin,
                reach_ref_xy=reach_ref_xy,
                task_text=task_text,
            )

        scenarios = self._layout_scenarios()
        order = self._scenario_order(scenarios=scenarios, rng=rng, seed_hint=seed_hint)
        policy = str(getattr(self.args, "layout_mode_policy", "seed_cycle")).strip().lower()
        strict_single_mode = policy == "seed_cycle" and seed_hint is not None
        preferred = (
            None
            if preferred_source_side is None
            else str(preferred_source_side).strip().lower()
        )
        if preferred not in {None, "left", "right"}:
            preferred = None
        if strict_single_mode:
            per_scenario_tries = max(1, int(self.args.layout_sample_tries))
        else:
            per_scenario_tries = max(1, int(self.args.layout_sample_tries) // max(1, len(scenarios)))

        for scenario_idx in order:
            scenario = scenarios[scenario_idx]
            for _ in range(per_scenario_tries):
                try:
                    bins = self._sample_bins_for_mode(
                        rng=rng,
                        red_bin=red_bin,
                        green_bin=green_bin,
                        bin_mode=scenario["bin_mode"],
                    )

                    for extra_bin in handles.bin_names:
                        if extra_bin in bins:
                            continue
                        bins[extra_bin] = self._sample_xy(
                            rng,
                            bx_min,
                            bx_max,
                            by_min,
                            by_max,
                            existing=list(bins.values()),
                            min_dist=self.args.layout_min_bin_dist,
                            tries=300,
                        )

                    cubes, allow_near_bin, mode_meta = self._sample_cubes_for_mode(
                        rng=rng,
                        handles=handles,
                        bins=bins,
                        red_bin=red_bin,
                        green_bin=green_bin,
                        cube_mode=scenario["cube_mode"],
                        source_cube=source_cube,
                        target_bin=target_bin,
                    )
                    if not self._validate_layout(bins=bins, cubes=cubes, allow_near_bin=allow_near_bin):
                        continue

                    mirrored = self._should_mirror_layout(rng=rng, seed_hint=seed_hint)
                    mirror_center_x = 0.5 * (
                        float(self.args.layout_cube_x_min) + float(self.args.layout_cube_x_max)
                    )
                    if mirrored:
                        mirrored_bins = self._mirror_xy_positions(bins, x_center=mirror_center_x)
                        mirrored_cubes = self._mirror_xy_positions(cubes, x_center=mirror_center_x)
                        if self._validate_layout(
                            bins=mirrored_bins,
                            cubes=mirrored_cubes,
                            allow_near_bin=allow_near_bin,
                        ) and self._validate_reach_constraints(
                            bins=mirrored_bins,
                            cubes=mirrored_cubes,
                            reach_ref_xy=reach_ref_xy,
                            source_cube=None,
                            target_bin=None,
                        ):
                            bins = mirrored_bins
                            cubes = mirrored_cubes
                        else:
                            mirrored = False

                    resolved = self._resolve_task_entities_from_layout(
                        task_text="" if task_text is None else str(task_text),
                        bins=bins,
                        cubes=cubes,
                        source_cube_hint=source_cube,
                        target_bin_hint=target_bin,
                        reach_ref_xy=reach_ref_xy,
                    )
                    if resolved is None:
                        continue
                    resolved_source_cube = str(resolved["source_cube"])
                    resolved_target_bin = str(resolved["target_bin"])

                    preferred_satisfied = True
                    if preferred is not None and resolved_source_cube in cubes:
                        table_ref_x = 0.5 * (
                            float(self.args.layout_cube_x_min) + float(self.args.layout_cube_x_max)
                        )
                        side_margin = float(self.args.layout_side_margin)
                        source_side = self._x_side(float(cubes[resolved_source_cube][0]), table_ref_x, side_margin)
                        if source_side != preferred:
                            flipped_bins = self._mirror_xy_positions(bins, x_center=mirror_center_x)
                            flipped_cubes = self._mirror_xy_positions(cubes, x_center=mirror_center_x)
                            if self._validate_layout(
                                bins=flipped_bins,
                                cubes=flipped_cubes,
                                allow_near_bin=allow_near_bin,
                            ) and self._validate_reach_constraints(
                                bins=flipped_bins,
                                cubes=flipped_cubes,
                                reach_ref_xy=reach_ref_xy,
                                source_cube=None,
                                target_bin=None,
                            ):
                                flipped_resolved = self._resolve_task_entities_from_layout(
                                    task_text="" if task_text is None else str(task_text),
                                    bins=flipped_bins,
                                    cubes=flipped_cubes,
                                    source_cube_hint=source_cube,
                                    target_bin_hint=target_bin,
                                    reach_ref_xy=reach_ref_xy,
                                )
                                if flipped_resolved is not None:
                                    flipped_source_cube = str(flipped_resolved["source_cube"])
                                    flipped_side = self._x_side(
                                        float(flipped_cubes[flipped_source_cube][0]),
                                        table_ref_x,
                                        side_margin,
                                    )
                                else:
                                    flipped_side = "between"
                                if flipped_resolved is not None and flipped_side == preferred:
                                    bins = flipped_bins
                                    cubes = flipped_cubes
                                    mirrored = not mirrored
                                    resolved = flipped_resolved
                                    resolved_source_cube = str(resolved["source_cube"])
                                    resolved_target_bin = str(resolved["target_bin"])
                                    source_side = flipped_side

                        preferred_satisfied = source_side == preferred
                        if not preferred_satisfied:
                            continue

                    if self._source_too_close_to_target_bin(
                        bins=bins,
                        cubes=cubes,
                        source_cube=resolved_source_cube,
                        target_bin=resolved_target_bin,
                    ):
                        continue
                    if not self._validate_reach_constraints(
                        bins=bins,
                        cubes=cubes,
                        reach_ref_xy=reach_ref_xy,
                        source_cube=resolved_source_cube,
                        target_bin=resolved_target_bin,
                    ):
                        continue
                    if not self._satisfies_instruction_constraints(
                        task_text="" if task_text is None else str(task_text),
                        bins=bins,
                        cubes=cubes,
                        source_cube=resolved_source_cube,
                        reach_ref_xy=reach_ref_xy,
                    ):
                        continue

                    meta: dict[str, Any] = {
                        "scenario_index": int(scenario_idx),
                        "scenario_name": str(scenario["name"]),
                        "bin_mode": str(scenario["bin_mode"]),
                        "cube_mode": str(scenario["cube_mode"]),
                        "seed_hint": None if seed_hint is None else int(seed_hint),
                        "mirrored": bool(mirrored),
                        "mirror_mode": str(getattr(self.args, "layout_mirror_mode", "seed_toggle")),
                        "preferred_source_side": preferred,
                        "preferred_source_side_satisfied": bool(preferred_satisfied),
                        "source_cube": resolved_source_cube,
                        "target_bin": resolved_target_bin,
                        "source_color": str(resolved["source_color"]),
                        "target_color": str(resolved["target_color"]),
                        "task_text": str(resolved["task_text"]),
                    }
                    cues = self._language_constraints_from_task_text("" if task_text is None else str(task_text))
                    if cues["robot_pref"] is not None and resolved_source_cube in cubes:
                        source_color_names = [
                            name for name in cubes.keys() if self._cube_color(str(name)) == self._cube_color(str(resolved_source_cube))
                        ]
                        _, robot_summary = self._satisfies_robot_relation(
                            cubes=cubes,
                            source_name=str(resolved_source_cube),
                            same_color=source_color_names,
                            robot_pref=str(cues["robot_pref"]),
                            reach_ref_xy=reach_ref_xy,
                            tol=1e-3,
                        )
                        meta["robot_relation_mode"] = str(robot_summary["mode"])
                        meta["robot_relation_margin"] = float(robot_summary["margin"])
                        meta["robot_relation_source_score"] = float(robot_summary["source_score"])
                        if robot_summary.get("reference_xy") is not None:
                            meta["robot_relation_reference_xy"] = [
                                float(robot_summary["reference_xy"][0]),
                                float(robot_summary["reference_xy"][1]),
                            ]
                        meta["robot_relation_other_scores"] = [
                            float(v) for v in robot_summary.get("other_scores", [])
                        ]
                        meta["robot_relation_source_y"] = float(robot_summary.get("source_y"))
                        meta["robot_relation_other_y_values"] = [
                            float(v) for v in robot_summary.get("other_y_values", [])
                        ]
                        meta["robot_relation_min_gap"] = float(
                            max(0.0, getattr(self.args, "layout_robot_relation_min_gap", 0.0))
                        )
                    meta.update(mode_meta)
                    return bins, cubes, meta
                except RuntimeError:
                    continue

        if strict_single_mode and order:
            forced = scenarios[order[0]]
            raise RuntimeError(
                "Failed to sample required deterministic layout scenario "
                f"{forced['name']} (bin_mode={forced['bin_mode']}, cube_mode={forced['cube_mode']})."
            )

        # Fallback scenario that still enforces geometric constraints.
        fallback_bins = {
            red_bin: self._sample_xy(
                rng,
                bx_min,
                bx_max,
                by_min,
                by_max,
                existing=[],
                min_dist=0.0,
                tries=300,
            )
        }
        fallback_bins[green_bin] = self._sample_xy(
            rng,
            bx_min,
            bx_max,
            by_min,
            by_max,
            existing=[fallback_bins[red_bin]],
            min_dist=self.args.layout_min_bin_dist,
            tries=300,
        )
        for extra_bin in handles.bin_names:
            if extra_bin in fallback_bins:
                continue
            fallback_bins[extra_bin] = self._sample_xy(
                rng,
                bx_min,
                bx_max,
                by_min,
                by_max,
                existing=list(fallback_bins.values()),
                min_dist=self.args.layout_min_bin_dist,
                tries=300,
            )

        fallback_cubes: dict[str, np.ndarray] = {}
        for cube_name in handles.cube_names:
            placed = False
            for _ in range(400):
                p = self._sample_xy(
                    rng,
                    cx_min,
                    cx_max,
                    cy_min,
                    cy_max,
                    existing=list(fallback_cubes.values()),
                    min_dist=self.args.layout_min_cube_dist,
                    tries=80,
                )
                if any(
                    float(np.linalg.norm(p - bp)) < float(self.args.layout_min_cube_bin_dist)
                    for bp in fallback_bins.values()
                ):
                    continue
                fallback_cubes[cube_name] = p
                placed = True
                break
            if not placed:
                raise RuntimeError("Failed to sample fallback procedural sorting layout.")

        if not self._validate_layout(bins=fallback_bins, cubes=fallback_cubes, allow_near_bin=set()):
            raise RuntimeError("Failed to sample a valid fallback procedural sorting layout.")
        if not self._validate_reach_constraints(
            bins=fallback_bins,
            cubes=fallback_cubes,
            reach_ref_xy=reach_ref_xy,
            source_cube=source_cube,
            target_bin=target_bin,
        ):
            raise RuntimeError("Fallback layout failed reach constraints.")

        return fallback_bins, fallback_cubes, {
            "scenario_index": -1,
            "scenario_name": "fallback_scatter",
            "bin_mode": "fallback_scatter",
            "cube_mode": "fallback_scatter",
            "seed_hint": None if seed_hint is None else int(seed_hint),
            "mirrored": False,
            "mirror_mode": str(getattr(self.args, "layout_mirror_mode", "seed_toggle")),
            "preferred_source_side": preferred,
            "preferred_source_side_satisfied": False if preferred is not None else True,
        }

    def _apply_layout_randomization(
        self,
        libero_env,
        rng: np.random.Generator,
        seed_hint: int | None = None,
        source_cube: str | None = None,
        target_bin: str | None = None,
        preferred_source_side: str | None = None,
        reach_ref_xy: np.ndarray | None = None,
        task_text: str | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        if not self.args.layout_rand:
            self._last_layout_meta = {
                "scenario_index": -1,
                "scenario_name": "layout_randomization_disabled",
                "bin_mode": "disabled",
                "cube_mode": "disabled",
                "seed_hint": None if seed_hint is None else int(seed_hint),
                "mirrored": False,
                "mirror_mode": str(getattr(self.args, "layout_mirror_mode", "seed_toggle")),
            }
            return self._bin_positions(libero_env), self._cube_positions(libero_env)

        sim = libero_env._env.sim
        handles = self._get_layout_handles(libero_env)
        action_dim = self._action_dim(libero_env)
        max_post_settle_retries = max(1, int(getattr(self.args, "layout_post_settle_retries", 8)))
        last_failure = "unknown"

        for settle_try in range(max_post_settle_retries):
            bins_xy, cubes_xy, meta = self._sample_layout_positions(
                handles=handles,
                rng=rng,
                seed_hint=seed_hint,
                source_cube=source_cube,
                target_bin=target_bin,
                preferred_source_side=preferred_source_side,
                reach_ref_xy=reach_ref_xy,
                task_text=task_text,
            )

            for name, xy in bins_xy.items():
                self._set_object_xy(sim, handles.objects[name], float(xy[0]), float(xy[1]))
            for name, xy in cubes_xy.items():
                self._set_object_xy(sim, handles.objects[name], float(xy[0]), float(xy[1]))

            sim.forward()
            for _ in range(max(0, int(self.args.layout_rand_settle_steps))):
                libero_env._env.step(get_libero_dummy_action(action_dim))

            final_bins = self._bin_positions(libero_env)
            final_cubes = self._cube_positions(libero_env)
            resolved = self._resolve_task_entities_from_layout(
                task_text="" if task_text is None else str(task_text),
                bins=final_bins,
                cubes=final_cubes,
                source_cube_hint=source_cube,
                target_bin_hint=target_bin,
                reach_ref_xy=reach_ref_xy,
            )
            if resolved is None:
                last_failure = "post_settle_task_resolution_failed"
                continue
            resolved_source_cube = str(resolved["source_cube"])
            resolved_target_bin = str(resolved["target_bin"])

            allow_near_bin: set[str] = set()
            wrong_bin_cube = meta.get("wrong_bin_cube")
            if isinstance(wrong_bin_cube, str) and wrong_bin_cube in final_cubes:
                allow_near_bin.add(wrong_bin_cube)

            layout_ok = self._validate_layout(
                bins=final_bins,
                cubes=final_cubes,
                allow_near_bin=allow_near_bin,
            )
            reach_ok = self._validate_reach_constraints(
                bins=final_bins,
                cubes=final_cubes,
                reach_ref_xy=reach_ref_xy,
                source_cube=resolved_source_cube,
                target_bin=resolved_target_bin,
            )
            source_target_ok = not self._source_too_close_to_target_bin(
                bins=final_bins,
                cubes=final_cubes,
                source_cube=resolved_source_cube,
                target_bin=resolved_target_bin,
            )
            instruction_ok = self._satisfies_instruction_constraints(
                task_text="" if task_text is None else str(task_text),
                bins=final_bins,
                cubes=final_cubes,
                source_cube=resolved_source_cube,
                reach_ref_xy=reach_ref_xy,
            )
            if layout_ok and reach_ok and source_target_ok and instruction_ok:
                self._bind_runtime_task_to_env(
                    libero_env=libero_env,
                    source_cube=resolved_source_cube,
                    target_bin=resolved_target_bin,
                    task_text=str(resolved["task_text"]),
                )
                self._last_layout_meta = dict(meta)
                self._last_layout_meta["source_cube"] = resolved_source_cube
                self._last_layout_meta["target_bin"] = resolved_target_bin
                self._last_layout_meta["source_cube_name"] = resolved_source_cube
                self._last_layout_meta["target_bin_name"] = resolved_target_bin
                self._last_layout_meta["source_color"] = str(resolved["source_color"])
                self._last_layout_meta["target_color"] = str(resolved["target_color"])
                self._last_layout_meta["task_text"] = str(resolved["task_text"])
                if settle_try > 0:
                    self._last_layout_meta["post_settle_resample_count"] = int(settle_try)
                return final_bins, final_cubes

            if not instruction_ok:
                last_failure = "post_settle_instruction_mismatch"
            elif not layout_ok and not reach_ok:
                last_failure = "post_settle_layout_and_reach_invalid"
            elif not source_target_ok:
                last_failure = "post_settle_source_inside_target_bin"
            elif not layout_ok:
                last_failure = "post_settle_layout_invalid"
            else:
                last_failure = "post_settle_reach_invalid"

        raise RuntimeError(
            "Failed to produce a valid post-settle layout after "
            f"{max_post_settle_retries} tries ({last_failure})."
        )

    def _validate_reach_constraints(
        self,
        bins: dict[str, np.ndarray],
        cubes: dict[str, np.ndarray],
        reach_ref_xy: np.ndarray | None,
        source_cube: str | None,
        target_bin: str | None,
    ) -> bool:
        if reach_ref_xy is None:
            return True

        ref_xy = np.asarray(reach_ref_xy, dtype=np.float64).reshape(2)
        max_cube = float(getattr(self.args, "layout_max_cube_eef_dist", 999.0))
        max_bin = float(getattr(self.args, "layout_max_bin_eef_dist", 999.0))
        max_source = float(getattr(self.args, "layout_max_source_cube_eef_dist", max_cube))
        max_target = float(getattr(self.args, "layout_max_target_bin_eef_dist", max_bin))

        for p in cubes.values():
            if self._xy_dist(np.asarray(p[:2], dtype=np.float64), ref_xy) > max_cube:
                return False
        for p in bins.values():
            if self._xy_dist(np.asarray(p[:2], dtype=np.float64), ref_xy) > max_bin:
                return False

        if source_cube is not None and source_cube in cubes:
            if self._xy_dist(np.asarray(cubes[source_cube][:2], dtype=np.float64), ref_xy) > max_source:
                return False
        if target_bin is not None and target_bin in bins:
            if self._xy_dist(np.asarray(bins[target_bin][:2], dtype=np.float64), ref_xy) > max_target:
                return False
        return True

    def _get_sim_handles(self, libero_env) -> SimHandles:
        sim = libero_env._env.sim
        key = id(sim.model)
        if key in self._sim_handles_cache:
            return self._sim_handles_cache[key]

        cube_collision_geom_ids: list[int] = []
        cube_visual_geom_ids: list[int] = []
        table_collision_geom_ids: list[int] = []
        table_visual_geom_ids: list[int] = []
        gripper_collision_geom_ids: list[int] = []

        for gid in range(sim.model.ngeom):
            gname = sim.model.geom_id2name(gid)
            if not gname:
                continue
            ln = gname.lower()
            if "sorting_cube_" in ln and "collision" in ln:
                cube_collision_geom_ids.append(gid)
            if "sorting_cube_" in ln and "visual" in ln:
                cube_visual_geom_ids.append(gid)
            if "table_collision" in ln:
                table_collision_geom_ids.append(gid)
            if "table" in ln and "visual" in ln:
                table_visual_geom_ids.append(gid)
            if "gripper0_" in ln and "collision" in ln and (
                "finger" in ln or "fingerpad" in ln or "fingertip" in ln
            ):
                gripper_collision_geom_ids.append(gid)

        cube_body_ids: list[int] = []
        cube_names: list[str] = []
        for bid in range(sim.model.nbody):
            bname = sim.model.body_id2name(bid)
            if not bname:
                continue
            if bname.startswith("sorting_cube_") and bname.endswith("_main"):
                cube_body_ids.append(bid)
                cube_names.append(bname[:-5])

        handles = SimHandles(
            cube_names=sorted(cube_names),
            cube_body_ids=sorted(cube_body_ids),
            cube_collision_geom_ids=sorted(cube_collision_geom_ids),
            cube_visual_geom_ids=sorted(cube_visual_geom_ids),
            table_collision_geom_ids=sorted(table_collision_geom_ids),
            table_visual_geom_ids=sorted(table_visual_geom_ids),
            gripper_collision_geom_ids=sorted(gripper_collision_geom_ids),
            light_ids=list(range(sim.model.nlight)),
            base_geom_friction=np.asarray(sim.model.geom_friction, dtype=np.float64).copy(),
            base_body_mass=np.asarray(sim.model.body_mass, dtype=np.float64).copy(),
            base_light_diffuse=np.asarray(sim.model.light_diffuse, dtype=np.float64).copy(),
            base_light_ambient=np.asarray(sim.model.light_ambient, dtype=np.float64).copy(),
            base_light_specular=np.asarray(sim.model.light_specular, dtype=np.float64).copy(),
            base_geom_rgba=np.asarray(sim.model.geom_rgba, dtype=np.float64).copy(),
        )
        self._sim_handles_cache[key] = handles

        logging.info(
            "Domain-rand handles | cubes=%d cube_geoms=%d table_geoms=%d gripper_geoms=%d lights=%d",
            len(handles.cube_body_ids),
            len(handles.cube_collision_geom_ids),
            len(handles.table_collision_geom_ids),
            len(handles.gripper_collision_geom_ids),
            len(handles.light_ids),
        )
        return handles

    @staticmethod
    def _restore_baseline(sim, handles: SimHandles) -> None:
        sim.model.geom_friction[:] = handles.base_geom_friction
        sim.model.body_mass[:] = handles.base_body_mass
        sim.model.light_diffuse[:] = handles.base_light_diffuse
        sim.model.light_ambient[:] = handles.base_light_ambient
        sim.model.light_specular[:] = handles.base_light_specular
        sim.model.geom_rgba[:] = handles.base_geom_rgba

    def _apply_domain_randomization(self, libero_env, rng: np.random.Generator) -> None:
        sim = libero_env._env.sim
        handles = self._get_sim_handles(libero_env)
        self._restore_baseline(sim, handles)

        # Cube-table and cube-gripper friction randomization.
        for gid in handles.cube_collision_geom_ids:
            slide = float(rng.uniform(self.args.dr_cube_friction_min, self.args.dr_cube_friction_max))
            sim.model.geom_friction[gid] = self._friction_triplet(slide)

        table_slide = float(rng.uniform(self.args.dr_table_friction_min, self.args.dr_table_friction_max))
        for gid in handles.table_collision_geom_ids:
            sim.model.geom_friction[gid] = self._friction_triplet(table_slide)

        for gid in handles.gripper_collision_geom_ids:
            slide = float(rng.uniform(self.args.dr_gripper_friction_min, self.args.dr_gripper_friction_max))
            sim.model.geom_friction[gid] = self._friction_triplet(slide)

        # Cube mass randomization.
        for bid in handles.cube_body_ids:
            base_mass = float(handles.base_body_mass[bid])
            mass_scale = float(rng.uniform(self.args.dr_cube_mass_scale_min, self.args.dr_cube_mass_scale_max))
            sim.model.body_mass[bid] = base_mass * mass_scale

        if self.args.dr_lighting:
            for lid in handles.light_ids:
                diffuse_scale = float(
                    rng.uniform(self.args.dr_light_diffuse_scale_min, self.args.dr_light_diffuse_scale_max)
                )
                spec_scale = float(
                    rng.uniform(self.args.dr_light_specular_scale_min, self.args.dr_light_specular_scale_max)
                )
                ambient_scalar = float(rng.uniform(self.args.dr_light_ambient_min, self.args.dr_light_ambient_max))

                sim.model.light_diffuse[lid] = np.clip(
                    handles.base_light_diffuse[lid] * diffuse_scale,
                    0.0,
                    2.5,
                )
                sim.model.light_specular[lid] = np.clip(
                    handles.base_light_specular[lid] * spec_scale,
                    0.0,
                    2.5,
                )
                sim.model.light_ambient[lid] = np.asarray(
                    [ambient_scalar, ambient_scalar, ambient_scalar],
                    dtype=np.float64,
                )

        # Texture-like color variation via visual color jitter.
        if self.args.dr_color_jitter > 0.0:
            for gid in handles.cube_visual_geom_ids:
                base_rgba = handles.base_geom_rgba[gid].copy()
                jitter = rng.uniform(-self.args.dr_color_jitter, self.args.dr_color_jitter, size=3)
                sim.model.geom_rgba[gid, :3] = np.clip(base_rgba[:3] + jitter, 0.0, 1.0)
                sim.model.geom_rgba[gid, 3] = base_rgba[3]

        if self.args.dr_table_color_jitter > 0.0:
            for gid in handles.table_visual_geom_ids:
                base_rgba = handles.base_geom_rgba[gid].copy()
                jitter = float(
                    rng.uniform(-self.args.dr_table_color_jitter, self.args.dr_table_color_jitter)
                )
                sim.model.geom_rgba[gid, :3] = np.clip(base_rgba[:3] + jitter, 0.0, 1.0)
                sim.model.geom_rgba[gid, 3] = base_rgba[3]

        sim.forward()

    def _sample_action_disturbance(self, rng: np.random.Generator) -> ActionDisturbance:
        if not self.args.domain_rand:
            return ActionDisturbance(delay_steps=0, noise_std=0.0)
        if not bool(getattr(self.args, "teacher_action_disturbance", False)):
            return ActionDisturbance(delay_steps=0, noise_std=0.0)

        delay_steps = int(
            rng.integers(
                low=self.args.dr_action_delay_min,
                high=self.args.dr_action_delay_max + 1,
            )
        )
        noise_std = float(
            rng.uniform(self.args.dr_action_noise_std_min, self.args.dr_action_noise_std_max)
        )
        return ActionDisturbance(delay_steps=delay_steps, noise_std=noise_std)

    @staticmethod
    def _apply_action_disturbance(
        desired_action: np.ndarray,
        disturbance: ActionDisturbance,
        rng: np.random.Generator,
    ) -> np.ndarray:
        action = np.asarray(desired_action, dtype=np.float32).copy()
        motion = action[:6].copy()

        if disturbance.noise_std > 0.0:
            noise = rng.normal(loc=0.0, scale=disturbance.noise_std, size=6).astype(np.float32)
            motion = np.clip(motion + noise, -1.0, 1.0)

        disturbance.motion_queue.append(motion.astype(np.float32))

        if len(disturbance.motion_queue) > disturbance.delay_steps:
            delayed_motion = disturbance.motion_queue.pop(0)
        else:
            delayed_motion = np.zeros((6,), dtype=np.float32)

        applied = action.copy()
        applied[:6] = delayed_motion
        applied[6] = float(np.clip(action[6], -1.0, 1.0))
        return applied

    def _step_and_record(
        self,
        vec_env,
        obs: dict[str, Any],
        desired_action: np.ndarray,
        task_text: str,
        frames: list[dict[str, Any]],
        disturbance: ActionDisturbance,
        rng: np.random.Generator,
    ) -> tuple[dict[str, Any], bool, bool]:
        ensembled_action = self._apply_temporal_ensemble(desired_action)
        applied_action = self._apply_action_disturbance(ensembled_action, disturbance, rng)
        next_obs, _, terminated, truncated, info = vec_env.step(applied_action.reshape(1, -1))
        done = bool(terminated[0] or truncated[0])
        is_success = bool(np.asarray(info.get("is_success", [False]))[0])

        frame = {
            f"{OBS_IMAGES}.image": _normalize_frame_uint8_hwc(
                np.asarray(obs["pixels"]["image"][0]),
                rotate_deg=int(getattr(self.args, "dataset_camera_rotate_deg", 0)),
            ),
            f"{OBS_IMAGES}.image2": _normalize_frame_uint8_hwc(
                np.asarray(obs["pixels"]["image2"][0]),
                rotate_deg=int(getattr(self.args, "dataset_camera_rotate_deg", 0)),
            ),
            OBS_STATE: self._obs_state8(obs),
            ACTION: np.asarray(applied_action, dtype=np.float32),
            "task": task_text,
        }
        frames.append(frame)
        return next_obs, done, is_success

    def _move_to(
        self,
        vec_env,
        obs: dict[str, Any],
        target_xyz: np.ndarray,
        gripper_cmd: float,
        target_quat_xyzw: np.ndarray | None,
        task_text: str,
        frames: list[dict[str, Any]],
        max_steps: int,
        tol: float,
        disturbance: ActionDisturbance,
        rng: np.random.Generator,
        stop_on_success: bool = False,
    ) -> tuple[dict[str, Any], bool, bool, int]:
        steps = 0
        success_seen = False
        prev_motion = np.zeros((3,), dtype=np.float32)
        prev_rot_motion = np.zeros((3,), dtype=np.float32)
        alpha = float(np.clip(self.args.motion_smoothing_alpha, 0.0, 0.95))
        max_delta = float(max(0.02, self.args.motion_max_delta))
        max_rot_delta = float(max(0.02, self.args.motion_max_rot_delta))
        max_norm = float(np.clip(self.args.motion_max_norm, 0.05, 1.0))
        max_rot_norm = float(np.clip(self.args.motion_max_rot_norm, 0.05, 1.0))
        slowdown_radius = float(max(self.args.motion_slowdown_radius_m, tol * 2.0))
        deadband = float(max(0.0, self.args.motion_deadband_m))
        rot_deadband = float(max(0.0, self.args.motion_rot_deadband_rad))
        scale = float(max(1e-6, self.args.translation_action_scale))
        rot_scale = float(max(1e-6, self.args.rotation_action_scale))
        step_size_m = float(max(0.002, getattr(self.args, "motion_step_size_m", 0.012)))
        within_tol_count = 0
        target_quat = None if target_quat_xyzw is None else self._quat_xyzw_normalize(target_quat_xyzw)
        for _ in range(max_steps):
            attempt_deadline = getattr(self, "_attempt_deadline_monotonic", None)
            if attempt_deadline is not None and time.monotonic() >= float(attempt_deadline):
                self._attempt_timed_out = True
                return obs, False, False, steps
            eef = self._eef_pos(obs)
            err = target_xyz - eef
            dist = float(np.linalg.norm(err))
            if dist < tol:
                within_tol_count += 1
                if within_tol_count >= 2:
                    settle_action = np.zeros((7,), dtype=np.float32)
                    settle_action[6] = float(gripper_cmd)
                    obs, done, is_success = self._step_and_record(
                        vec_env=vec_env,
                        obs=obs,
                        desired_action=settle_action,
                        task_text=task_text,
                        frames=frames,
                        disturbance=disturbance,
                        rng=rng,
                    )
                    steps += 1
                    success_seen = bool(success_seen or is_success)
                    if stop_on_success and success_seen:
                        return obs, False, True, steps
                    if done:
                        return obs, True, is_success, steps
                    return obs, False, bool(success_seen), steps
            else:
                within_tol_count = 0

            action = np.zeros((7,), dtype=np.float32)
            if dist <= deadband:
                raw_motion = np.zeros((3,), dtype=np.float32)
            else:
                direction = (err / max(dist, 1e-8)).astype(np.float32)
                step_m = min(step_size_m, dist)
                if dist < slowdown_radius:
                    step_m *= max(0.12, dist / slowdown_radius)
                desired_delta = (direction * step_m).astype(np.float32)
                raw_motion = (desired_delta / scale).astype(np.float32)
            raw_norm = float(np.linalg.norm(raw_motion))
            if raw_norm > max_norm:
                raw_motion = (raw_motion * (max_norm / raw_norm)).astype(np.float32)
            smooth_motion = ((alpha * prev_motion) + ((1.0 - alpha) * raw_motion)).astype(np.float32)
            delta = np.clip(smooth_motion - prev_motion, -max_delta, max_delta)
            cmd_motion = np.clip(prev_motion + delta, -1.0, 1.0).astype(np.float32)
            prev_motion = cmd_motion

            cmd_rot_motion = np.zeros((3,), dtype=np.float32)
            if bool(self.args.maintain_eef_orientation) and target_quat is not None:
                current_quat = self._eef_quat(obs)
                rot_vec_err = self._rotvec_error_to_target(current_quat, target_quat)
                rot_mag = float(np.linalg.norm(rot_vec_err))
                if rot_mag > rot_deadband:
                    raw_rot = (rot_vec_err / rot_scale).astype(np.float32)
                    raw_rot_norm = float(np.linalg.norm(raw_rot))
                    if raw_rot_norm > max_rot_norm:
                        raw_rot = (raw_rot * (max_rot_norm / raw_rot_norm)).astype(np.float32)
                    smooth_rot = ((alpha * prev_rot_motion) + ((1.0 - alpha) * raw_rot)).astype(np.float32)
                    delta_rot = np.clip(smooth_rot - prev_rot_motion, -max_rot_delta, max_rot_delta)
                    cmd_rot_motion = np.clip(prev_rot_motion + delta_rot, -1.0, 1.0).astype(np.float32)
                    prev_rot_motion = cmd_rot_motion
                else:
                    prev_rot_motion = np.zeros((3,), dtype=np.float32)

            action[:3] = cmd_motion
            action[3:6] = cmd_rot_motion
            action[6] = float(gripper_cmd)
            obs, done, is_success = self._step_and_record(
                vec_env=vec_env,
                obs=obs,
                desired_action=action,
                task_text=task_text,
                frames=frames,
                disturbance=disturbance,
                rng=rng,
            )
            steps += 1
            success_seen = bool(success_seen or is_success)
            if stop_on_success and success_seen:
                return obs, False, True, steps
            if done:
                return obs, True, is_success, steps
        return obs, False, bool(success_seen), steps

    def _hold(
        self,
        vec_env,
        obs: dict[str, Any],
        gripper_cmd: float,
        target_quat_xyzw: np.ndarray | None,
        n_steps: int,
        task_text: str,
        frames: list[dict[str, Any]],
        disturbance: ActionDisturbance,
        rng: np.random.Generator,
        stop_on_success: bool = False,
    ) -> tuple[dict[str, Any], bool, bool, int]:
        steps = 0
        success_seen = False
        target_quat = None if target_quat_xyzw is None else self._quat_xyzw_normalize(target_quat_xyzw)
        rot_scale = float(max(1e-6, self.args.rotation_action_scale))
        rot_deadband = float(max(0.0, self.args.motion_rot_deadband_rad))
        max_rot_norm = float(np.clip(self.args.motion_max_rot_norm, 0.05, 1.0))
        for _ in range(n_steps):
            attempt_deadline = getattr(self, "_attempt_deadline_monotonic", None)
            if attempt_deadline is not None and time.monotonic() >= float(attempt_deadline):
                self._attempt_timed_out = True
                return obs, False, False, steps
            action = np.zeros((7,), dtype=np.float32)
            if bool(self.args.maintain_eef_orientation) and target_quat is not None:
                current_quat = self._eef_quat(obs)
                rot_vec_err = self._rotvec_error_to_target(current_quat, target_quat)
                rot_mag = float(np.linalg.norm(rot_vec_err))
                if rot_mag > rot_deadband:
                    rot_cmd = (rot_vec_err / rot_scale).astype(np.float32)
                    rot_cmd_norm = float(np.linalg.norm(rot_cmd))
                    if rot_cmd_norm > max_rot_norm:
                        rot_cmd = (rot_cmd * (max_rot_norm / rot_cmd_norm)).astype(np.float32)
                    action[3:6] = np.clip(rot_cmd, -1.0, 1.0)
            action[6] = float(gripper_cmd)
            obs, done, is_success = self._step_and_record(
                vec_env=vec_env,
                obs=obs,
                desired_action=action,
                task_text=task_text,
                frames=frames,
                disturbance=disturbance,
                rng=rng,
            )
            steps += 1
            success_seen = bool(success_seen or is_success)
            if stop_on_success and success_seen:
                return obs, False, True, steps
            if done:
                return obs, True, is_success, steps
        return obs, False, bool(success_seen), steps

    def _run_attempt(
        self,
        vec_env,
        task_id: int,
        seed: int,
        open_cmd: float,
        close_cmd: float,
        preferred_source_side: str | None = None,
    ) -> RolloutResult:
        self._attempt_timed_out = False
        timeout_s = float(max(0.0, getattr(self.args, "attempt_timeout_s", 0.0)))
        self._attempt_deadline_monotonic = (
            time.monotonic() + timeout_s if timeout_s > 0.0 else None
        )
        try:
            obs, _ = vec_env.reset(seed=seed)
            libero_env = vec_env.envs[0]
            self._reset_temporal_ensembler()

            rng = np.random.default_rng(seed)
            layout_meta: dict[str, Any] = {
                "scenario_index": -1,
                "scenario_name": "not_set",
                "seed_hint": int(seed),
                "mirrored": False,
                "mirror_mode": str(getattr(self.args, "layout_mirror_mode", "seed_toggle")),
            }
            obj_of_interest = list(libero_env._env.obj_of_interest)
            if len(obj_of_interest) != 2:
                task_text = str(libero_env.task_description)
                disturbance = self._sample_action_disturbance(rng)
                return RolloutResult(
                    frames=[],
                    success=False,
                    steps=0,
                    reason="invalid_obj_of_interest",
                    task_text=task_text,
                    task_id=task_id,
                    seed=seed,
                    open_cmd=open_cmd,
                    close_cmd=close_cmd,
                    applied_delay_steps=disturbance.delay_steps,
                    applied_noise_std=disturbance.noise_std,
                    layout_meta=dict(layout_meta),
                )

            cube_name, bin_name = obj_of_interest[0], obj_of_interest[1]
            task_text_hint = str(libero_env.task_description).strip()
            reach_ref_xy = np.asarray(obs["robot_state"]["eef"]["pos"][0][:2], dtype=np.float64).copy()
            if self.args.layout_rand:
                self._apply_layout_randomization(
                    libero_env,
                    rng,
                    seed_hint=seed,
                    source_cube=str(cube_name),
                    target_bin=str(bin_name),
                    preferred_source_side=preferred_source_side,
                    reach_ref_xy=reach_ref_xy,
                    task_text=task_text_hint,
                )
                layout_meta = dict(self._last_layout_meta)
                self._annotate_curriculum_split_meta(layout_meta)
                requested_curriculum_split = str(getattr(self.args, "curriculum_split", "all"))
                actual_curriculum_split = str(layout_meta.get("curriculum_split_label", "unspecified"))
                if requested_curriculum_split != "all" and actual_curriculum_split != requested_curriculum_split:
                    return RolloutResult(
                        frames=[],
                        success=False,
                        steps=0,
                        reason=f"filtered_curriculum_split_{requested_curriculum_split}",
                        task_text=task_text_hint,
                        task_id=task_id,
                        seed=seed,
                        open_cmd=open_cmd,
                        close_cmd=close_cmd,
                        applied_delay_steps=0,
                        applied_noise_std=0.0,
                        layout_meta=dict(layout_meta),
                    )
            if self.args.domain_rand:
                self._apply_domain_randomization(libero_env, rng)
            disturbance = self._sample_action_disturbance(rng)

            obj_of_interest = list(getattr(libero_env._env, "obj_of_interest", []))
            if len(obj_of_interest) >= 2:
                cube_name, bin_name = str(obj_of_interest[0]), str(obj_of_interest[1])

            # Refresh observation from raw env step (avoid LiberoEnv auto-reset during no-op refresh).
            action_dim = self._action_dim(libero_env)
            raw_obs, _, _, _ = libero_env._env.step(get_libero_dummy_action(action_dim))
            obs = self._with_leading_batch_dim(libero_env._format_raw_obs(raw_obs))
            task_text = str(libero_env.task_description).strip()
            if len(task_text) == 0:
                source_color = self._cube_color(str(cube_name))
                target_color = self._bin_color(str(bin_name))
                task_text = f"Pick the {source_color} cube and place it in the {target_color} bin."
            layout_meta["source_cube"] = str(cube_name)
            layout_meta["target_bin"] = str(bin_name)
            layout_meta["source_color"] = self._cube_color(str(cube_name))
            layout_meta["target_color"] = self._bin_color(str(bin_name))
            source_pos_now = self._body_pos(libero_env, cube_name)
            bins_now = self._bin_positions(libero_env)
            target_bin_pos_now = self._body_pos(libero_env, bin_name)
            ref_x_now = float(np.mean([p[0] for p in bins_now.values()])) if bins_now else 0.0
            layout_meta["source_side"] = self._x_side(
                float(source_pos_now[0]),
                ref_x_now,
                float(self.args.layout_side_margin),
            )
            table_ref_x = 0.5 * (float(self.args.layout_cube_x_min) + float(self.args.layout_cube_x_max))
            layout_meta["source_side_table"] = self._x_side(
                float(source_pos_now[0]),
                table_ref_x,
                float(self.args.layout_side_margin),
            )
            layout_meta["source_cube_xy_dist_to_eef"] = float(
                np.linalg.norm(np.asarray(source_pos_now[:2], dtype=np.float64) - reach_ref_xy)
            )
            layout_meta["target_bin_xy_dist_to_eef"] = float(
                np.linalg.norm(np.asarray(target_bin_pos_now[:2], dtype=np.float64) - reach_ref_xy)
            )
            if self._source_too_close_to_target_bin(
                bins=bins_now,
                cubes={str(cube_name): source_pos_now},
                source_cube=str(cube_name),
                target_bin=str(bin_name),
            ):
                return RolloutResult(
                    frames=[],
                    success=False,
                    steps=0,
                    reason="source_inside_target_bin_at_start",
                    task_text=task_text,
                    task_id=task_id,
                    seed=seed,
                    open_cmd=open_cmd,
                    close_cmd=close_cmd,
                    applied_delay_steps=disturbance.delay_steps,
                    applied_noise_std=disturbance.noise_std,
                    layout_meta=dict(layout_meta),
                )
            if not self._validate_reach_constraints(
                bins=bins_now,
                cubes=self._cube_positions(libero_env),
                reach_ref_xy=reach_ref_xy,
                source_cube=str(cube_name),
                target_bin=str(bin_name),
            ):
                return RolloutResult(
                    frames=[],
                    success=False,
                    steps=0,
                    reason="reach_invalid_after_refresh",
                    task_text=task_text,
                    task_id=task_id,
                    seed=seed,
                    open_cmd=open_cmd,
                    close_cmd=close_cmd,
                    applied_delay_steps=disturbance.delay_steps,
                    applied_noise_std=disturbance.noise_std,
                    layout_meta=dict(layout_meta),
                )
            if bool(libero_env._env.check_success()):
                return RolloutResult(
                    frames=[],
                    success=False,
                    steps=0,
                    reason="already_success_at_start",
                    task_text=task_text,
                    task_id=task_id,
                    seed=seed,
                    open_cmd=open_cmd,
                    close_cmd=close_cmd,
                    applied_delay_steps=disturbance.delay_steps,
                    applied_noise_std=disturbance.noise_std,
                    layout_meta=dict(layout_meta),
                )

            frames: list[dict[str, Any]] = []
            total_steps = 0
            eef_quat_target = self._eef_quat(obs)

            bin_pos = self._body_pos(libero_env, bin_name)
            bin_hover = bin_pos + np.asarray([0.0, 0.0, self.args.place_hover_z_offset], dtype=np.float32)
            bin_drop = bin_pos + np.asarray([0.0, 0.0, self.args.place_drop_z_offset], dtype=np.float32)
            bin_place = bin_pos + np.asarray([0.0, 0.0, self.args.place_final_z_offset], dtype=np.float32)
            pre_release = bin_pos + np.asarray([0.0, 0.0, self.args.place_pre_release_z_offset], dtype=np.float32)
            retreat = bin_pos + np.asarray([0.0, 0.0, self.args.place_retreat_z_offset], dtype=np.float32)

            cube_start = self._body_pos(libero_env, cube_name)
            grasped = False
            grasp_attempts = max(1, int(self.args.grasp_retry_count) + 1)
            for grasp_pass in range(grasp_attempts):
                cube_target = self._body_pos(libero_env, cube_name)
                cube_hover = cube_target + np.asarray([0.0, 0.0, self.args.pick_hover_z_offset], dtype=np.float32)
                retry_depth = float(grasp_pass) * float(self.args.grasp_retry_depth_step)
                cube_grasp = cube_target + np.asarray(
                    [0.0, 0.0, self.args.pick_grasp_z_offset - retry_depth],
                    dtype=np.float32,
                )
                cube_close_lift = cube_target + np.asarray(
                    [0.0, 0.0, self.args.pick_close_lift_z_offset],
                    dtype=np.float32,
                )
                cube_lift = cube_target + np.asarray([0.0, 0.0, self.args.pick_lift_z_offset], dtype=np.float32)

                hold_open_steps = int(
                    self.args.pre_open_steps if grasp_pass == 0 else max(4, self.args.pre_open_steps // 2)
                )
                plan = [
                    ("hold", {"cmd": open_cmd, "n": hold_open_steps}),
                    ("move", {"target": cube_hover, "cmd": open_cmd, "tol": self.args.cartesian_tolerance}),
                    ("move", {"target": cube_grasp, "cmd": open_cmd, "tol": self.args.cartesian_tolerance}),
                    # Begin lifting as soon as the gripper closes so the demos do not contain a
                    # long zero-motion "close and wait" phase around grasp. Use a short initial
                    # lift first so the fingers can seal contact before the full lift.
                    ("move", {"target": cube_close_lift, "cmd": close_cmd, "tol": self.args.cartesian_tolerance}),
                    ("move", {"target": cube_lift, "cmd": close_cmd, "tol": self.args.cartesian_tolerance}),
                ]

                for op, cfg in plan:
                    if total_steps >= self.args.max_steps_per_episode:
                        break
                    if op == "move":
                        obs, done, is_success, used = self._move_to(
                            vec_env=vec_env,
                            obs=obs,
                            target_xyz=cfg["target"],
                            gripper_cmd=cfg["cmd"],
                            target_quat_xyzw=eef_quat_target,
                            task_text=task_text,
                            frames=frames,
                            max_steps=min(self.args.max_motion_steps, self.args.max_steps_per_episode - total_steps),
                            tol=cfg["tol"],
                            disturbance=disturbance,
                            rng=rng,
                        )
                    else:
                        obs, done, is_success, used = self._hold(
                            vec_env=vec_env,
                            obs=obs,
                            gripper_cmd=cfg["cmd"],
                            target_quat_xyzw=eef_quat_target,
                            n_steps=min(int(cfg["n"]), self.args.max_steps_per_episode - total_steps),
                            task_text=task_text,
                            frames=frames,
                            disturbance=disturbance,
                            rng=rng,
                        )
                    total_steps += used
                    if self._attempt_timed_out:
                        return RolloutResult(
                            frames=frames,
                            success=False,
                            steps=total_steps,
                            reason="attempt_timeout",
                            task_text=task_text,
                            task_id=task_id,
                            seed=seed,
                            open_cmd=open_cmd,
                            close_cmd=close_cmd,
                            applied_delay_steps=disturbance.delay_steps,
                            applied_noise_std=disturbance.noise_std,
                            layout_meta=dict(layout_meta),
                        )
                    if done:
                        return RolloutResult(
                            frames=frames,
                            success=bool(is_success),
                            steps=total_steps,
                            reason="env_terminated_early",
                            task_text=task_text,
                            task_id=task_id,
                            seed=seed,
                            open_cmd=open_cmd,
                            close_cmd=close_cmd,
                            applied_delay_steps=disturbance.delay_steps,
                            applied_noise_std=disturbance.noise_std,
                            layout_meta=dict(layout_meta),
                        )

                cube_after_lift = self._body_pos(libero_env, cube_name)
                grasped = bool(cube_after_lift[2] > (cube_start[2] + self.args.min_cube_lift_for_grasp))
                if grasped:
                    break

            if not grasped:
                return RolloutResult(
                    frames=frames,
                    success=False,
                    steps=total_steps,
                    reason="grasp_failed",
                    task_text=task_text,
                    task_id=task_id,
                    seed=seed,
                    open_cmd=open_cmd,
                    close_cmd=close_cmd,
                    applied_delay_steps=disturbance.delay_steps,
                    applied_noise_std=disturbance.noise_std,
                    layout_meta=dict(layout_meta),
                )

            # Keep a fixed-lift-height XY transfer before descending near the bin so the arm
            # does not change Z while crossing the table.
            transfer_z = float(self._eef_pos(obs)[2])
            bin_xy_transfer = np.asarray([float(bin_pos[0]), float(bin_pos[1]), transfer_z], dtype=np.float32)

            place_plan = [
                ("move", {"target": bin_xy_transfer, "cmd": close_cmd, "tol": self.args.cartesian_tolerance}),
                # Descend near the bin while closed; release only at low final placement pose.
                ("move", {"target": pre_release, "cmd": close_cmd, "tol": self.args.cartesian_tolerance}),
                (
                    "move",
                    {
                        "target": bin_place,
                        "cmd": close_cmd,
                        "tol": self.args.cartesian_tolerance,
                        "mark_drop": True,
                    },
                ),
                ("hold", {"cmd": close_cmd, "n": self.args.place_settle_close_steps}),
                ("hold", {"cmd": open_cmd, "n": self.args.pre_release_open_steps}),
                ("hold", {"cmd": open_cmd, "n": self.args.open_steps_after_place}),
                ("move", {"target": retreat, "cmd": open_cmd, "tol": self.args.cartesian_tolerance}),
                ("hold", {"cmd": open_cmd, "n": self.args.post_place_open_steps}),
            ]

            def _finish_with_open_tail(current_obs, total_steps_now: int) -> RolloutResult:
                # Add a short visible release tail and stop immediately.
                # Frames are recorded from the *pre-action* observation in `_step_and_record`, so to
                # visibly show the gripper open we need at least two open-command steps:
                #   1) apply open command
                #   2) record a frame whose pre-action obs already reflects the opened gripper
                tail_steps_req = int(max(1, self.args.open_steps_after_place))
                remaining = max(0, int(self.args.max_steps_per_episode - total_steps_now))
                min_visible_open_steps = 2
                if remaining < min_visible_open_steps:
                    return RolloutResult(
                        frames=frames,
                        success=False,
                        steps=int(total_steps_now),
                        reason="success_without_release_budget",
                        task_text=task_text,
                        task_id=task_id,
                        seed=seed,
                        open_cmd=open_cmd,
                        close_cmd=close_cmd,
                        applied_delay_steps=disturbance.delay_steps,
                        applied_noise_std=disturbance.noise_std,
                        layout_meta=dict(layout_meta),
                    )
                tail_steps = min(max(tail_steps_req, min_visible_open_steps), remaining)
                obs_after_tail = current_obs
                used_tail = 0
                tail_success = bool(libero_env._env.check_success())
                done_tail = False
                for tail_idx in range(tail_steps):
                    action = np.zeros((7,), dtype=np.float32)
                    action[6] = float(open_cmd)
                    obs_after_tail, done_tail, is_success_tail = self._step_and_record(
                        vec_env=vec_env,
                        obs=obs_after_tail,
                        desired_action=action,
                        task_text=task_text,
                        frames=frames,
                        disturbance=disturbance,
                        rng=rng,
                    )
                    used_tail += 1
                    tail_success = bool(tail_success or is_success_tail or libero_env._env.check_success())
                    if done_tail and tail_idx >= (min_visible_open_steps - 1):
                        break
                final_steps = int(total_steps_now + used_tail)
                return RolloutResult(
                    frames=frames,
                    success=bool(tail_success),
                    steps=final_steps,
                    reason="success_with_release_tail" if tail_success else "place_failed_after_release_tail",
                    task_text=task_text,
                    task_id=task_id,
                    seed=seed,
                    open_cmd=open_cmd,
                    close_cmd=close_cmd,
                    applied_delay_steps=disturbance.delay_steps,
                    applied_noise_std=disturbance.noise_std,
                    layout_meta=dict(layout_meta),
                )

            release_started = False
            drop_reached = False
            explicit_post_drop_open_observed = False
            for _, (op, cfg) in enumerate(place_plan):
                if total_steps >= self.args.max_steps_per_episode:
                    break
                remaining_total = int(self.args.max_steps_per_episode - total_steps)
                if remaining_total <= 0:
                    break
                if float(cfg["cmd"]) == float(open_cmd):
                    release_started = True
                reserve_release_steps = 0
                if not release_started:
                    reserve_release_steps = max(
                        2,
                        int(self.args.pre_release_open_steps) + int(self.args.open_steps_after_place),
                    )
                step_budget = max(0, remaining_total - reserve_release_steps)
                if not release_started and step_budget <= 0:
                    break
                if op == "move":
                    obs, done, is_success, used = self._move_to(
                        vec_env=vec_env,
                        obs=obs,
                        target_xyz=cfg["target"],
                        gripper_cmd=cfg["cmd"],
                        target_quat_xyzw=eef_quat_target,
                        task_text=task_text,
                        frames=frames,
                        max_steps=min(self.args.max_motion_steps, step_budget),
                        tol=cfg["tol"],
                        disturbance=disturbance,
                        rng=rng,
                        stop_on_success=True,
                    )
                else:
                    hold_budget = remaining_total if release_started else step_budget
                    obs, done, is_success, used = self._hold(
                        vec_env=vec_env,
                        obs=obs,
                        gripper_cmd=cfg["cmd"],
                        target_quat_xyzw=eef_quat_target,
                        n_steps=min(int(cfg["n"]), hold_budget),
                        task_text=task_text,
                        frames=frames,
                        disturbance=disturbance,
                        rng=rng,
                        stop_on_success=True,
                    )
                total_steps += used
                if self._attempt_timed_out:
                    return RolloutResult(
                        frames=frames,
                        success=False,
                        steps=total_steps,
                        reason="attempt_timeout",
                        task_text=task_text,
                        task_id=task_id,
                        seed=seed,
                        open_cmd=open_cmd,
                        close_cmd=close_cmd,
                        applied_delay_steps=disturbance.delay_steps,
                        applied_noise_std=disturbance.noise_std,
                        layout_meta=dict(layout_meta),
                    )
                if op == "move" and bool(cfg.get("mark_drop", False)) and used > 0:
                    drop_reached = True
                if op == "hold" and float(cfg["cmd"]) == float(open_cmd) and drop_reached and used > 0:
                    explicit_post_drop_open_observed = True

                if explicit_post_drop_open_observed:
                    placed_success = bool(is_success) or bool(libero_env._env.check_success())
                    return RolloutResult(
                        frames=frames,
                        success=placed_success,
                        steps=total_steps,
                        reason="success_after_explicit_release"
                        if placed_success
                        else "place_failed_after_explicit_release",
                        task_text=task_text,
                        task_id=task_id,
                        seed=seed,
                        open_cmd=open_cmd,
                        close_cmd=close_cmd,
                        applied_delay_steps=disturbance.delay_steps,
                        applied_noise_std=disturbance.noise_std,
                        layout_meta=dict(layout_meta),
                    )
                if bool(is_success) and not explicit_post_drop_open_observed:
                    return _finish_with_open_tail(obs, total_steps)
                if done:
                    if bool(is_success) and not release_started:
                        return _finish_with_open_tail(obs, total_steps)
                    return RolloutResult(
                        frames=frames,
                        success=bool(is_success),
                        steps=total_steps,
                        reason="env_terminated_after_release" if bool(is_success) else "env_terminated_during_place",
                        task_text=task_text,
                        task_id=task_id,
                        seed=seed,
                        open_cmd=open_cmd,
                        close_cmd=close_cmd,
                        applied_delay_steps=disturbance.delay_steps,
                        applied_noise_std=disturbance.noise_std,
                        layout_meta=dict(layout_meta),
                    )

            success = bool(libero_env._env.check_success())
            if not success and total_steps < self.args.max_steps_per_episode:
                retry_drop = bin_pos + np.asarray([0.0, 0.0, self.args.place_drop_retry_z_offset], dtype=np.float32)
                retry_plan = [
                    ("move", {"target": retry_drop, "cmd": close_cmd, "tol": self.args.cartesian_tolerance}),
                    ("hold", {"cmd": open_cmd, "n": self.args.open_steps_retry}),
                    ("move", {"target": retreat, "cmd": open_cmd, "tol": self.args.cartesian_tolerance}),
                ]
                for op, cfg in retry_plan:
                    if total_steps >= self.args.max_steps_per_episode:
                        break
                    if op == "move":
                        obs, done, is_success, used = self._move_to(
                            vec_env=vec_env,
                            obs=obs,
                            target_xyz=cfg["target"],
                            gripper_cmd=cfg["cmd"],
                            target_quat_xyzw=eef_quat_target,
                            task_text=task_text,
                            frames=frames,
                            max_steps=min(self.args.max_motion_steps, self.args.max_steps_per_episode - total_steps),
                            tol=cfg["tol"],
                            disturbance=disturbance,
                            rng=rng,
                        )
                    else:
                        obs, done, is_success, used = self._hold(
                            vec_env=vec_env,
                            obs=obs,
                            gripper_cmd=cfg["cmd"],
                            target_quat_xyzw=eef_quat_target,
                            n_steps=min(int(cfg["n"]), self.args.max_steps_per_episode - total_steps),
                            task_text=task_text,
                            frames=frames,
                            disturbance=disturbance,
                            rng=rng,
                        )
                    total_steps += used
                    if self._attempt_timed_out:
                        return RolloutResult(
                            frames=frames,
                            success=False,
                            steps=total_steps,
                            reason="attempt_timeout",
                            task_text=task_text,
                            task_id=task_id,
                            seed=seed,
                            open_cmd=open_cmd,
                            close_cmd=close_cmd,
                            applied_delay_steps=disturbance.delay_steps,
                            applied_noise_std=disturbance.noise_std,
                            layout_meta=dict(layout_meta),
                        )
                    if done:
                        success = bool(is_success)
                        break
                if not success:
                    success = bool(libero_env._env.check_success())

            if success and not explicit_post_drop_open_observed:
                return _finish_with_open_tail(obs, total_steps)

            final_reason = "success" if success else "place_failed"
            return RolloutResult(
                frames=frames,
                success=success,
                steps=total_steps,
                reason=final_reason,
                task_text=task_text,
                task_id=task_id,
                seed=seed,
                open_cmd=open_cmd,
                close_cmd=close_cmd,
                applied_delay_steps=disturbance.delay_steps,
                applied_noise_std=disturbance.noise_std,
                layout_meta=dict(layout_meta),
            )
        finally:
            self._attempt_deadline_monotonic = None
            self._attempt_timed_out = False

    def collect_episode(
        self,
        vec_env,
        task_id: int,
        seed: int,
        preferred_source_side: str | None = None,
    ) -> RolloutResult:
        cmd_pairs = [(float(self.args.open_gripper_cmd), float(self.args.close_gripper_cmd))]
        if self.args.auto_swap_gripper:
            cmd_pairs.append((-float(self.args.open_gripper_cmd), -float(self.args.close_gripper_cmd)))

        last = None
        for open_cmd, close_cmd in cmd_pairs:
            result = self._run_attempt(
                vec_env=vec_env,
                task_id=task_id,
                seed=seed,
                open_cmd=open_cmd,
                close_cmd=close_cmd,
                preferred_source_side=preferred_source_side,
            )
            last = result
            if result.success:
                return result
            if result.reason != "grasp_failed":
                break

        return last if last is not None else RolloutResult(
            frames=[],
            success=False,
            steps=0,
            reason="internal_error",
            task_text="",
            task_id=task_id,
            seed=seed,
            open_cmd=1.0,
            close_cmd=-1.0,
            applied_delay_steps=0,
            applied_noise_std=0.0,
        )


def build_features(main_h: int, main_w: int, wrist_h: int, wrist_w: int) -> dict[str, Any]:
    return {
        ACTION: {
            "dtype": "float32",
            "shape": (7,),
            "names": ["dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper"],
        },
        f"{OBS_IMAGES}.image": {
            "dtype": "video",
            "shape": (3, main_h, main_w),
            "names": ["channels", "height", "width"],
        },
        f"{OBS_IMAGES}.image2": {
            "dtype": "video",
            "shape": (3, wrist_h, wrist_w),
            "names": ["channels", "height", "width"],
        },
        OBS_STATE: {
            "dtype": "float32",
            "shape": (8,),
            "names": [
                "eef_x",
                "eef_y",
                "eef_z",
                "eef_axis_x",
                "eef_axis_y",
                "eef_axis_z",
                "gripper_qpos_l",
                "gripper_qpos_r",
            ],
        },
    }


def pick_task_id(
    mode: str,
    task_ids: list[int],
    episode_idx: int,
    rng: random.Random,
    fixed_task_id: int | None,
    per_task_saved_counts: dict[int, int] | None = None,
    per_task_target: int | None = None,
) -> int:
    if mode == "random":
        return int(rng.choice(task_ids))
    if mode == "balanced_random":
        if per_task_saved_counts is None or per_task_target is None:
            raise ValueError("balanced_random requires per-task saved counts and per-task target.")
        eligible = [int(tid) for tid in task_ids if int(per_task_saved_counts.get(int(tid), 0)) < int(per_task_target)]
        if not eligible:
            raise ValueError("No eligible task remains for balanced_random selection.")
        min_count = min(int(per_task_saved_counts.get(int(tid), 0)) for tid in eligible)
        frontier = [int(tid) for tid in eligible if int(per_task_saved_counts.get(int(tid), 0)) == int(min_count)]
        return int(rng.choice(frontier))
    if mode == "cycle":
        return int(task_ids[episode_idx % len(task_ids)])
    if mode == "fixed":
        if fixed_task_id is None:
            raise ValueError("--fixed-task-id is required when --task-mode=fixed.")
        if int(fixed_task_id) not in task_ids:
            raise ValueError(f"Fixed task id {fixed_task_id} not in available task ids {task_ids}.")
        return int(fixed_task_id)
    raise ValueError(f"Unknown task mode: {mode}")


def _positions_for_seed(
    vec_env, seed: int, collector: UR5SortingCollector
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    obs, _ = vec_env.reset(seed=seed)
    libero_env = vec_env.envs[0]
    rng = np.random.default_rng(seed)
    obj_of_interest = list(getattr(libero_env._env, "obj_of_interest", []))
    source_cube = str(obj_of_interest[0]) if len(obj_of_interest) >= 1 else None
    target_bin = str(obj_of_interest[1]) if len(obj_of_interest) >= 2 else None
    task_text = str(getattr(libero_env, "task_description", "")).strip()
    reach_ref_xy = np.asarray(obs["robot_state"]["eef"]["pos"][0][:2], dtype=np.float64).copy()
    layout_meta: dict[str, Any] = {
        "scenario_index": -1,
        "scenario_name": "layout_randomization_disabled",
        "bin_mode": "disabled",
        "cube_mode": "disabled",
        "seed_hint": int(seed),
        "mirrored": False,
        "mirror_mode": str(getattr(collector.args, "layout_mirror_mode", "seed_toggle")),
    }
    if collector.args.layout_rand:
        collector._apply_layout_randomization(
            libero_env,
            rng,
            seed_hint=seed,
            source_cube=source_cube,
            target_bin=target_bin,
            reach_ref_xy=reach_ref_xy,
            task_text=task_text,
        )
        layout_meta = dict(collector._last_layout_meta)
    return (
        UR5SortingCollector._cube_positions(libero_env),
        UR5SortingCollector._bin_positions(libero_env),
        layout_meta,
    )


def log_randomization_statistics(vec_env, seed: int, n_resets: int, collector: UR5SortingCollector) -> None:
    if n_resets < 2:
        raise ValueError("--rand-stats-resets must be >= 2 for randomization analysis.")

    cube_samples: list[dict[str, np.ndarray]] = []
    bin_samples: list[dict[str, np.ndarray]] = []
    layout_metas: list[dict[str, Any]] = []
    for i in range(n_resets):
        cubes, bins, meta = _positions_for_seed(vec_env, seed + i, collector)
        cube_samples.append(cubes)
        bin_samples.append(bins)
        layout_metas.append(meta)

    cube_names = sorted(cube_samples[0].keys())
    bin_names = sorted(bin_samples[0].keys())
    logging.info("Randomization spread over %d resets:", n_resets)
    for cube in cube_names:
        coords = np.asarray([s[cube][:2] for s in cube_samples], dtype=np.float64)
        xs = coords[:, 0]
        ys = coords[:, 1]
        deltas = np.linalg.norm(np.diff(coords, axis=0), axis=1)

        logging.info(
            "  %s | x:[%.3f, %.3f] y:[%.3f, %.3f] span_cm:(%.1f, %.1f) avg_delta_cm:%.2f",
            cube,
            float(xs.min()),
            float(xs.max()),
            float(ys.min()),
            float(ys.max()),
            float((xs.max() - xs.min()) * 100.0),
            float((ys.max() - ys.min()) * 100.0),
            float(deltas.mean() * 100.0),
        )
    for bin_name in bin_names:
        coords = np.asarray([s[bin_name][:2] for s in bin_samples], dtype=np.float64)
        xs = coords[:, 0]
        ys = coords[:, 1]
        deltas = np.linalg.norm(np.diff(coords, axis=0), axis=1)

        logging.info(
            "  %s | x:[%.3f, %.3f] y:[%.3f, %.3f] span_cm:(%.1f, %.1f) avg_delta_cm:%.2f",
            bin_name,
            float(xs.min()),
            float(xs.max()),
            float(ys.min()),
            float(ys.max()),
            float((xs.max() - xs.min()) * 100.0),
            float((ys.max() - ys.min()) * 100.0),
            float(deltas.mean() * 100.0),
        )

    if collector.args.layout_rand:
        scenario_counts = collections.Counter(str(m.get("scenario_name", "unknown")) for m in layout_metas)
        bin_mode_counts = collections.Counter(str(m.get("bin_mode", "unknown")) for m in layout_metas)
        cube_mode_counts = collections.Counter(str(m.get("cube_mode", "unknown")) for m in layout_metas)
        mirror_counts = collections.Counter(bool(m.get("mirrored", False)) for m in layout_metas)
        wrong_bin_source_count = sum(
            1
            for m in layout_metas
            if bool(m.get("wrong_bin_is_source_cube", False))
        )

        logging.info("Layout scenario coverage over %d resets: %s", n_resets, dict(sorted(scenario_counts.items())))
        logging.info("Bin mode coverage over %d resets: %s", n_resets, dict(sorted(bin_mode_counts.items())))
        logging.info("Cube mode coverage over %d resets: %s", n_resets, dict(sorted(cube_mode_counts.items())))
        logging.info(
            "Wrong-bin source-cube coverage over %d resets: %d",
            n_resets,
            int(wrong_bin_source_count),
        )
        table_side_counts = collections.Counter(
            (
                int(m.get("cube_side_counts_table", {}).get("left", 0)),
                int(m.get("cube_side_counts_table", {}).get("right", 0)),
            )
            for m in layout_metas
        )
        logging.info(
            "Mirror coverage over %d resets: %s",
            n_resets,
            {"non_mirrored": int(mirror_counts.get(False, 0)), "mirrored": int(mirror_counts.get(True, 0))},
        )
        logging.info("Table-side cube split coverage over %d resets: %s", n_resets, dict(sorted(table_side_counts.items())))


def verify_layout_coverage(vec_env, base_seed: int, n_resets: int, collector: UR5SortingCollector) -> None:
    if not collector.args.layout_rand:
        return
    if str(getattr(collector.args, "layout_curriculum_mode", "none")).strip().lower() == "cubes_sweep":
        logging.info("Layout coverage check skipped in curriculum mode (single controlled scenario).")
        return
    if n_resets <= 0:
        raise ValueError("--coverage-resets must be > 0.")
    if str(getattr(collector.args, "layout_mode_policy", "seed_cycle")).strip().lower() == "seed_cycle":
        required_resets = len(collector._layout_scenarios())
        if n_resets < required_resets:
            raise ValueError(
                f"--coverage-resets must be >= {required_resets} when --layout-mode-policy=seed_cycle."
            )

    required_bin_modes = {
        "edge_lr",
        "middle_side_by_side",
        "middle_in_line",
        "left_cluster",
        "right_cluster",
        "front_back_split",
        "diagonal_corners",
    }
    required_cube_modes = {
        "scatter",
        "both_sides",
        "line_horizontal",
        "pair_clusters",
        "left_only",
        "right_only",
        "edge_scatter",
        "wrong_bin",
    }

    metas: list[dict[str, Any]] = []
    for i in range(n_resets):
        _, _, meta = _positions_for_seed(vec_env=vec_env, seed=base_seed + i, collector=collector)
        metas.append(meta)

    scenario_names = {str(m.get("scenario_name", "")) for m in metas}
    bin_modes_seen = {str(m.get("bin_mode", "")) for m in metas}
    cube_modes_seen = {str(m.get("cube_mode", "")) for m in metas}

    missing_bin_modes = sorted(required_bin_modes - bin_modes_seen)
    missing_cube_modes = sorted(required_cube_modes - cube_modes_seen)

    wrong_bin_seen = any("wrong_bin_cube" in m for m in metas)
    left_seen = any(int(m.get("cube_side_counts", {}).get("left", 0)) >= 2 for m in metas)
    right_seen = any(int(m.get("cube_side_counts", {}).get("right", 0)) >= 2 for m in metas)
    split_seen = any(
        int(m.get("cube_side_counts", {}).get("left", 0)) >= 1
        and int(m.get("cube_side_counts", {}).get("right", 0)) >= 1
        for m in metas
    )
    table_left_seen = any(int(m.get("cube_side_counts_table", {}).get("left", 0)) >= 1 for m in metas)
    table_right_seen = any(int(m.get("cube_side_counts_table", {}).get("right", 0)) >= 1 for m in metas)
    table_split_seen = any(
        int(m.get("cube_side_counts_table", {}).get("left", 0)) >= 1
        and int(m.get("cube_side_counts_table", {}).get("right", 0)) >= 1
        for m in metas
    )

    logging.info(
        "Layout coverage check | resets=%d scenarios=%d bin_modes=%d cube_modes=%d",
        n_resets,
        len(scenario_names),
        len(bin_modes_seen),
        len(cube_modes_seen),
    )
    logging.info("Layout coverage check | scenarios=%s", sorted(scenario_names))

    if missing_bin_modes:
        raise RuntimeError(f"Layout coverage failed: missing bin modes {missing_bin_modes}")
    if missing_cube_modes:
        raise RuntimeError(f"Layout coverage failed: missing cube modes {missing_cube_modes}")
    if not wrong_bin_seen:
        raise RuntimeError("Layout coverage failed: wrong-bin initialization scenario was never sampled.")
    source_conditioned = any(m.get("wrong_bin_source_cube_name") is not None for m in metas)
    wrong_bin_source_seen = any(bool(m.get("wrong_bin_is_source_cube", False)) for m in metas)
    if source_conditioned and not wrong_bin_source_seen:
        raise RuntimeError("Layout coverage failed: source cube was never initialized in wrong-color bin.")
    if not left_seen or not right_seen or not split_seen:
        raise RuntimeError(
            "Layout coverage failed: cube side diversity missing "
            f"(left_seen={left_seen}, right_seen={right_seen}, split_seen={split_seen})."
        )
    if not table_left_seen or not table_right_seen or not table_split_seen:
        raise RuntimeError(
            "Layout coverage failed: table-side diversity missing "
            f"(table_left_seen={table_left_seen}, table_right_seen={table_right_seen}, "
            f"table_split_seen={table_split_seen})."
        )
    mirror_mode = str(getattr(collector.args, "layout_mirror_mode", "seed_toggle")).strip().lower()
    if mirror_mode != "none" and n_resets > 1:
        mirrored_seen = any(bool(m.get("mirrored", False)) for m in metas)
        non_mirrored_seen = any(not bool(m.get("mirrored", False)) for m in metas)
        if not mirrored_seen or not non_mirrored_seen:
            raise RuntimeError(
                "Layout coverage failed: mirror-mode requires both mirrored and non-mirrored resets, "
                f"got mirrored_seen={mirrored_seen}, non_mirrored_seen={non_mirrored_seen}."
            )


def verify_seed_behavior(vec_env, base_seed: int, collector: UR5SortingCollector) -> None:
    seed_a = base_seed + 1234
    seed_b = seed_a + 1

    cubes_a1, bins_a1, _ = _positions_for_seed(vec_env, seed_a, collector)
    cubes_a2, bins_a2, _ = _positions_for_seed(vec_env, seed_a, collector)
    cubes_b, bins_b, _ = _positions_for_seed(vec_env, seed_b, collector)

    cube_names = sorted(cubes_a1.keys())
    bin_names = sorted(bins_a1.keys())

    same_seed_max_delta = 0.0
    diff_seed_max_delta = 0.0
    for cube in cube_names:
        da = float(np.linalg.norm(cubes_a1[cube][:2] - cubes_a2[cube][:2]))
        db = float(np.linalg.norm(cubes_a1[cube][:2] - cubes_b[cube][:2]))
        same_seed_max_delta = max(same_seed_max_delta, da)
        diff_seed_max_delta = max(diff_seed_max_delta, db)
    for bin_name in bin_names:
        da = float(np.linalg.norm(bins_a1[bin_name][:2] - bins_a2[bin_name][:2]))
        db = float(np.linalg.norm(bins_a1[bin_name][:2] - bins_b[bin_name][:2]))
        same_seed_max_delta = max(same_seed_max_delta, da)
        diff_seed_max_delta = max(diff_seed_max_delta, db)

    same_tol = float(max(1e-6, getattr(collector.args, "seed_repro_tolerance", 0.005)))
    same_ok = same_seed_max_delta <= same_tol
    diff_ok = diff_seed_max_delta > 1e-5

    logging.info(
        "Seed check | same_seed=%d max_delta=%.12f tol=%.6f | diff_seed=%d max_delta=%.6f",
        seed_a,
        same_seed_max_delta,
        same_tol,
        seed_b,
        diff_seed_max_delta,
    )

    if not same_ok:
        raise RuntimeError(
            "Seed reproducibility check failed: same seed drift exceeded tolerance "
            f"(max_delta={same_seed_max_delta:.6f}, tol={same_tol:.6f})."
        )
    if not diff_ok:
        raise RuntimeError(
            "Seed diversity check failed: different seed did not produce a different cube layout."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous LIBERO UR5e sorting dataset collection.")

    parser.add_argument("--repo-id", default="local/libero_ur5_cube_sorting_auto")
    parser.add_argument("--root", default="outputs/lerobot_datasets")
    parser.add_argument("--overwrite", default="false")
    parser.add_argument("--suite", default="libero_ur5_cube_sorting")

    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--num-collector-workers", type=int, default=1)
    parser.add_argument(
        "--parallel-worker-seed-stride",
        type=int,
        default=1000000,
        help="Seed offset per parallel worker when --num-collector-workers > 1.",
    )
    parser.add_argument(
        "--parallel-merge-shards",
        default="true",
        help="When using parallel workers, merge shard datasets into --repo-id at the end.",
    )
    parser.add_argument(
        "--cleanup-shard-datasets",
        default="true",
        help="When using parallel workers, delete shard datasets after successful merge.",
    )
    parser.add_argument("--max-attempts-per-episode", type=int, default=8)
    parser.add_argument("--max-total-attempts", type=int, default=10000)
    parser.add_argument("--max-steps-per-episode", type=int, default=300)
    parser.add_argument("--max-motion-steps", type=int, default=130)
    parser.add_argument(
        "--attempt-timeout-s",
        type=float,
        default=180.0,
        help="Wall-clock timeout per attempt; returns attempt_timeout if exceeded.",
    )

    parser.add_argument("--task-mode", choices=["random", "balanced_random", "cycle", "fixed"], default="random")
    parser.add_argument("--fixed-task-id", type=int, default=None)
    parser.add_argument("--analysis-task-id", type=int, default=None)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--seed-list-file",
        type=str,
        default=None,
        help="Optional file with one seed per line. When set, collection consumes these seeds in order instead of using sequential seed+attempt indexing.",
    )
    parser.add_argument(
        "--constant-seed-per-episode",
        default="false",
        help="If true, uses exactly --seed for every attempt (debug mode for fixed-layout reproducibility).",
    )
    parser.add_argument("--robot", default="UR5e")
    parser.add_argument("--init-states", default="false")

    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--observation-width", type=int, default=256)
    parser.add_argument("--observation-height", type=int, default=256)

    parser.add_argument("--open-gripper-cmd", type=float, default=-1.0)
    parser.add_argument("--close-gripper-cmd", type=float, default=1.0)
    parser.add_argument("--auto-swap-gripper", default="false")

    parser.add_argument("--translation-action-scale", type=float, default=0.0160)
    parser.add_argument("--rotation-action-scale", type=float, default=0.20)
    parser.add_argument("--motion-smoothing-alpha", type=float, default=0.12)
    parser.add_argument("--motion-max-delta", type=float, default=0.24)
    parser.add_argument("--motion-max-rot-delta", type=float, default=0.24)
    parser.add_argument("--motion-max-norm", type=float, default=0.80)
    parser.add_argument("--motion-max-rot-norm", type=float, default=0.35)
    parser.add_argument("--motion-slowdown-radius-m", type=float, default=0.10)
    parser.add_argument("--motion-deadband-m", type=float, default=0.0015)
    parser.add_argument("--motion-rot-deadband-rad", type=float, default=0.0030)
    parser.add_argument("--maintain-eef-orientation", default="true")
    parser.add_argument("--motion-step-size-m", type=float, default=0.014)
    parser.add_argument("--cartesian-tolerance", type=float, default=0.0120)
    parser.add_argument("--author-temporal-ensemble", default="false")
    parser.add_argument("--temporal-ensemble-coeff", type=float, default=0.01)
    parser.add_argument("--temporal-ensemble-horizon", type=int, default=8)
    parser.add_argument("--pick-hover-z-offset", type=float, default=0.10)
    parser.add_argument("--pick-grasp-z-offset", type=float, default=0.012)
    parser.add_argument("--pick-close-lift-z-offset", type=float, default=0.04)
    parser.add_argument("--pick-lift-z-offset", type=float, default=0.15)
    parser.add_argument("--grasp-retry-count", type=int, default=3)
    parser.add_argument("--grasp-retry-depth-step", type=float, default=0.0025)
    parser.add_argument("--grasp-retry-extra-close-steps", type=int, default=12)
    parser.add_argument("--place-hover-z-offset", type=float, default=0.12)
    parser.add_argument("--place-pre-release-z-offset", type=float, default=0.06)
    parser.add_argument("--pre-release-open-steps", type=int, default=8)
    parser.add_argument("--place-drop-z-offset", type=float, default=0.028)
    parser.add_argument("--place-final-z-offset", type=float, default=0.012)
    parser.add_argument("--place-settle-close-steps", type=int, default=4)
    parser.add_argument("--place-drop-retry-z-offset", type=float, default=0.020)
    parser.add_argument("--place-retreat-z-offset", type=float, default=0.12)
    parser.add_argument("--min-cube-lift-for-grasp", type=float, default=0.016)
    parser.add_argument("--pre-open-steps", type=int, default=5)
    parser.add_argument("--close-steps", type=int, default=24)
    parser.add_argument("--open-steps-after-place", type=int, default=12)
    parser.add_argument("--open-steps-retry", type=int, default=12)
    parser.add_argument("--post-place-open-steps", type=int, default=5)
    parser.add_argument("--strict-release-check", default="false")

    parser.add_argument("--save-failed", default="false")
    parser.add_argument("--parallel-video-encoding", default="false")
    parser.add_argument("--repair-dataset-consistency", default="true")
    parser.add_argument("--image-writer-processes", type=int, default=0)
    parser.add_argument("--image-writer-threads", type=int, default=4)
    parser.add_argument("--vcodec", choices=["h264", "hevc", "libsvtav1"], default="h264")
    parser.add_argument("--push-to-hub", default="false")
    parser.add_argument("--episode-artifacts-root", default="outputs/libero_collection_artifacts")
    parser.add_argument("--save-episode-mp4", default="true")
    parser.add_argument("--save-failed-attempt-mp4", default="false")
    parser.add_argument("--episode-video-view", choices=["side_by_side", "main", "wrist"], default="side_by_side")
    parser.add_argument(
        "--camera-rotate-deg",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help=(
            "Rotation used for artifact/debug MP4 rendering only. "
            "Dataset frames are always stored with canonical 180deg rotation."
        ),
    )
    parser.add_argument("--write-attempt-log-jsonl", default="true")
    parser.add_argument("--write-collector-log-file", default="true")

    # Analysis/proof flags.
    parser.add_argument("--log-randomization-stats", default="false")
    parser.add_argument("--rand-stats-resets", type=int, default=50)
    parser.add_argument("--verify-seed-behavior", default="false")
    parser.add_argument("--seed-repro-tolerance", type=float, default=0.005)
    parser.add_argument("--verify-layout-coverage", default="false")
    parser.add_argument("--coverage-resets", type=int, default=60)
    parser.add_argument("--analysis-only", default="false")

    # Procedural layout randomization (default ON).
    parser.add_argument("--layout-rand", default="true")
    parser.add_argument(
        "--layout-curriculum-mode",
        choices=["none", "cubes_sweep"],
        default="none",
        help="Optional controlled-randomness mode: fixed bins + deterministic cube sweep.",
    )
    parser.add_argument("--layout-mode-policy", choices=["seed_cycle", "random"], default="random")
    parser.add_argument("--layout-mirror-mode", choices=["seed_toggle", "random", "none"], default="seed_toggle")
    parser.add_argument(
        "--layout-wrong-bin-prob",
        type=float,
        default=0.25,
        help="In random layout mode, probability that a wrong-bin scenario is prioritized.",
    )
    parser.add_argument("--layout-rand-settle-steps", type=int, default=6)
    parser.add_argument(
        "--layout-post-settle-retries",
        type=int,
        default=8,
        help="Resample full layout if post-settle checks fail (reach or spacing).",
    )
    parser.add_argument("--layout-sample-tries", type=int, default=1200)
    parser.add_argument("--layout-side-margin", type=float, default=0.03)
    parser.add_argument(
        "--layout-global-y-offset",
        type=float,
        default=0.0,
        help="Shared Y offset applied to both bin and cube ranges to move all objects together.",
    )
    parser.add_argument("--balance-source-sides", default="true")
    parser.add_argument("--balance-side-tolerance", type=int, default=2)

    parser.add_argument(
        "--layout-bin-x-min",
        type=float,
        default=DEFAULT_BIN_LAYOUT_BOUNDS["x_min"],
        help="Minimum legal bin-center X. Full bin footprint may extend by +/-7.5 cm from this center bound.",
    )
    parser.add_argument(
        "--layout-bin-x-max",
        type=float,
        default=DEFAULT_BIN_LAYOUT_BOUNDS["x_max"],
        help="Maximum legal bin-center X. Full bin footprint may extend by +/-7.5 cm from this center bound.",
    )
    parser.add_argument(
        "--layout-bin-y-min",
        type=float,
        default=DEFAULT_BIN_LAYOUT_BOUNDS["y_min"],
        help="Minimum legal bin-center Y. Full bin footprint may extend by +/-7.5 cm from this center bound.",
    )
    parser.add_argument(
        "--layout-bin-y-max",
        type=float,
        default=DEFAULT_BIN_LAYOUT_BOUNDS["y_max"],
        help="Maximum legal bin-center Y. Full bin footprint may extend by +/-7.5 cm from this center bound.",
    )

    parser.add_argument(
        "--layout-cube-x-min",
        type=float,
        default=DEFAULT_CUBE_LAYOUT_BOUNDS["x_min"],
        help="Minimum legal cube-center X. Full cube footprint may extend by +/-2.85 cm from this center bound.",
    )
    parser.add_argument(
        "--layout-cube-x-max",
        type=float,
        default=DEFAULT_CUBE_LAYOUT_BOUNDS["x_max"],
        help="Maximum legal cube-center X. Full cube footprint may extend by +/-2.85 cm from this center bound.",
    )
    parser.add_argument(
        "--layout-cube-y-min",
        type=float,
        default=DEFAULT_CUBE_LAYOUT_BOUNDS["y_min"],
        help="Minimum legal cube-center Y. Full cube footprint may extend by +/-2.85 cm from this center bound.",
    )
    parser.add_argument(
        "--layout-cube-y-max",
        type=float,
        default=DEFAULT_CUBE_LAYOUT_BOUNDS["y_max"],
        help="Maximum legal cube-center Y. Full cube footprint may extend by +/-2.85 cm from this center bound.",
    )
    parser.add_argument(
        "--layout-robot-relation-mode",
        choices=["table_y_axis"],
        default="table_y_axis",
        help="How to interpret 'closest/farthest from the robot' during layout randomization. The active pipeline uses raw table y only.",
    )
    parser.add_argument(
        "--layout-robot-ref-x",
        type=float,
        default=None,
        help="Unused legacy option. Robot-relative layout selection now uses only raw table y.",
    )
    parser.add_argument(
        "--layout-robot-ref-y",
        type=float,
        default=None,
        help="Unused legacy option. Robot-relative layout selection now uses only raw table y.",
    )
    parser.add_argument(
        "--layout-robot-ref-y-extra",
        type=float,
        default=DEFAULT_LAYOUT_ROBOT_REF_EXTRA_Y_M,
        help="Unused legacy option. Robot-relative layout selection now uses only raw table y.",
    )
    parser.add_argument(
        "--layout-robot-relation-min-gap",
        type=float,
        default=0.10,
        help="Minimum required separation margin (m) between the selected source cube and the other same-color cube for robot-relative tasks.",
    )

    parser.add_argument("--layout-min-bin-dist", type=float, default=0.18)
    parser.add_argument("--layout-min-cube-dist", type=float, default=0.095)
    parser.add_argument("--layout-min-cube-bin-dist", type=float, default=0.12)
    parser.add_argument("--layout-max-bin-eef-dist", type=float, default=0.40)
    parser.add_argument("--layout-max-cube-eef-dist", type=float, default=0.45)
    parser.add_argument("--layout-max-source-cube-eef-dist", type=float, default=0.38)
    parser.add_argument("--layout-max-target-bin-eef-dist", type=float, default=0.34)
    parser.add_argument("--layout-curriculum-red-bin-x", type=float, default=-0.20)
    parser.add_argument("--layout-curriculum-red-bin-y", type=float, default=-0.04)
    parser.add_argument("--layout-curriculum-green-bin-x", type=float, default=0.00)
    parser.add_argument("--layout-curriculum-green-bin-y", type=float, default=-0.04)
    parser.add_argument("--layout-curriculum-grid-x", type=int, default=14)
    parser.add_argument("--layout-curriculum-grid-y", type=int, default=10)
    parser.add_argument("--layout-curriculum-jitter", type=float, default=0.004)
    parser.add_argument("--layout-curriculum-phase-stride", type=int, default=1)
    parser.add_argument("--layout-curriculum-cube-stride", type=int, default=19)
    parser.add_argument("--layout-curriculum-phase-tries", type=int, default=96)
    parser.add_argument(
        "--curriculum-split",
        choices=["all", "train", "val", "test"],
        default="all",
        help="Collect only one held-out split of cubes_sweep layouts, keyed by curriculum cell signature.",
    )
    parser.add_argument("--curriculum-split-modulus", type=int, default=5)
    parser.add_argument("--curriculum-split-train-buckets", default="0,1,2")
    parser.add_argument("--curriculum-split-val-buckets", default="3")
    parser.add_argument("--curriculum-split-test-buckets", default="4")

    # Domain randomization flags (default ON).
    parser.add_argument("--domain-rand", default="true")
    parser.add_argument("--teacher-action-disturbance", default="false")

    parser.add_argument("--dr-cube-friction-min", type=float, default=0.90)
    parser.add_argument("--dr-cube-friction-max", type=float, default=1.05)
    parser.add_argument("--dr-table-friction-min", type=float, default=0.55)
    parser.add_argument("--dr-table-friction-max", type=float, default=0.75)
    parser.add_argument("--dr-gripper-friction-min", type=float, default=0.95)
    parser.add_argument("--dr-gripper-friction-max", type=float, default=1.20)

    parser.add_argument("--dr-cube-mass-scale-min", type=float, default=0.95)
    parser.add_argument("--dr-cube-mass-scale-max", type=float, default=1.05)

    parser.add_argument("--dr-action-delay-min", type=int, default=0)
    parser.add_argument("--dr-action-delay-max", type=int, default=2)
    parser.add_argument("--dr-action-noise-std-min", type=float, default=0.000)
    parser.add_argument("--dr-action-noise-std-max", type=float, default=0.015)

    parser.add_argument("--dr-lighting", default="false")
    parser.add_argument("--dr-light-diffuse-scale-min", type=float, default=0.85)
    parser.add_argument("--dr-light-diffuse-scale-max", type=float, default=1.20)
    parser.add_argument("--dr-light-specular-scale-min", type=float, default=0.80)
    parser.add_argument("--dr-light-specular-scale-max", type=float, default=1.20)
    parser.add_argument("--dr-light-ambient-min", type=float, default=0.00)
    parser.add_argument("--dr-light-ambient-max", type=float, default=0.10)

    parser.add_argument("--dr-color-jitter", type=float, default=0.0)
    parser.add_argument("--dr-table-color-jitter", type=float, default=0.0)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    forced_disable_balance_for_constant_seed = False
    args.init_states = parse_bool(args.init_states)
    args.auto_swap_gripper = parse_bool(args.auto_swap_gripper)
    args.save_failed = parse_bool(args.save_failed)
    args.push_to_hub = parse_bool(args.push_to_hub)
    args.overwrite = parse_bool(args.overwrite)
    args.save_episode_mp4 = parse_bool(args.save_episode_mp4)
    args.save_failed_attempt_mp4 = parse_bool(args.save_failed_attempt_mp4)
    args.write_attempt_log_jsonl = parse_bool(args.write_attempt_log_jsonl)
    args.write_collector_log_file = parse_bool(args.write_collector_log_file)

    args.log_randomization_stats = parse_bool(args.log_randomization_stats)
    args.verify_seed_behavior = parse_bool(args.verify_seed_behavior)
    args.verify_layout_coverage = parse_bool(args.verify_layout_coverage)
    args.analysis_only = parse_bool(args.analysis_only)
    args.layout_rand = parse_bool(args.layout_rand)
    args.balance_source_sides = parse_bool(args.balance_source_sides)
    args.author_temporal_ensemble = parse_bool(args.author_temporal_ensemble)
    args.strict_release_check = parse_bool(args.strict_release_check)
    args.maintain_eef_orientation = parse_bool(args.maintain_eef_orientation)
    args.parallel_video_encoding = parse_bool(args.parallel_video_encoding)
    args.repair_dataset_consistency = parse_bool(args.repair_dataset_consistency)
    args.parallel_merge_shards = parse_bool(args.parallel_merge_shards)
    args.cleanup_shard_datasets = parse_bool(args.cleanup_shard_datasets)
    args.constant_seed_per_episode = parse_bool(args.constant_seed_per_episode)
    args.curriculum_split_train_buckets = parse_int_csv(args.curriculum_split_train_buckets)
    args.curriculum_split_val_buckets = parse_int_csv(args.curriculum_split_val_buckets)
    args.curriculum_split_test_buckets = parse_int_csv(args.curriculum_split_test_buckets)
    args.seed_list = load_seed_list_file(args.seed_list_file)

    # In deterministic overfit mode, side-balance filtering can endlessly drop
    # otherwise valid episodes because table side never changes with a fixed seed.
    if args.constant_seed_per_episode and args.balance_source_sides:
        forced_disable_balance_for_constant_seed = True
        args.balance_source_sides = False

    args.domain_rand = parse_bool(args.domain_rand)
    args.dr_lighting = parse_bool(args.dr_lighting)
    args.teacher_action_disturbance = parse_bool(args.teacher_action_disturbance)

    if args.robot.strip() != "UR5e":
        raise ValueError("This script is built for UR5e. Set --robot UR5e.")
    if args.init_states:
        raise ValueError(
            "This collector requires randomized resets with --init-states false. "
            "Set --init-states false."
        )
    if args.num_episodes <= 0:
        raise ValueError("--num-episodes must be > 0.")
    if args.num_collector_workers <= 0:
        raise ValueError("--num-collector-workers must be > 0.")
    if args.parallel_worker_seed_stride <= 0:
        raise ValueError("--parallel-worker-seed-stride must be > 0.")
    if args.seed_list and args.num_collector_workers != 1:
        raise ValueError("--seed-list-file currently requires --num-collector-workers 1.")
    if args.seed_list and args.constant_seed_per_episode:
        raise ValueError("--seed-list-file cannot be combined with --constant-seed-per-episode true.")
    if args.fps <= 0:
        raise ValueError("--fps must be > 0.")
    if args.max_attempts_per_episode <= 0:
        raise ValueError("--max-attempts-per-episode must be > 0.")
    if args.attempt_timeout_s < 0.0:
        raise ValueError("--attempt-timeout-s must be >= 0.")
    if args.seed_repro_tolerance < 0.0:
        raise ValueError("--seed-repro-tolerance must be >= 0.")
    if args.translation_action_scale <= 0.0:
        raise ValueError("--translation-action-scale must be > 0.")
    if args.rotation_action_scale <= 0.0:
        raise ValueError("--rotation-action-scale must be > 0.")
    if args.motion_max_delta <= 0.0:
        raise ValueError("--motion-max-delta must be > 0.")
    if args.motion_max_rot_delta <= 0.0:
        raise ValueError("--motion-max-rot-delta must be > 0.")
    if args.motion_max_norm <= 0.0 or args.motion_max_norm > 1.0:
        raise ValueError("--motion-max-norm must be in (0, 1].")
    if args.motion_max_rot_norm <= 0.0 or args.motion_max_rot_norm > 1.0:
        raise ValueError("--motion-max-rot-norm must be in (0, 1].")
    if args.motion_slowdown_radius_m <= 0.0:
        raise ValueError("--motion-slowdown-radius-m must be > 0.")
    if args.motion_deadband_m < 0.0:
        raise ValueError("--motion-deadband-m must be >= 0.")
    if args.motion_rot_deadband_rad < 0.0:
        raise ValueError("--motion-rot-deadband-rad must be >= 0.")
    if args.motion_step_size_m <= 0.0:
        raise ValueError("--motion-step-size-m must be > 0.")
    if args.temporal_ensemble_coeff < 0.0:
        raise ValueError("--temporal-ensemble-coeff must be >= 0.")
    if args.temporal_ensemble_horizon <= 0:
        raise ValueError("--temporal-ensemble-horizon must be > 0.")
    if args.grasp_retry_count < 0:
        raise ValueError("--grasp-retry-count must be >= 0.")
    if args.grasp_retry_depth_step < 0.0:
        raise ValueError("--grasp-retry-depth-step must be >= 0.")
    if args.grasp_retry_extra_close_steps < 0:
        raise ValueError("--grasp-retry-extra-close-steps must be >= 0.")
    if args.pre_release_open_steps < 0:
        raise ValueError("--pre-release-open-steps must be >= 0.")
    if args.place_settle_close_steps < 0:
        raise ValueError("--place-settle-close-steps must be >= 0.")
    if args.balance_side_tolerance < 0:
        raise ValueError("--balance-side-tolerance must be >= 0.")
    if args.layout_curriculum_grid_x < 2 or args.layout_curriculum_grid_y < 2:
        raise ValueError("--layout-curriculum-grid-x and --layout-curriculum-grid-y must be >= 2.")
    if args.layout_curriculum_jitter < 0.0:
        raise ValueError("--layout-curriculum-jitter must be >= 0.")
    if args.layout_curriculum_phase_stride <= 0:
        raise ValueError("--layout-curriculum-phase-stride must be > 0.")
    if args.layout_curriculum_cube_stride <= 0:
        raise ValueError("--layout-curriculum-cube-stride must be > 0.")
    if args.layout_curriculum_phase_tries <= 0:
        raise ValueError("--layout-curriculum-phase-tries must be > 0.")
    if args.curriculum_split_modulus <= 0:
        raise ValueError("--curriculum-split-modulus must be > 0.")
    split_sets = {
        "train": set(int(x) for x in args.curriculum_split_train_buckets),
        "val": set(int(x) for x in args.curriculum_split_val_buckets),
        "test": set(int(x) for x in args.curriculum_split_test_buckets),
    }
    for split_name, buckets in split_sets.items():
        for bucket in buckets:
            if bucket < 0 or bucket >= int(args.curriculum_split_modulus):
                raise ValueError(
                    f"--curriculum-split-* bucket {bucket} for {split_name} is outside [0, {int(args.curriculum_split_modulus) - 1}]."
                )
    if split_sets["train"] & split_sets["val"] or split_sets["train"] & split_sets["test"] or split_sets["val"] & split_sets["test"]:
        raise ValueError("Curriculum split bucket sets must be disjoint.")
    if args.curriculum_split != "all" and str(args.layout_curriculum_mode).strip().lower() != "cubes_sweep":
        raise ValueError("--curriculum-split requires --layout-curriculum-mode=cubes_sweep.")

    if args.dr_action_delay_min < 0 or args.dr_action_delay_max < args.dr_action_delay_min:
        raise ValueError("Invalid action-delay range for domain randomization.")
    if args.dr_action_noise_std_min < 0.0 or args.dr_action_noise_std_max < args.dr_action_noise_std_min:
        raise ValueError("Invalid action-noise range for domain randomization.")
    if args.pick_close_lift_z_offset < args.pick_grasp_z_offset:
        raise ValueError("--pick-close-lift-z-offset should be >= --pick-grasp-z-offset.")
    if args.pick_close_lift_z_offset > args.pick_lift_z_offset:
        raise ValueError("--pick-close-lift-z-offset should be <= --pick-lift-z-offset.")
    if args.place_pre_release_z_offset < args.place_drop_z_offset:
        raise ValueError("--place-pre-release-z-offset should be >= --place-drop-z-offset.")
    if args.place_drop_z_offset < args.place_final_z_offset:
        raise ValueError("--place-drop-z-offset should be >= --place-final-z-offset.")
    if args.place_final_z_offset < 0.0:
        raise ValueError("--place-final-z-offset must be >= 0.")
    if args.place_pre_release_z_offset > args.place_hover_z_offset:
        raise ValueError("--place-pre-release-z-offset should be <= --place-hover-z-offset.")
    if args.layout_rand_settle_steps < 0:
        raise ValueError("--layout-rand-settle-steps must be >= 0.")
    if args.layout_post_settle_retries <= 0:
        raise ValueError("--layout-post-settle-retries must be > 0.")
    if args.layout_sample_tries <= 0:
        raise ValueError("--layout-sample-tries must be > 0.")
    if args.layout_wrong_bin_prob < 0.0 or args.layout_wrong_bin_prob > 1.0:
        raise ValueError("--layout-wrong-bin-prob must be in [0,1].")
    if args.coverage_resets <= 0:
        raise ValueError("--coverage-resets must be > 0.")
    if args.layout_bin_x_min >= args.layout_bin_x_max or args.layout_bin_y_min >= args.layout_bin_y_max:
        raise ValueError("Invalid procedural bin bounds.")
    if args.layout_cube_x_min >= args.layout_cube_x_max or args.layout_cube_y_min >= args.layout_cube_y_max:
        raise ValueError("Invalid procedural cube bounds.")
    effective_bin_y_min = float(args.layout_bin_y_min) + float(args.layout_global_y_offset)
    effective_bin_y_max = float(args.layout_bin_y_max) + float(args.layout_global_y_offset)
    effective_cube_y_min = float(args.layout_cube_y_min) + float(args.layout_global_y_offset)
    effective_cube_y_max = float(args.layout_cube_y_max) + float(args.layout_global_y_offset)
    if effective_bin_y_min >= effective_bin_y_max:
        raise ValueError("Invalid effective procedural bin Y bounds after --layout-global-y-offset.")
    if effective_cube_y_min >= effective_cube_y_max:
        raise ValueError("Invalid effective procedural cube Y bounds after --layout-global-y-offset.")
    if args.layout_min_bin_dist <= 0.0 or args.layout_min_cube_dist <= 0.0 or args.layout_min_cube_bin_dist <= 0.0:
        raise ValueError("Layout minimum distances must be > 0.")
    if (
        args.layout_max_bin_eef_dist <= 0.0
        or args.layout_max_cube_eef_dist <= 0.0
        or args.layout_max_source_cube_eef_dist <= 0.0
        or args.layout_max_target_bin_eef_dist <= 0.0
    ):
        raise ValueError("Reach-distance limits must be > 0.")
    if args.layout_max_source_cube_eef_dist > args.layout_max_cube_eef_dist + 1e-9:
        raise ValueError("--layout-max-source-cube-eef-dist must be <= --layout-max-cube-eef-dist.")
    if args.layout_max_target_bin_eef_dist > args.layout_max_bin_eef_dist + 1e-9:
        raise ValueError("--layout-max-target-bin-eef-dist must be <= --layout-max-bin-eef-dist.")
    requested_camera_rotate_deg = int(args.camera_rotate_deg) % 360
    # Canonical LIBERO/SmolVLA convention: dataset images are 180deg-rotated vs raw MuJoCo render.
    dataset_camera_rotate_deg = 180
    args.requested_camera_rotate_deg = requested_camera_rotate_deg
    args.dataset_camera_rotate_deg = dataset_camera_rotate_deg
    # Keep camera_rotate_deg as artifact/debug-video rotation.
    args.camera_rotate_deg = requested_camera_rotate_deg

    run_id = f"{_sanitize_token(args.repo_id)}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    artifact_run_dir = Path(args.episode_artifacts_root) / run_id
    artifact_run_dir.mkdir(parents=True, exist_ok=True)

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.write_collector_log_file:
        handlers.append(logging.FileHandler(artifact_run_dir / "collector.log", encoding="utf-8"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )
    logging.info(
        "Collector runtime: CPU-bound (MuJoCo simulation + ffmpeg encoding). "
        "GPU is used for policy train/eval, not this scripted data collector."
    )
    logging.info(
        "Video encoding mode: parallel_encoding=%s (recommended false to avoid fork-memory failures).",
        bool(args.parallel_video_encoding),
    )
    logging.info(
        "Collector parallel mode: workers=%d merge_shards=%s cleanup_shards=%s seed_stride=%d",
        int(args.num_collector_workers),
        bool(args.parallel_merge_shards),
        bool(args.cleanup_shard_datasets),
        int(args.parallel_worker_seed_stride),
    )
    logging.info(
        "Seed mode: base_seed=%d constant_per_episode=%s",
        int(args.seed),
        bool(args.constant_seed_per_episode),
    )
    if args.seed_list:
        logging.info(
            "Seed list mode: enabled file=%s entries=%d",
            str(args.seed_list_file),
            len(args.seed_list),
        )
    if forced_disable_balance_for_constant_seed:
        logging.warning(
            "Auto-disabled side-balance filtering because --constant-seed-per-episode=true."
        )
    logging.info(
        "Camera rotation convention: dataset_rotation=%d (fixed canonical) | artifact_video_rotation=%d.",
        int(dataset_camera_rotate_deg),
        int(requested_camera_rotate_deg),
    )
    logging.info(
        "Teacher action disturbance: enabled=%s | delay_range=[%d,%d] | noise_range=[%.4f,%.4f]",
        bool(args.teacher_action_disturbance),
        int(args.dr_action_delay_min),
        int(args.dr_action_delay_max),
        float(args.dr_action_noise_std_min),
        float(args.dr_action_noise_std_max),
    )
    logging.info(
        "Domain randomization profile: enabled=%s | physics(friction/mass)=true | lighting=%s | cube_color_jitter=%.4f | table_color_jitter=%.4f",
        bool(args.domain_rand),
        bool(args.dr_lighting),
        float(args.dr_color_jitter),
        float(args.dr_table_color_jitter),
    )
    if bool(args.teacher_action_disturbance):
        logging.warning(
            "Teacher action disturbance is enabled; this can increase trajectory jitter and lower demo quality."
        )
    logging.info(
        "Motion profile: trans_scale=%.4f rot_scale=%.4f alpha=%.2f "
        "trans_max_delta=%.3f rot_max_delta=%.3f trans_max_norm=%.2f rot_max_norm=%.2f "
        "slowdown_radius=%.3f trans_deadband=%.4f rot_deadband=%.4f orient_hold=%s",
        float(args.translation_action_scale),
        float(args.rotation_action_scale),
        float(args.motion_smoothing_alpha),
        float(args.motion_max_delta),
        float(args.motion_max_rot_delta),
        float(args.motion_max_norm),
        float(args.motion_max_rot_norm),
        float(args.motion_slowdown_radius_m),
        float(args.motion_deadband_m),
        float(args.motion_rot_deadband_rad),
        bool(args.maintain_eef_orientation),
    )
    logging.info(
        "Motion step size: step_size=%.4f m",
        float(args.motion_step_size_m),
    )
    logging.info(
        "Author temporal ensembling: enabled=%s | coeff=%.4f | horizon=%d",
        bool(args.author_temporal_ensemble),
        float(args.temporal_ensemble_coeff),
        int(args.temporal_ensemble_horizon),
    )
    if bool(args.author_temporal_ensemble):
        logging.warning(
            "Temporal ensembling request is ignored for this scripted collector to preserve grasp/place stability."
        )
    logging.info("Strict release check: enabled=%s", bool(args.strict_release_check))
    effective_bin_center_bounds = {
        "x_min": float(args.layout_bin_x_min),
        "x_max": float(args.layout_bin_x_max),
        "y_min": float(effective_bin_y_min),
        "y_max": float(effective_bin_y_max),
    }
    effective_cube_center_bounds = {
        "x_min": float(args.layout_cube_x_min),
        "x_max": float(args.layout_cube_x_max),
        "y_min": float(effective_cube_y_min),
        "y_max": float(effective_cube_y_max),
    }
    effective_bin_outer_bounds = _outer_footprint_bounds_from_center_bounds(
        effective_bin_center_bounds,
        DEFAULT_BIN_HALF_EXTENT_X_M,
        DEFAULT_BIN_HALF_EXTENT_Y_M,
    )
    effective_cube_outer_bounds = _outer_footprint_bounds_from_center_bounds(
        effective_cube_center_bounds,
        DEFAULT_CUBE_HALF_EXTENT_X_M,
        DEFAULT_CUBE_HALF_EXTENT_Y_M,
    )
    logging.info(
        "Layout bounds (effective center placement): bins x:[%.3f, %.3f] y:[%.3f, %.3f] | cubes x:[%.3f, %.3f] y:[%.3f, %.3f] | shared_y_offset=%.3f",
        effective_bin_center_bounds["x_min"],
        effective_bin_center_bounds["x_max"],
        effective_bin_center_bounds["y_min"],
        effective_bin_center_bounds["y_max"],
        effective_cube_center_bounds["x_min"],
        effective_cube_center_bounds["x_max"],
        effective_cube_center_bounds["y_min"],
        effective_cube_center_bounds["y_max"],
        float(args.layout_global_y_offset),
    )
    logging.info(
        "Layout bounds (implied outer footprint limit): bins x:[%.3f, %.3f] y:[%.3f, %.3f] | cubes x:[%.3f, %.3f] y:[%.3f, %.3f]",
        effective_bin_outer_bounds["x_min"],
        effective_bin_outer_bounds["x_max"],
        effective_bin_outer_bounds["y_min"],
        effective_bin_outer_bounds["y_max"],
        effective_cube_outer_bounds["x_min"],
        effective_cube_outer_bounds["x_max"],
        effective_cube_outer_bounds["y_min"],
        effective_cube_outer_bounds["y_max"],
    )
    relation_mode = str(getattr(args, "layout_robot_relation_mode", "table_y_axis"))
    logging.info(
        "Layout robot reference: mode=%s | interpretation='higher cube y = farther from robot' | min_gap=%.3f",
        relation_mode,
        float(args.layout_robot_relation_min_gap),
    )
    logging.info(
        "Layout post-settle validation: settle_steps=%d retries=%d",
        int(args.layout_rand_settle_steps),
        int(args.layout_post_settle_retries),
    )
    logging.info(
        "Layout scenario priors: wrong_bin_prob=%.2f",
        float(args.layout_wrong_bin_prob),
    )
    logging.info(
        "Layout curriculum mode: mode=%s | fixed_bins(red=[%.3f, %.3f], green=[%.3f, %.3f]) | grid=%dx%d jitter=%.4f stride(phase=%d,cube=%d)",
        str(args.layout_curriculum_mode),
        float(args.layout_curriculum_red_bin_x),
        float(args.layout_curriculum_red_bin_y),
        float(args.layout_curriculum_green_bin_x),
        float(args.layout_curriculum_green_bin_y),
        int(args.layout_curriculum_grid_x),
        int(args.layout_curriculum_grid_y),
        float(args.layout_curriculum_jitter),
        int(args.layout_curriculum_phase_stride),
        int(args.layout_curriculum_cube_stride),
    )
    logging.info(
        "Curriculum split filter: requested=%s modulus=%d train=%s val=%s test=%s",
        str(args.curriculum_split),
        int(args.curriculum_split_modulus),
        list(int(x) for x in args.curriculum_split_train_buckets),
        list(int(x) for x in args.curriculum_split_val_buckets),
        list(int(x) for x in args.curriculum_split_test_buckets),
    )
    logging.info(
        "Reach constraints: bins<=%.3fm cubes<=%.3fm source_cube<=%.3fm target_bin<=%.3fm (from reset EEF XY)",
        float(args.layout_max_bin_eef_dist),
        float(args.layout_max_cube_eef_dist),
        float(args.layout_max_source_cube_eef_dist),
        float(args.layout_max_target_bin_eef_dist),
    )
    ensure_libero_config_non_interactive()

    attempt_log_path = artifact_run_dir / "attempts.jsonl"
    summary_path = artifact_run_dir / "summary.json"
    if args.save_episode_mp4:
        (artifact_run_dir / "videos").mkdir(parents=True, exist_ok=True)
    (artifact_run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "repo_id": args.repo_id,
                "suite": args.suite,
                "run_id": run_id,
                "args": vars(args),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    logging.info("Collection artifacts directory: %s", artifact_run_dir)

    if args.task_mode == "balanced_random" and int(args.num_collector_workers) > 1:
        raise ValueError(
            "--task-mode balanced_random requires --num-collector-workers 1 for strict equal per-task counts."
        )

    if int(args.num_collector_workers) > 1:
        parent_argv_tokens = list(sys.argv[1:])
        handled = _run_parallel_collection_parent(
            args=args,
            parent_argv_tokens=parent_argv_tokens,
            artifact_run_dir=artifact_run_dir,
        )
        if handled:
            return

    dataset_root = Path(args.root).expanduser().resolve() / args.repo_id
    dataset_root_resolved = dataset_root.resolve()
    if dataset_root.exists() and args.repair_dataset_consistency and not args.overwrite and not args.analysis_only:
        try:
            report = _repair_dataset_orphan_rows(dataset_root)
            if int(report["repaired_rows"]) > 0:
                logging.warning(
                    "Dataset consistency repaired before run | expected_rows=%d actual_before=%d actual_after=%d trimmed_rows=%d removed_files=%d",
                    int(report["expected_rows"]),
                    int(report["actual_rows_before"]),
                    int(report["actual_rows_after"]),
                    int(report["repaired_rows"]),
                    int(report["removed_files"]),
                )
        except Exception as exc:
            logging.warning("Dataset consistency check/repair failed: %s", exc)

    if dataset_root.exists() and not args.analysis_only:
        if not args.overwrite:
            raise FileExistsError(
                f"Dataset path already exists: {dataset_root}. "
                "Use --overwrite true or choose a different --repo-id/--root."
            )
        shutil.rmtree(dataset_root)

    env_cfg = make_env_config(
        "libero",
        task=args.suite,
        camera_name="agentview_image,robot0_eye_in_hand_image",
        observation_width=args.observation_width,
        observation_height=args.observation_height,
        obs_type="pixels_agent_pos",
        robot=args.robot,
        init_states=args.init_states,
        control_mode="relative",
    )

    envs = None
    dataset = None
    saved_episodes = 0
    total_attempts = 0
    collector = UR5SortingCollector(args)
    try:
        envs = make_env(env_cfg, n_envs=1, use_async_envs=False, trust_remote_code=False)
        if args.suite not in envs:
            raise KeyError(f"Suite '{args.suite}' not found. Available: {list(envs.keys())}")

        suite_envs = envs[args.suite]
        for tid, vec_env in suite_envs.items():
            sub_envs = getattr(vec_env, "envs", None)
            if not isinstance(sub_envs, list | tuple):
                continue
            for sub_env in sub_envs:
                if hasattr(sub_env, "terminate_on_success"):
                    setattr(sub_env, "terminate_on_success", False)
                if hasattr(sub_env, "auto_reset_on_termination"):
                    setattr(sub_env, "auto_reset_on_termination", False)
            logging.debug(
                "Configured LIBERO wrapper for collector | task_id=%d terminate_on_success=%s auto_reset_on_termination=%s",
                int(tid),
                False,
                False,
            )
        logging.info(
            "Collector LIBERO wrapper mode: terminate_on_success=%s auto_reset_on_termination=%s",
            False,
            False,
        )
        task_ids = sorted(int(tid) for tid in suite_envs.keys())
        if len(task_ids) == 0:
            raise ValueError(f"Suite '{args.suite}' has no tasks.")
        logging.info("Available task ids for %s: %s", args.suite, task_ids)
        per_task_saved_counts: dict[int, int] = {int(tid): 0 for tid in task_ids}
        per_task_target: int | None = None
        if args.task_mode == "balanced_random":
            if int(args.num_collector_workers) != 1:
                raise ValueError(
                    "--task-mode balanced_random currently requires --num-collector-workers 1 "
                    "to guarantee exact equal per-task episode counts."
                )
            if int(args.num_episodes) % int(len(task_ids)) != 0:
                raise ValueError(
                    "--task-mode balanced_random requires --num-episodes to be divisible by "
                    f"the number of tasks ({len(task_ids)})."
                )
            per_task_target = int(args.num_episodes) // int(len(task_ids))
            logging.info(
                "Balanced random task scheduling enabled: target_per_task=%d over %d tasks.",
                int(per_task_target),
                int(len(task_ids)),
            )

        analysis_task_id = task_ids[0] if args.analysis_task_id is None else int(args.analysis_task_id)
        if analysis_task_id not in task_ids:
            raise ValueError(
                f"analysis task id {analysis_task_id} not available in suite task ids {task_ids}."
            )

        analysis_env = suite_envs[analysis_task_id]

        if args.log_randomization_stats:
            log_randomization_statistics(
                vec_env=analysis_env,
                seed=args.seed,
                n_resets=args.rand_stats_resets,
                collector=collector,
            )

        if args.verify_seed_behavior:
            verify_seed_behavior(vec_env=analysis_env, base_seed=args.seed, collector=collector)
        if args.verify_layout_coverage:
            verify_layout_coverage(
                vec_env=analysis_env,
                base_seed=args.seed,
                n_resets=args.coverage_resets,
                collector=collector,
            )

        if args.analysis_only:
            logging.info("Analysis-only mode complete. No dataset was collected.")
            return

        probe_env = suite_envs[task_ids[0]]
        probe_obs, _ = probe_env.reset(seed=args.seed)
        main_h, main_w = probe_obs["pixels"]["image"][0].shape[:2]
        wrist_h, wrist_w = probe_obs["pixels"]["image2"][0].shape[:2]

        if (main_h, main_w) != (args.observation_height, args.observation_width):
            logging.warning(
                "Requested image size %dx%d, env returned main camera %dx%d. "
                "Recording with environment-provided size.",
                args.observation_width,
                args.observation_height,
                main_w,
                main_h,
            )

        if (wrist_h, wrist_w) != (main_h, main_w):
            logging.info(
                "Camera resolutions differ: main=%dx%d wrist=%dx%d; storing each with explicit metadata.",
                main_w,
                main_h,
                wrist_w,
                wrist_h,
            )

        features = build_features(main_h=main_h, main_w=main_w, wrist_h=wrist_h, wrist_w=wrist_w)
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id,
            fps=args.fps,
            root=dataset_root,
            robot_type="ur5e_libero",
            features=features,
            use_videos=True,
            image_writer_processes=args.image_writer_processes,
            image_writer_threads=args.image_writer_threads,
            vcodec=args.vcodec,
        )
        logging.info("Dataset output directory: %s", dataset_root_resolved)

        rng = random.Random(args.seed)

        successful_rollouts = 0
        scenario_attempt_counts: collections.Counter[str] = collections.Counter()
        scenario_saved_counts: collections.Counter[str] = collections.Counter()
        curriculum_split_saved_counts: collections.Counter[str] = collections.Counter()
        source_side_saved_counts: collections.Counter[str] = collections.Counter()
        source_side_table_saved_counts: collections.Counter[str] = collections.Counter()
        side_balance_drops = 0
        curriculum_split_drops = 0
        nonzero_delay_attempts = 0
        nonzero_noise_attempts = 0

        while saved_episodes < args.num_episodes:
            if total_attempts >= args.max_total_attempts:
                raise RuntimeError(
                    f"Reached max total attempts ({args.max_total_attempts}) before collecting {args.num_episodes} episodes."
                )

            task_id = pick_task_id(
                args.task_mode,
                task_ids,
                saved_episodes,
                rng,
                args.fixed_task_id,
                per_task_saved_counts=per_task_saved_counts,
                per_task_target=per_task_target,
            )
            vec_env = suite_envs[task_id]

            episode_saved = False
            for local_try in range(args.max_attempts_per_episode):
                total_attempts += 1
                if args.seed_list:
                    if total_attempts > len(args.seed_list):
                        raise RuntimeError(
                            f"Seed list exhausted after {len(args.seed_list)} attempts before collecting {args.num_episodes} episodes."
                        )
                    seed = int(args.seed_list[total_attempts - 1])
                else:
                    seed = int(args.seed) if bool(args.constant_seed_per_episode) else int(args.seed + total_attempts)
                preferred_source_side: str | None = None
                if args.balance_source_sides:
                    left_saved = int(source_side_table_saved_counts.get("left", 0))
                    right_saved = int(source_side_table_saved_counts.get("right", 0))
                    preferred_source_side = "left" if left_saved <= right_saved else "right"
                result = collector.collect_episode(
                    vec_env=vec_env,
                    task_id=task_id,
                    seed=seed,
                    preferred_source_side=preferred_source_side,
                )
                if int(result.applied_delay_steps) > 0:
                    nonzero_delay_attempts += 1
                if float(result.applied_noise_std) > 1e-12:
                    nonzero_noise_attempts += 1
                scenario_name = str(result.layout_meta.get("scenario_name", "unknown"))
                scenario_attempt_counts[scenario_name] += 1
                saved_to_dataset = False
                saved_episode_index: int | None = None
                video_path: Path | None = None
                status = "retry"
                actual_curriculum_split = str(result.layout_meta.get("curriculum_split_label", "unspecified"))

                if not result.frames:
                    if str(result.reason).startswith("filtered_curriculum_split_"):
                        curriculum_split_drops += 1
                        logging.info(
                            "Skipping attempt for curriculum split (pre-rollout) | task_id=%d seed=%d requested=%s actual=%s signature=%s",
                            task_id,
                            seed,
                            str(args.curriculum_split),
                            actual_curriculum_split,
                            str(result.layout_meta.get("curriculum_cell_signature", "")),
                        )
                        if args.write_attempt_log_jsonl:
                            _append_jsonl(
                                attempt_log_path,
                                {
                                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                    "attempt_index": total_attempts,
                                    "episode_target_index": saved_episodes + 1,
                                    "task_id": task_id,
                                    "seed": seed,
                                    "local_try": local_try + 1,
                                    "saved_to_dataset": False,
                                    "saved_episode_index": None,
                                    "status": "skipped_curriculum_split_prerollout",
                                    "success": False,
                                    "reason": result.reason,
                                    "steps": int(result.steps),
                                    "num_frames": 0,
                                    "task_text": result.task_text,
                                    "layout_meta": result.layout_meta,
                                    "video_path": None,
                                },
                            )
                        continue
                    logging.warning(
                        "Attempt %d task_id=%d seed=%d produced no frames (%s).",
                        total_attempts,
                        task_id,
                        seed,
                        result.reason,
                    )
                    if args.write_attempt_log_jsonl:
                        _append_jsonl(
                            attempt_log_path,
                            {
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                "attempt_index": total_attempts,
                                "episode_target_index": saved_episodes + 1,
                                "task_id": task_id,
                                "seed": seed,
                                "local_try": local_try + 1,
                                "saved_to_dataset": False,
                                "saved_episode_index": None,
                                "status": "no_frames",
                                "success": False,
                                "reason": result.reason,
                                "steps": int(result.steps),
                                "num_frames": 0,
                                "task_text": result.task_text,
                                "layout_meta": result.layout_meta,
                                "video_path": None,
                            },
                        )
                    continue

                if args.curriculum_split != "all" and actual_curriculum_split != str(args.curriculum_split):
                    curriculum_split_drops += 1
                    logging.info(
                        "Dropping attempt for curriculum split | task_id=%d seed=%d requested=%s actual=%s signature=%s",
                        task_id,
                        seed,
                        str(args.curriculum_split),
                        actual_curriculum_split,
                        str(result.layout_meta.get("curriculum_cell_signature", "")),
                    )
                    if args.write_attempt_log_jsonl:
                        _append_jsonl(
                            attempt_log_path,
                            {
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                "attempt_index": total_attempts,
                                "episode_target_index": saved_episodes + 1,
                                "task_id": task_id,
                                "seed": seed,
                                "local_try": local_try + 1,
                                "saved_to_dataset": False,
                                "saved_episode_index": None,
                                "status": "dropped_curriculum_split",
                                "success": bool(result.success),
                                "reason": f"filtered_curriculum_split_{args.curriculum_split}",
                                "steps": int(result.steps),
                                "num_frames": len(result.frames),
                                "task_text": result.task_text,
                                "layout_meta": result.layout_meta,
                                "open_cmd": float(result.open_cmd),
                                "close_cmd": float(result.close_cmd),
                                "applied_delay_steps": int(result.applied_delay_steps),
                                "applied_noise_std": float(result.applied_noise_std),
                                "video_path": None,
                            },
                        )
                    continue

                if result.success:
                    source_side = str(result.layout_meta.get("source_side", "unknown"))
                    source_side_table = str(result.layout_meta.get("source_side_table", source_side))
                    if args.balance_source_sides and source_side_table in {"left", "right"}:
                        left_saved = int(source_side_table_saved_counts.get("left", 0))
                        right_saved = int(source_side_table_saved_counts.get("right", 0))
                        tol = max(0, int(args.balance_side_tolerance))
                        drop_for_balance = (
                            (source_side_table == "left" and left_saved > right_saved + tol)
                            or (source_side_table == "right" and right_saved > left_saved + tol)
                        )
                        if drop_for_balance:
                            side_balance_drops += 1
                            logging.info(
                                "Dropping successful attempt for side-balance | task_id=%d seed=%d table_side=%s counts(left=%d,right=%d)",
                                task_id,
                                seed,
                                source_side_table,
                                left_saved,
                                right_saved,
                            )
                            if args.write_attempt_log_jsonl:
                                _append_jsonl(
                                    attempt_log_path,
                                    {
                                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                        "attempt_index": total_attempts,
                                        "episode_target_index": saved_episodes + 1,
                                        "task_id": task_id,
                                        "seed": seed,
                                        "local_try": local_try + 1,
                                        "saved_to_dataset": False,
                                        "saved_episode_index": None,
                                        "status": "dropped_side_balance",
                                        "success": bool(result.success),
                                        "reason": "filtered_side_balance",
                                        "steps": int(result.steps),
                                        "num_frames": len(result.frames),
                                        "task_text": result.task_text,
                                        "layout_meta": result.layout_meta,
                                        "open_cmd": float(result.open_cmd),
                                        "close_cmd": float(result.close_cmd),
                                        "applied_delay_steps": int(result.applied_delay_steps),
                                        "applied_noise_std": float(result.applied_noise_std),
                                        "video_path": None,
                                    },
                                )
                            continue

                    for frame in result.frames:
                        dataset.add_frame(frame)
                    dataset.save_episode(parallel_encoding=bool(args.parallel_video_encoding))
                    saved_episodes += 1
                    per_task_saved_counts[int(task_id)] += 1
                    successful_rollouts += 1
                    episode_saved = True
                    saved_to_dataset = True
                    saved_episode_index = saved_episodes
                    status = "saved_success"
                    scenario_saved_counts[scenario_name] += 1
                    curriculum_split_saved_counts[actual_curriculum_split] += 1
                    source_side_saved_counts[source_side] += 1
                    source_side_table_saved_counts[source_side_table] += 1

                    if args.save_episode_mp4:
                        video_name = (
                            f"episode_{saved_episode_index:05d}_task{task_id:03d}_seed{seed}_success.mp4"
                        )
                        video_path = artifact_run_dir / "videos" / video_name
                        _write_episode_mp4(
                            frames=result.frames,
                            out_path=video_path,
                            fps=args.fps,
                            view=args.episode_video_view,
                            rotate_deg=int(args.camera_rotate_deg),
                        )
                    logging.info(
                        "Saved episode %d/%d | task_id=%d | seed=%d | steps=%d | open=%.1f close=%.1f | delay=%d noise=%.4f",
                        saved_episodes,
                        args.num_episodes,
                        task_id,
                        seed,
                        result.steps,
                        result.open_cmd,
                        result.close_cmd,
                        result.applied_delay_steps,
                        result.applied_noise_std,
                    )
                    if args.write_attempt_log_jsonl:
                        _append_jsonl(
                            attempt_log_path,
                            {
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                "attempt_index": total_attempts,
                                "episode_target_index": saved_episodes,
                                "task_id": task_id,
                                "seed": seed,
                                "local_try": local_try + 1,
                                "saved_to_dataset": saved_to_dataset,
                                "saved_episode_index": saved_episode_index,
                                "status": status,
                                "success": bool(result.success),
                                "reason": result.reason,
                                "steps": int(result.steps),
                                "num_frames": len(result.frames),
                                "task_text": result.task_text,
                                "layout_meta": result.layout_meta,
                                "open_cmd": float(result.open_cmd),
                                "close_cmd": float(result.close_cmd),
                                "applied_delay_steps": int(result.applied_delay_steps),
                                "applied_noise_std": float(result.applied_noise_std),
                                "video_path": str(video_path) if video_path is not None else None,
                            },
                        )
                    break

                if args.save_failed:
                    for frame in result.frames:
                        dataset.add_frame(frame)
                    dataset.save_episode(parallel_encoding=bool(args.parallel_video_encoding))
                    saved_episodes += 1
                    per_task_saved_counts[int(task_id)] += 1
                    episode_saved = True
                    saved_to_dataset = True
                    saved_episode_index = saved_episodes
                    status = "saved_failed"
                    scenario_saved_counts[scenario_name] += 1
                    curriculum_split_saved_counts[actual_curriculum_split] += 1

                    if args.save_episode_mp4:
                        video_name = (
                            f"episode_{saved_episode_index:05d}_task{task_id:03d}_seed{seed}_failed.mp4"
                        )
                        video_path = artifact_run_dir / "videos" / video_name
                        _write_episode_mp4(
                            frames=result.frames,
                            out_path=video_path,
                            fps=args.fps,
                            view=args.episode_video_view,
                            rotate_deg=int(args.camera_rotate_deg),
                        )
                    logging.warning(
                        "Saved failed episode %d/%d | task_id=%d | seed=%d | reason=%s | delay=%d noise=%.4f",
                        saved_episodes,
                        args.num_episodes,
                        task_id,
                        seed,
                        result.reason,
                        result.applied_delay_steps,
                        result.applied_noise_std,
                    )
                    if args.write_attempt_log_jsonl:
                        _append_jsonl(
                            attempt_log_path,
                            {
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                "attempt_index": total_attempts,
                                "episode_target_index": saved_episodes,
                                "task_id": task_id,
                                "seed": seed,
                                "local_try": local_try + 1,
                                "saved_to_dataset": saved_to_dataset,
                                "saved_episode_index": saved_episode_index,
                                "status": status,
                                "success": bool(result.success),
                                "reason": result.reason,
                                "steps": int(result.steps),
                                "num_frames": len(result.frames),
                                "task_text": result.task_text,
                                "layout_meta": result.layout_meta,
                                "open_cmd": float(result.open_cmd),
                                "close_cmd": float(result.close_cmd),
                                "applied_delay_steps": int(result.applied_delay_steps),
                                "applied_noise_std": float(result.applied_noise_std),
                                "video_path": str(video_path) if video_path is not None else None,
                            },
                        )
                    break

                if args.save_failed_attempt_mp4:
                    video_name = f"attempt_{total_attempts:06d}_task{task_id:03d}_seed{seed}_failed.mp4"
                    video_path = artifact_run_dir / "videos" / video_name
                    _write_episode_mp4(
                        frames=result.frames,
                        out_path=video_path,
                        fps=args.fps,
                        view=args.episode_video_view,
                        rotate_deg=int(args.camera_rotate_deg),
                    )

                logging.info(
                    "Retrying task_id=%d (try %d/%d) | seed=%d | reason=%s | delay=%d noise=%.4f",
                    task_id,
                    local_try + 1,
                    args.max_attempts_per_episode,
                    seed,
                    result.reason,
                    result.applied_delay_steps,
                    result.applied_noise_std,
                )
                if args.write_attempt_log_jsonl:
                    _append_jsonl(
                        attempt_log_path,
                        {
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "attempt_index": total_attempts,
                            "episode_target_index": saved_episodes + 1,
                            "task_id": task_id,
                            "seed": seed,
                            "local_try": local_try + 1,
                            "saved_to_dataset": False,
                            "saved_episode_index": None,
                            "status": status,
                            "success": bool(result.success),
                            "reason": result.reason,
                            "steps": int(result.steps),
                            "num_frames": len(result.frames),
                            "task_text": result.task_text,
                            "layout_meta": result.layout_meta,
                            "open_cmd": float(result.open_cmd),
                            "close_cmd": float(result.close_cmd),
                            "applied_delay_steps": int(result.applied_delay_steps),
                            "applied_noise_std": float(result.applied_noise_std),
                            "video_path": str(video_path) if video_path is not None else None,
                        },
                    )

            if not episode_saved:
                logging.warning(
                    "Failed to collect a successful episode for task_id=%d after %d attempts. Moving on.",
                    task_id,
                    args.max_attempts_per_episode,
                )

        if args.push_to_hub:
            dataset.push_to_hub()

        success_rate = successful_rollouts / max(total_attempts, 1)
        logging.info(
            "Collection done. Episodes=%d, attempts=%d, success_rate=%.3f, dataset=%s",
            saved_episodes,
            total_attempts,
            success_rate,
            str(dataset_root),
        )
        logging.info("Scenario attempts: %s", dict(sorted(scenario_attempt_counts.items())))
        logging.info("Scenario saved episodes: %s", dict(sorted(scenario_saved_counts.items())))
        logging.info("Curriculum split saved episodes: %s", dict(sorted(curriculum_split_saved_counts.items())))
        logging.info("Per-task saved episodes: %s", {int(k): int(v) for k, v in sorted(per_task_saved_counts.items())})
        logging.info("Source-side saved episodes: %s", dict(sorted(source_side_saved_counts.items())))
        logging.info("Source-side-table saved episodes: %s", dict(sorted(source_side_table_saved_counts.items())))
        logging.info("Side-balance filtered successes: %d", side_balance_drops)
        logging.info("Curriculum-split filtered attempts: %d", curriculum_split_drops)
        if args.task_mode == "balanced_random" and per_task_target is not None:
            bad = {int(k): int(v) for k, v in per_task_saved_counts.items() if int(v) != int(per_task_target)}
            if bad:
                raise RuntimeError(
                    "balanced_random task distribution mismatch. "
                    f"expected={int(per_task_target)} counts={per_task_saved_counts}"
                )
        language_stats = collector.language_filter_stats()
        logging.info("Language alignment stats: %s", language_stats)
        logging.info(
            "Teacher disturbance observed attempts: delay_nonzero=%d noise_nonzero=%d",
            nonzero_delay_attempts,
            nonzero_noise_attempts,
        )
        summary_path.write_text(
            json.dumps(
                {
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "repo_id": args.repo_id,
                    "suite": args.suite,
                    "episodes_saved": saved_episodes,
                    "attempts": total_attempts,
                    "successful_rollouts": successful_rollouts,
                    "success_rate": success_rate,
                    "dataset_root": str(dataset_root),
                    "artifacts_dir": str(artifact_run_dir),
                    "scenario_attempt_counts": dict(sorted(scenario_attempt_counts.items())),
                    "scenario_saved_counts": dict(sorted(scenario_saved_counts.items())),
                    "curriculum_split_saved_counts": dict(sorted(curriculum_split_saved_counts.items())),
                    "per_task_saved_counts": {str(k): int(v) for k, v in sorted(per_task_saved_counts.items())},
                    "per_task_target": None if per_task_target is None else int(per_task_target),
                    "source_side_saved_counts": dict(sorted(source_side_saved_counts.items())),
                    "source_side_table_saved_counts": dict(sorted(source_side_table_saved_counts.items())),
                    "side_balance_drops": int(side_balance_drops),
                    "curriculum_split_drops": int(curriculum_split_drops),
                    "language_alignment": language_stats,
                    "teacher_delay_nonzero_attempts": int(nonzero_delay_attempts),
                    "teacher_noise_nonzero_attempts": int(nonzero_noise_attempts),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    finally:
        if dataset is not None:
            dataset.stop_image_writer()
            dataset.finalize()
            info_path = dataset_root / "meta" / "info.json"
            try:
                if info_path.exists():
                    info = json.loads(info_path.read_text(encoding="utf-8"))
                    file_episodes = int(info.get("total_episodes", -1))
                    file_frames = int(info.get("total_frames", -1))
                    logging.info(
                        "Dataset finalized | root=%s | meta_episodes=%d meta_frames=%d",
                        dataset_root_resolved,
                        file_episodes,
                        file_frames,
                    )
                    if file_episodes != int(saved_episodes):
                        raise RuntimeError(
                            "Dataset episode count mismatch after finalize: "
                            f"saved_episodes={saved_episodes} meta_episodes={file_episodes}. "
                            f"Check dataset root path and collection logs at {artifact_run_dir}."
                        )
                else:
                    raise FileNotFoundError(
                        f"Missing dataset metadata file after finalize: {info_path}"
                    )
            except Exception as exc:
                logging.error("Dataset integrity check failed: %s", exc)
                raise
        if envs is not None:
            close_envs(envs)


if __name__ == "__main__":
    main()
