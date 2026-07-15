#!/usr/bin/env python3

"""Record streamlined UR5 cube-sorting datasets in standard LeRobot format.

This collector keeps the proven UR5 dataset contract from the existing sorting
collector, but removes the broad noise/disturbance surface and uses a simpler
scripted teacher:
- reach with open gripper
- close while beginning lift
- transfer while closed
- open while beginning retreat

It writes a standard LeRobot dataset with:
- observation.state        (8,)  = [eef_pos(3), eef_axis_angle(3), gripper_qpos(2)]
- observation.images.image (main camera video)
- observation.images.image2 (wrist camera video)
- action                   (7,)  = relative XYZ + rotvec + gripper
- task                     (string)

The output is a standard LeRobot dataset suitable for SmolVLA training. It does
not apply PI/OpenPI-specific action transforms or ALOHA adaptation.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.factory import make_env, make_env_config
from lerobot.envs.utils import close_envs
from lerobot.scripts.lerobot_record_ur5_cube_sorting import (
    ActionDisturbance,
    DEFAULT_BIN_HALF_EXTENT_X_M,
    DEFAULT_BIN_HALF_EXTENT_Y_M,
    DEFAULT_CUBE_HALF_EXTENT_X_M,
    DEFAULT_CUBE_HALF_EXTENT_Y_M,
    RolloutResult,
    UR5SortingCollector,
    _append_jsonl,
    _bounds_from_outer_footprint_rect,
    _read_tail_lines,
    _remove_cli_arg,
    _repair_dataset_orphan_rows,
    _split_episode_counts,
    _upsert_cli_arg,
    _write_episode_mp4,
    build_features,
    ensure_libero_config_non_interactive,
    get_libero_dummy_action,
    load_seed_list_file,
    parse_args as parse_full_collect_args,
    parse_bool,
    parse_int_csv,
    pick_task_id,
)
from lerobot.scripts.lerobot_randomize_tri_color_layout import XYBounds, sample_uniform_layout


DEFAULT_TRI_COLOR_WORKSPACE_CENTER_X_M = -0.11
DEFAULT_TRI_COLOR_WORKSPACE_CENTER_Y_M = -0.06
DEFAULT_TRI_COLOR_WORKSPACE_WIDTH_M = 0.54
DEFAULT_TRI_COLOR_WORKSPACE_HEIGHT_M = 0.50
COLLECTOR_MODULE = "lerobot.scripts.lerobot_record_ur5_cube_sorting_streamlined"
SOURCE_ZONE_NAMES = (
    "left_front",
    "center_front",
    "right_front",
    "left_middle",
    "center_middle",
    "right_middle",
    "left_back",
    "center_back",
    "right_back",
)


def _workspace_layout_bounds(
    *,
    center_x: float,
    center_y: float,
    width_m: float,
    height_m: float,
) -> dict[str, dict[str, float]]:
    return {
        "cube": _bounds_from_outer_footprint_rect(
            center_x,
            center_y,
            width_m,
            height_m,
            DEFAULT_CUBE_HALF_EXTENT_X_M,
            DEFAULT_CUBE_HALF_EXTENT_Y_M,
        ),
        "bin": _bounds_from_outer_footprint_rect(
            center_x,
            center_y,
            width_m,
            height_m,
            DEFAULT_BIN_HALF_EXTENT_X_M,
            DEFAULT_BIN_HALF_EXTENT_Y_M,
        ),
    }


def _float_or_default(value: float | None, default: float) -> float:
    if value is None:
        return float(default)
    return float(value)


def _parse_csv_tokens(value: str | None) -> tuple[str, ...]:
    text = "" if value is None else str(value).strip()
    if not text:
        return tuple()
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _json_xy_dict(points: dict[str, np.ndarray]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for name, value in sorted(points.items()):
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        out[str(name)] = [float(arr[0]), float(arr[1])]
    return out


def _source_distance_bucket(distance_m: float | None) -> str:
    if distance_m is None:
        return "unknown"
    d = float(distance_m)
    if d < 0.12:
        return "lt_0.12"
    if d < 0.25:
        return "0.12_0.25"
    if d < 0.35:
        return "0.25_0.35"
    return "gte_0.35"


def _source_zone_name_from_xy(xy: np.ndarray, bounds: dict[str, float]) -> str:
    p = np.asarray(xy, dtype=np.float64).reshape(-1)
    x_min = float(bounds["x_min"])
    x_max = float(bounds["x_max"])
    y_min = float(bounds["y_min"])
    y_max = float(bounds["y_max"])
    x1 = x_min + (x_max - x_min) / 3.0
    x2 = x_min + 2.0 * (x_max - x_min) / 3.0
    y1 = y_min + (y_max - y_min) / 3.0
    y2 = y_min + 2.0 * (y_max - y_min) / 3.0
    x_name = "left" if float(p[0]) < x1 else "right" if float(p[0]) > x2 else "center"
    y_name = "front" if float(p[1]) < y1 else "back" if float(p[1]) > y2 else "middle"
    return f"{x_name}_{y_name}"


def _layout_scenario_names_for_args(args: argparse.Namespace) -> list[str]:
    collector = SmolVLAUR5SortingCollector(args)
    available = [str(s["name"]) for s in collector._layout_scenarios()]
    requested = tuple(str(x) for x in getattr(args, "layout_scenario_names", tuple()) or tuple())
    available_set = set(available)
    if requested:
        missing = [name for name in requested if name not in available_set]
        if missing:
            raise ValueError(
                "Unknown --layout-scenario-names entries: "
                f"{missing}. Available scenarios: {available}"
            )
        return list(requested)

    preset = str(getattr(args, "layout_scenario_preset", "uniform_table")).strip().lower()
    if preset == "all":
        return available
    if preset == "uniform_table":
        if "uniform_table_source_zone" not in available_set:
            raise ValueError("Uniform-table preset requires the uniform_table_source_zone scenario.")
        return ["uniform_table_source_zone"]
    if preset == "base_only":
        return [
            name
            for name in available
            if not name.startswith("hard_") and name != "uniform_table_source_zone"
        ]
    if preset == "hard_repair":
        hard = [name for name in available if name.startswith("hard_")]
        if not hard:
            raise ValueError("--layout-scenario-preset hard_repair requires --layout-hard-scenarios true.")
        return hard
    raise ValueError(f"Unsupported --layout-scenario-preset: {preset}")


def _layout_source_zone_names_for_args(args: argparse.Namespace) -> list[str]:
    requested = tuple(str(x) for x in getattr(args, "layout_source_zone_names", tuple()) or tuple())
    if not requested:
        return list(SOURCE_ZONE_NAMES)
    available_set = set(SOURCE_ZONE_NAMES)
    missing = [name for name in requested if name not in available_set]
    if missing:
        raise ValueError(
            "Unknown --layout-source-zone-names entries: "
            f"{missing}. Available source zones: {list(SOURCE_ZONE_NAMES)}"
        )
    return list(requested)


def _select_balanced_layout_scenario(
    *,
    scenario_names: list[str],
    per_task_scenario_saved_counts: collections.Counter[tuple[int, str]],
    task_id: int,
    saved_episodes: int,
) -> str:
    if not scenario_names:
        raise ValueError("At least one layout scenario is required.")
    counts = {
        name: int(per_task_scenario_saved_counts.get((int(task_id), str(name)), 0))
        for name in scenario_names
    }
    min_count = min(counts.values())
    candidates = [name for name in scenario_names if counts[name] == min_count]
    idx = int(saved_episodes) % len(candidates)
    return str(candidates[idx])


def _select_balanced_source_zone(
    *,
    source_zone_names: list[str],
    per_task_source_zone_saved_counts: collections.Counter[tuple[int, str]],
    task_id: int,
    saved_episodes: int,
) -> str:
    if not source_zone_names:
        raise ValueError("At least one source zone is required.")
    counts = {
        name: int(per_task_source_zone_saved_counts.get((int(task_id), str(name)), 0))
        for name in source_zone_names
    }
    min_count = min(counts.values())
    candidates = [name for name in source_zone_names if counts[name] == min_count]
    idx = int(saved_episodes) % len(candidates)
    return str(candidates[idx])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SmolVLA-oriented UR5 tri-color sorting collection.")

    parser.add_argument("--repo-id", default="local/tri_color_cube_sorting_smolvla")
    parser.add_argument("--root", default="outputs/lerobot_datasets")
    parser.add_argument("--overwrite", default="false")
    parser.add_argument("--suite", default="tri_color_cube_sorting")

    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--num-collector-workers", type=int, default=1)
    parser.add_argument("--parallel-worker-seed-stride", type=int, default=1000000)
    parser.add_argument("--parallel-merge-shards", default="true")
    parser.add_argument("--cleanup-shard-datasets", default="true")
    parser.add_argument("--max-attempts-per-episode", type=int, default=6)
    parser.add_argument("--max-total-attempts", type=int, default=10000)
    parser.add_argument("--max-steps-per-episode", type=int, default=360)
    parser.add_argument("--max-motion-steps", type=int, default=130)
    parser.add_argument("--attempt-timeout-s", type=float, default=180.0)

    parser.add_argument("--task-mode", choices=["random", "balanced_random", "cycle", "fixed"], default="random")
    parser.add_argument("--fixed-task-id", type=int, default=None)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seed-list-file", type=str, default=None)
    parser.add_argument("--constant-seed-per-episode", default="false")
    parser.add_argument("--robot", default="UR5e")
    parser.add_argument("--init-states", default="false")
    parser.add_argument("--workspace-center-x", type=float, default=DEFAULT_TRI_COLOR_WORKSPACE_CENTER_X_M)
    parser.add_argument("--workspace-center-y", type=float, default=DEFAULT_TRI_COLOR_WORKSPACE_CENTER_Y_M)
    parser.add_argument("--workspace-width-m", type=float, default=DEFAULT_TRI_COLOR_WORKSPACE_WIDTH_M)
    parser.add_argument("--workspace-height-m", type=float, default=DEFAULT_TRI_COLOR_WORKSPACE_HEIGHT_M)

    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--observation-width", type=int, default=256)
    parser.add_argument("--observation-height", type=int, default=256)

    parser.add_argument("--open-gripper-cmd", type=float, default=-1.0)
    parser.add_argument("--close-gripper-cmd", type=float, default=1.0)
    parser.add_argument("--translation-action-scale", type=float, default=0.0160)
    parser.add_argument("--rotation-action-scale", type=float, default=0.20)
    parser.add_argument("--motion-step-size-m", type=float, default=0.014)
    parser.add_argument("--cartesian-tolerance", type=float, default=0.0120)

    parser.add_argument("--pick-hover-z-offset", type=float, default=0.10)
    parser.add_argument("--pick-grasp-z-offset", type=float, default=0.012)
    parser.add_argument("--pick-close-lift-z-offset", type=float, default=0.04)
    parser.add_argument("--pick-lift-z-offset", type=float, default=0.15)
    parser.add_argument("--grasp-retry-count", type=int, default=2)
    parser.add_argument("--grasp-retry-depth-step", type=float, default=0.0025)
    parser.add_argument("--start-open-steps", type=int, default=2)
    parser.add_argument("--place-pre-release-z-offset", type=float, default=0.06)
    parser.add_argument("--place-final-z-offset", type=float, default=0.012)
    parser.add_argument("--place-settle-close-steps", type=int, default=4)
    parser.add_argument("--pre-release-open-steps", type=int, default=0)
    parser.add_argument("--place-retreat-z-offset", type=float, default=0.12)
    parser.add_argument(
        "--post-release-open-steps",
        type=int,
        default=10,
        help="Number of open-gripper frames after release. At 10 FPS, 10 steps is 1 second.",
    )
    parser.add_argument("--open-steps-retry", type=int, default=10)
    parser.add_argument("--post-place-open-steps", type=int, default=0)
    parser.add_argument("--place-drop-retry-z-offset", type=float, default=0.020)
    parser.add_argument("--min-cube-lift-for-grasp", type=float, default=0.016)

    parser.add_argument("--layout-rand", default="true")
    parser.add_argument(
        "--layout-randomization-mode",
        choices=["uniform", "scenario"],
        default="uniform",
        help=(
            "uniform samples every object center continuously over the full legal rectangle and rejects only "
            "geometrically invalid complete layouts; scenario enables the legacy zone/edge/corner generator."
        ),
    )
    parser.add_argument(
        "--layout-uniform-max-candidates",
        type=int,
        default=5000,
        help="Maximum complete-layout candidates considered per continuous-uniform sample.",
    )
    parser.add_argument("--layout-curriculum-mode", choices=["none", "cubes_sweep"], default="none")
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
    parser.add_argument("--curriculum-split", choices=["all", "train", "val", "test"], default="all")
    parser.add_argument("--curriculum-split-modulus", type=int, default=5)
    parser.add_argument("--curriculum-split-train-buckets", default="0,1,2")
    parser.add_argument("--curriculum-split-val-buckets", default="3")
    parser.add_argument("--curriculum-split-test-buckets", default="4")

    parser.add_argument("--layout-scenario-policy", choices=["balanced_cycle", "seed_cycle", "random"], default="random")
    parser.add_argument(
        "--layout-scenario-preset",
        choices=["uniform_table", "base_only", "hard_repair", "all"],
        default="uniform_table",
        help="Default empty scenario set. uniform_table/base_only exclude hard edge-only scenarios; all includes them.",
    )
    parser.add_argument(
        "--layout-scenario-names",
        default="",
        help="Optional comma-separated scenario names to target. Empty uses --layout-scenario-preset.",
    )
    parser.add_argument("--layout-hard-scenarios", default="false")
    parser.add_argument("--layout-source-zone-policy", choices=["balanced_cycle", "seed_cycle", "random", "none"], default="none")
    parser.add_argument(
        "--layout-source-zone-names",
        default="",
        help="Optional comma-separated source cube zones from the 3x3 table grid. Empty means all zones.",
    )
    parser.add_argument("--layout-source-zone-retries", type=int, default=80)
    parser.add_argument("--layout-edge-band-ratio", type=float, default=0.10)
    parser.add_argument("--layout-edge-jitter", type=float, default=0.006)
    parser.add_argument("--layout-far-source-min-dist", type=float, default=0.35)
    parser.add_argument("--layout-mode-policy", choices=["seed_cycle", "random"], default="seed_cycle")
    parser.add_argument("--layout-mirror-mode", choices=["seed_toggle", "random", "none"], default="none")
    parser.add_argument("--layout-wrong-bin-prob", type=float, default=0.25)
    parser.add_argument("--layout-rand-settle-steps", type=int, default=6)
    parser.add_argument("--layout-post-settle-retries", type=int, default=8)
    parser.add_argument("--layout-sample-tries", type=int, default=1200)
    parser.add_argument("--layout-side-margin", type=float, default=0.03)
    parser.add_argument("--layout-global-y-offset", type=float, default=0.0)
    parser.add_argument("--balance-source-sides", default="false")
    parser.add_argument("--balance-side-tolerance", type=int, default=2)
    parser.add_argument("--layout-bin-x-min", type=float, default=None)
    parser.add_argument("--layout-bin-x-max", type=float, default=None)
    parser.add_argument("--layout-bin-y-min", type=float, default=None)
    parser.add_argument("--layout-bin-y-max", type=float, default=None)
    parser.add_argument("--layout-cube-x-min", type=float, default=None)
    parser.add_argument("--layout-cube-x-max", type=float, default=None)
    parser.add_argument("--layout-cube-y-min", type=float, default=None)
    parser.add_argument("--layout-cube-y-max", type=float, default=None)
    parser.add_argument("--layout-min-bin-dist", type=float, default=0.18)
    parser.add_argument("--layout-min-cube-dist", type=float, default=0.095)
    parser.add_argument("--layout-min-cube-bin-dist", type=float, default=0.12)
    parser.add_argument("--layout-max-bin-eef-dist", type=float, default=0.62)
    parser.add_argument("--layout-max-cube-eef-dist", type=float, default=0.62)
    parser.add_argument("--layout-max-source-cube-eef-dist", type=float, default=0.62)
    parser.add_argument("--layout-max-target-bin-eef-dist", type=float, default=0.62)

    parser.add_argument("--save-failed", default="false")
    parser.add_argument("--repair-dataset-consistency", default="true")
    parser.add_argument("--push-to-hub", default="false")
    parser.add_argument("--episode-artifacts-root", default="outputs/tri_color_collection_artifacts")
    parser.add_argument("--save-episode-mp4", default="true")
    parser.add_argument("--save-failed-attempt-mp4", default="false")
    parser.add_argument("--episode-video-view", choices=["side_by_side", "main", "wrist"], default="side_by_side")
    parser.add_argument("--camera-rotate-deg", type=int, choices=[0, 90, 180, 270], default=0)
    parser.add_argument(
        "--domain-rand",
        default="false",
        help="Randomize supported MuJoCo physics parameters for each episode.",
    )
    parser.add_argument("--dr-lighting", default="false")
    parser.add_argument("--dr-color-jitter", type=float, default=0.0)
    parser.add_argument("--dr-table-color-jitter", type=float, default=0.0)
    parser.add_argument("--write-attempt-log-jsonl", default="true")
    parser.add_argument("--write-collector-log-file", default="true")

    return parser.parse_args()


def build_internal_args(cli_args: argparse.Namespace) -> argparse.Namespace:
    argv_backup = list(sys.argv)
    try:
        sys.argv = ["lerobot_record_ur5_cube_sorting.py"]
        args = parse_full_collect_args()
    finally:
        sys.argv = argv_backup

    args.repo_id = str(cli_args.repo_id)
    args.dataset_target = "smolvla"
    args.dataset_contract = "lerobot_smolvla_ur5_relative_action_v1"
    args.root = str(cli_args.root)
    args.overwrite = parse_bool(cli_args.overwrite)
    args.suite = str(cli_args.suite)

    args.num_episodes = int(cli_args.num_episodes)
    args.num_collector_workers = int(cli_args.num_collector_workers)
    args.parallel_worker_seed_stride = int(cli_args.parallel_worker_seed_stride)
    args.parallel_merge_shards = parse_bool(cli_args.parallel_merge_shards)
    args.cleanup_shard_datasets = parse_bool(cli_args.cleanup_shard_datasets)
    args.max_attempts_per_episode = int(cli_args.max_attempts_per_episode)
    args.max_total_attempts = int(cli_args.max_total_attempts)
    args.max_steps_per_episode = int(cli_args.max_steps_per_episode)
    args.max_motion_steps = int(cli_args.max_motion_steps)
    args.attempt_timeout_s = float(cli_args.attempt_timeout_s)

    args.task_mode = str(cli_args.task_mode)
    args.fixed_task_id = None if cli_args.fixed_task_id is None else int(cli_args.fixed_task_id)

    args.seed = int(cli_args.seed)
    args.seed_list_file = cli_args.seed_list_file
    args.seed_list = load_seed_list_file(cli_args.seed_list_file)
    args.constant_seed_per_episode = parse_bool(cli_args.constant_seed_per_episode)
    args.robot = str(cli_args.robot)
    args.init_states = parse_bool(cli_args.init_states)
    args.workspace_center_x = float(cli_args.workspace_center_x)
    args.workspace_center_y = float(cli_args.workspace_center_y)
    args.workspace_width_m = float(cli_args.workspace_width_m)
    args.workspace_height_m = float(cli_args.workspace_height_m)

    args.fps = int(cli_args.fps)
    args.observation_width = int(cli_args.observation_width)
    args.observation_height = int(cli_args.observation_height)

    args.open_gripper_cmd = float(cli_args.open_gripper_cmd)
    args.close_gripper_cmd = float(cli_args.close_gripper_cmd)
    args.auto_swap_gripper = False
    args.translation_action_scale = float(cli_args.translation_action_scale)
    args.rotation_action_scale = float(cli_args.rotation_action_scale)
    args.motion_step_size_m = float(cli_args.motion_step_size_m)
    args.cartesian_tolerance = float(cli_args.cartesian_tolerance)
    args.pick_hover_z_offset = float(cli_args.pick_hover_z_offset)
    args.pick_grasp_z_offset = float(cli_args.pick_grasp_z_offset)
    args.pick_close_lift_z_offset = float(cli_args.pick_close_lift_z_offset)
    args.pick_lift_z_offset = float(cli_args.pick_lift_z_offset)
    args.grasp_retry_count = int(cli_args.grasp_retry_count)
    args.grasp_retry_depth_step = float(cli_args.grasp_retry_depth_step)
    args.pre_open_steps = int(cli_args.start_open_steps)
    args.place_pre_release_z_offset = float(cli_args.place_pre_release_z_offset)
    args.place_final_z_offset = float(cli_args.place_final_z_offset)
    args.place_settle_close_steps = int(cli_args.place_settle_close_steps)
    args.pre_release_open_steps = int(cli_args.pre_release_open_steps)
    args.place_retreat_z_offset = float(cli_args.place_retreat_z_offset)
    args.open_steps_after_place = int(cli_args.post_release_open_steps)
    args.place_drop_z_offset = float(cli_args.place_pre_release_z_offset)
    args.place_drop_retry_z_offset = float(cli_args.place_drop_retry_z_offset)
    args.min_cube_lift_for_grasp = float(cli_args.min_cube_lift_for_grasp)
    args.close_steps = 0
    args.open_steps_retry = int(cli_args.open_steps_retry)
    args.post_place_open_steps = int(cli_args.post_place_open_steps)
    args.grasp_retry_extra_close_steps = 0

    args.layout_rand = parse_bool(cli_args.layout_rand)
    args.layout_randomization_mode = str(cli_args.layout_randomization_mode)
    args.layout_uniform_max_candidates = int(cli_args.layout_uniform_max_candidates)
    args.layout_curriculum_mode = str(cli_args.layout_curriculum_mode)
    args.layout_curriculum_red_bin_x = float(cli_args.layout_curriculum_red_bin_x)
    args.layout_curriculum_red_bin_y = float(cli_args.layout_curriculum_red_bin_y)
    args.layout_curriculum_green_bin_x = float(cli_args.layout_curriculum_green_bin_x)
    args.layout_curriculum_green_bin_y = float(cli_args.layout_curriculum_green_bin_y)
    args.layout_curriculum_grid_x = int(cli_args.layout_curriculum_grid_x)
    args.layout_curriculum_grid_y = int(cli_args.layout_curriculum_grid_y)
    args.layout_curriculum_jitter = float(cli_args.layout_curriculum_jitter)
    args.layout_curriculum_phase_stride = int(cli_args.layout_curriculum_phase_stride)
    args.layout_curriculum_cube_stride = int(cli_args.layout_curriculum_cube_stride)
    args.layout_curriculum_phase_tries = int(cli_args.layout_curriculum_phase_tries)
    args.curriculum_split = str(cli_args.curriculum_split)
    args.curriculum_split_modulus = int(cli_args.curriculum_split_modulus)
    args.curriculum_split_train_buckets = parse_int_csv(cli_args.curriculum_split_train_buckets)
    args.curriculum_split_val_buckets = parse_int_csv(cli_args.curriculum_split_val_buckets)
    args.curriculum_split_test_buckets = parse_int_csv(cli_args.curriculum_split_test_buckets)

    args.layout_scenario_policy = str(cli_args.layout_scenario_policy)
    args.layout_scenario_preset = str(cli_args.layout_scenario_preset)
    args.layout_scenario_names = _parse_csv_tokens(cli_args.layout_scenario_names)
    args.layout_hard_scenarios = parse_bool(cli_args.layout_hard_scenarios)
    args.layout_source_zone_policy = str(cli_args.layout_source_zone_policy)
    args.layout_source_zone_names = _parse_csv_tokens(cli_args.layout_source_zone_names)
    args.layout_source_zone_retries = int(cli_args.layout_source_zone_retries)
    args.layout_edge_band_ratio = float(cli_args.layout_edge_band_ratio)
    args.layout_edge_jitter = float(cli_args.layout_edge_jitter)
    args.layout_far_source_min_dist = float(cli_args.layout_far_source_min_dist)
    args.layout_mode_policy = str(cli_args.layout_mode_policy)
    if args.layout_scenario_policy in {"balanced_cycle", "seed_cycle"}:
        args.layout_mode_policy = "seed_cycle"
    elif args.layout_scenario_policy == "random":
        args.layout_mode_policy = "random"
    args.layout_mirror_mode = str(cli_args.layout_mirror_mode)
    args.layout_wrong_bin_prob = float(cli_args.layout_wrong_bin_prob)
    args.layout_rand_settle_steps = int(cli_args.layout_rand_settle_steps)
    args.layout_post_settle_retries = int(cli_args.layout_post_settle_retries)
    args.layout_sample_tries = int(cli_args.layout_sample_tries)
    args.layout_side_margin = float(cli_args.layout_side_margin)
    args.layout_global_y_offset = float(cli_args.layout_global_y_offset)
    args.balance_source_sides = parse_bool(cli_args.balance_source_sides)
    args.balance_side_tolerance = int(cli_args.balance_side_tolerance)
    workspace_bounds = _workspace_layout_bounds(
        center_x=args.workspace_center_x,
        center_y=args.workspace_center_y,
        width_m=args.workspace_width_m,
        height_m=args.workspace_height_m,
    )
    args.layout_bin_x_min = _float_or_default(cli_args.layout_bin_x_min, workspace_bounds["bin"]["x_min"])
    args.layout_bin_x_max = _float_or_default(cli_args.layout_bin_x_max, workspace_bounds["bin"]["x_max"])
    args.layout_bin_y_min = _float_or_default(cli_args.layout_bin_y_min, workspace_bounds["bin"]["y_min"])
    args.layout_bin_y_max = _float_or_default(cli_args.layout_bin_y_max, workspace_bounds["bin"]["y_max"])
    args.layout_cube_x_min = _float_or_default(cli_args.layout_cube_x_min, workspace_bounds["cube"]["x_min"])
    args.layout_cube_x_max = _float_or_default(cli_args.layout_cube_x_max, workspace_bounds["cube"]["x_max"])
    args.layout_cube_y_min = _float_or_default(cli_args.layout_cube_y_min, workspace_bounds["cube"]["y_min"])
    args.layout_cube_y_max = _float_or_default(cli_args.layout_cube_y_max, workspace_bounds["cube"]["y_max"])
    args.layout_min_bin_dist = float(cli_args.layout_min_bin_dist)
    args.layout_min_cube_dist = float(cli_args.layout_min_cube_dist)
    args.layout_min_cube_bin_dist = float(cli_args.layout_min_cube_bin_dist)
    args.layout_max_bin_eef_dist = float(cli_args.layout_max_bin_eef_dist)
    args.layout_max_cube_eef_dist = float(cli_args.layout_max_cube_eef_dist)
    args.layout_max_source_cube_eef_dist = float(cli_args.layout_max_source_cube_eef_dist)
    args.layout_max_target_bin_eef_dist = float(cli_args.layout_max_target_bin_eef_dist)

    if args.constant_seed_per_episode and args.balance_source_sides:
        args.balance_source_sides = False

    args.save_failed = parse_bool(cli_args.save_failed)
    args.repair_dataset_consistency = parse_bool(cli_args.repair_dataset_consistency)
    args.push_to_hub = parse_bool(cli_args.push_to_hub)
    args.episode_artifacts_root = str(cli_args.episode_artifacts_root)
    args.save_episode_mp4 = parse_bool(cli_args.save_episode_mp4)
    args.save_failed_attempt_mp4 = parse_bool(cli_args.save_failed_attempt_mp4)
    args.episode_video_view = str(cli_args.episode_video_view)
    args.camera_rotate_deg = int(cli_args.camera_rotate_deg)
    args.domain_rand = parse_bool(cli_args.domain_rand)
    args.dr_lighting = parse_bool(cli_args.dr_lighting)
    args.dr_color_jitter = float(cli_args.dr_color_jitter)
    args.dr_table_color_jitter = float(cli_args.dr_table_color_jitter)
    args.write_attempt_log_jsonl = parse_bool(cli_args.write_attempt_log_jsonl)
    args.write_collector_log_file = parse_bool(cli_args.write_collector_log_file)

    # Keep the dataset contract aligned with LeRobot LIBERO processing.
    args.dataset_camera_rotate_deg = 180
    args.maintain_eef_orientation = True
    args.motion_smoothing_alpha = 0.12
    args.motion_max_delta = 0.24
    args.motion_max_rot_delta = 0.24
    args.motion_max_norm = 0.80
    args.motion_max_rot_norm = 0.35
    args.motion_slowdown_radius_m = 0.10
    args.motion_deadband_m = 0.0015
    args.motion_rot_deadband_rad = 0.0030
    args.author_temporal_ensemble = False
    args.temporal_ensemble_coeff = 0.01
    args.temporal_ensemble_horizon = 8
    args.place_hover_z_offset = max(float(args.place_retreat_z_offset), 0.12)
    args.pick_hover_z_offset = float(args.pick_hover_z_offset)

    args.parallel_video_encoding = False
    args.image_writer_processes = 0
    args.image_writer_threads = 4
    args.vcodec = "h264"

    args.log_randomization_stats = False
    args.rand_stats_resets = 50
    args.verify_seed_behavior = False
    args.seed_repro_tolerance = 0.005
    args.verify_layout_coverage = False
    args.coverage_resets = 60
    args.analysis_only = False

    args.teacher_action_disturbance = False

    return args


class SmolVLAUR5SortingCollector(UR5SortingCollector):
    """Simplified scripted-teacher collector tuned for SmolVLA fine-tuning datasets."""

    def _layout_scenarios(self) -> list[dict[str, str]]:
        scenarios = [
            {
                "name": "uniform_table_source_zone",
                "bin_mode": "uniform_table",
                "cube_mode": "source_zone_uniform",
            }
        ] + list(super()._layout_scenarios())
        if str(getattr(self.args, "suite", "")) == "tri_color_cube_sorting":
            scenarios = [s for s in scenarios if str(s.get("cube_mode", "")) != "pair_clusters"]
        if not bool(getattr(self.args, "layout_hard_scenarios", True)):
            return scenarios

        scenarios.extend(
            [
                {
                    "name": "hard_edge_lr_extreme_scatter",
                    "bin_mode": "edge_lr_extreme",
                    "cube_mode": "edge_heavy_scatter",
                },
                {
                    "name": "hard_diagonal_corner_scatter",
                    "bin_mode": "diagonal_corners_extreme",
                    "cube_mode": "corner_edge_scatter",
                },
                {
                    "name": "hard_front_back_source_front",
                    "bin_mode": "front_back_extreme",
                    "cube_mode": "source_front_edge",
                },
                {
                    "name": "hard_front_back_source_back",
                    "bin_mode": "front_back_extreme",
                    "cube_mode": "source_back_edge",
                },
                {
                    "name": "hard_left_edge_cluster",
                    "bin_mode": "left_cluster_extreme",
                    "cube_mode": "left_edge_cluster",
                },
                {
                    "name": "hard_right_edge_cluster",
                    "bin_mode": "right_cluster_extreme",
                    "cube_mode": "right_edge_cluster",
                },
                {
                    "name": "hard_corner_source_near_left",
                    "bin_mode": "middle_side_by_side",
                    "cube_mode": "source_corner_left_front",
                },
                {
                    "name": "hard_corner_source_near_right",
                    "bin_mode": "middle_side_by_side",
                    "cube_mode": "source_corner_right_front",
                },
                {
                    "name": "hard_corner_source_back_left",
                    "bin_mode": "middle_side_by_side",
                    "cube_mode": "source_corner_left_back",
                },
                {
                    "name": "hard_corner_source_back_right",
                    "bin_mode": "middle_side_by_side",
                    "cube_mode": "source_corner_right_back",
                },
                {
                    "name": "hard_far_source_edge",
                    "bin_mode": "middle_side_by_side",
                    "cube_mode": "source_far_edge",
                },
            ]
        )
        return scenarios

    def _scenario_order(
        self, scenarios: list[dict[str, str]], rng: np.random.Generator, seed_hint: int | None
    ) -> list[int]:
        forced = str(getattr(self.args, "_forced_layout_scenario_name", "") or "").strip()
        if forced:
            for idx, scenario in enumerate(scenarios):
                if str(scenario.get("name", "")) == forced:
                    return [int(idx)]
            raise RuntimeError(f"Requested layout scenario is not registered: {forced}")
        return super()._scenario_order(scenarios=scenarios, rng=rng, seed_hint=seed_hint)

    def _should_mirror_layout(self, rng: np.random.Generator, seed_hint: int | None) -> bool:
        forced = str(getattr(self.args, "_forced_layout_scenario_name", "") or "").strip()
        if forced.startswith("hard_") or forced == "uniform_table_source_zone":
            return False
        return super()._should_mirror_layout(rng=rng, seed_hint=seed_hint)

    def _edge_band_widths(self) -> tuple[float, float]:
        cx_min, cx_max, cy_min, cy_max = self._effective_cube_bounds()
        ratio = float(np.clip(getattr(self.args, "layout_edge_band_ratio", 0.10), 0.02, 0.40))
        band_x = max(float(getattr(self.args, "layout_edge_jitter", 0.006)) * 2.0, (cx_max - cx_min) * ratio)
        band_y = max(float(getattr(self.args, "layout_edge_jitter", 0.006)) * 2.0, (cy_max - cy_min) * ratio)
        return float(band_x), float(band_y)

    def _source_zone_bounds(self, zone_name: str) -> tuple[float, float, float, float]:
        x_min, x_max, y_min, y_max = self._effective_cube_bounds()
        x_edges = np.linspace(float(x_min), float(x_max), num=4, dtype=np.float64)
        y_edges = np.linspace(float(y_min), float(y_max), num=4, dtype=np.float64)
        zone = str(zone_name).strip().lower()
        x_idx_by_name = {"left": 0, "center": 1, "right": 2}
        y_idx_by_name = {"front": 0, "middle": 1, "back": 2}
        try:
            x_part, y_part = zone.split("_", 1)
            x_idx = x_idx_by_name[x_part]
            y_idx = y_idx_by_name[y_part]
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f"Unknown source table zone: {zone_name}") from exc
        return (
            float(x_edges[x_idx]),
            float(x_edges[x_idx + 1]),
            float(y_edges[y_idx]),
            float(y_edges[y_idx + 1]),
        )

    def _sample_bins_for_mode(
        self,
        rng: np.random.Generator,
        red_bin: str,
        green_bin: str,
        bin_mode: str,
    ) -> dict[str, np.ndarray]:
        mode = str(bin_mode).strip().lower()
        if mode == "uniform_table":
            x_min, x_max, y_min, y_max = self._effective_bin_bounds()
            min_dist = float(self.args.layout_min_bin_dist)
            red_xy = self._sample_xy(
                rng,
                x_min,
                x_max,
                y_min,
                y_max,
                existing=[],
                min_dist=0.0,
                tries=300,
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
            if float(rng.uniform(0.0, 1.0)) < 0.5:
                red_xy, green_xy = green_xy, red_xy
            return {red_bin: red_xy, green_bin: green_xy}
        if mode not in {
            "edge_lr_extreme",
            "diagonal_corners_extreme",
            "front_back_extreme",
            "left_cluster_extreme",
            "right_cluster_extreme",
        }:
            return super()._sample_bins_for_mode(
                rng=rng,
                red_bin=red_bin,
                green_bin=green_bin,
                bin_mode=bin_mode,
            )

        x_min, x_max, y_min, y_max = self._effective_bin_bounds()
        min_dist = float(self.args.layout_min_bin_dist)
        jitter = max(0.0, float(getattr(self.args, "layout_edge_jitter", 0.006)))
        band_x = max(jitter * 2.0, (x_max - x_min) * 0.08)
        band_y = max(jitter * 2.0, (y_max - y_min) * 0.08)

        def _near(base_x: float, base_y: float) -> np.ndarray:
            return np.asarray(
                [
                    float(np.clip(base_x + rng.uniform(-jitter, jitter), x_min, x_max)),
                    float(np.clip(base_y + rng.uniform(-jitter, jitter), y_min, y_max)),
                ],
                dtype=np.float64,
            )

        for _ in range(300):
            if mode == "edge_lr_extreme":
                y_center = float(rng.uniform(y_min + band_y, y_max - band_y))
                red_xy = _near(x_min, y_center)
                green_xy = _near(x_max, y_center)
            elif mode == "diagonal_corners_extreme":
                red_xy = _near(x_min, y_min)
                green_xy = _near(x_max, y_max)
            elif mode == "front_back_extreme":
                x_center = float(rng.uniform(x_min + band_x, x_max - band_x))
                red_xy = _near(x_center, y_min)
                green_xy = _near(x_center, y_max)
            elif mode == "left_cluster_extreme":
                red_xy = _near(x_min, float(rng.uniform(y_min + band_y, y_max - band_y)))
                green_xy = _near(x_min, float(rng.uniform(y_min + band_y, y_max - band_y)))
            else:
                red_xy = _near(x_max, float(rng.uniform(y_min + band_y, y_max - band_y)))
                green_xy = _near(x_max, float(rng.uniform(y_min + band_y, y_max - band_y)))

            if float(np.linalg.norm(red_xy - green_xy)) >= min_dist:
                if float(rng.uniform(0.0, 1.0)) < 0.5:
                    red_xy, green_xy = green_xy, red_xy
                return {red_bin: red_xy, green_bin: green_xy}

        raise RuntimeError(f"Failed to sample hard bins for mode={bin_mode}")

    def _sample_cubes_for_mode(
        self,
        rng: np.random.Generator,
        handles,
        bins: dict[str, np.ndarray],
        red_bin: str,
        green_bin: str,
        cube_mode: str,
        source_cube: str | None = None,
        target_bin: str | None = None,
    ) -> tuple[dict[str, np.ndarray], set[str], dict[str, Any]]:
        mode = str(cube_mode).strip().lower()
        if mode == "source_zone_uniform":
            x_min, x_max, y_min, y_max = self._effective_cube_bounds()
            min_cube_dist = float(self.args.layout_min_cube_dist)
            min_cube_bin_dist = float(self.args.layout_min_cube_bin_dist)

            cube_names = sorted(handles.cube_names)
            source_name = str(source_cube) if source_cube is not None and str(source_cube) in cube_names else cube_names[0]
            requested_zone = str(getattr(self.args, "_forced_source_zone_name", "") or "").strip().lower()
            if not requested_zone:
                requested_zone = str(rng.choice(list(SOURCE_ZONE_NAMES)))
            zx_min, zx_max, zy_min, zy_max = self._source_zone_bounds(requested_zone)

            cubes: dict[str, np.ndarray] = {}

            def _valid(name: str, p: np.ndarray) -> bool:
                if not self._in_xy_bounds(p, x_min, x_max, y_min, y_max):
                    return False
                if any(float(np.linalg.norm(p - q)) < min_cube_dist for q in cubes.values()):
                    return False
                if any(float(np.linalg.norm(p - bp)) < min_cube_bin_dist for bp in bins.values()):
                    return False
                return True

            def _sample_in_zone(
                name: str,
                zone: tuple[float, float, float, float],
                tries: int,
            ) -> np.ndarray | None:
                sx_min, sx_max, sy_min, sy_max = zone
                if sx_min >= sx_max or sy_min >= sy_max:
                    return None
                for _ in range(tries):
                    p = np.asarray(
                        [float(rng.uniform(sx_min, sx_max)), float(rng.uniform(sy_min, sy_max))],
                        dtype=np.float64,
                    )
                    if _valid(name, p):
                        return p
                return None

            source_xy = _sample_in_zone(source_name, (zx_min, zx_max, zy_min, zy_max), tries=600)
            if source_xy is None:
                raise RuntimeError(f"Failed source placement in requested table zone {requested_zone!r}.")
            cubes[source_name] = source_xy

            rest_names = [name for name in cube_names if name != source_name]
            rng.shuffle(rest_names)
            for name in rest_names:
                point = _sample_in_zone(name, (x_min, x_max, y_min, y_max), tries=600)
                if point is None:
                    raise RuntimeError("Failed uniform-table placement for non-source cubes.")
                cubes[name] = point

            table_ref_x = 0.5 * (x_min + x_max)
            side_margin = float(self.args.layout_side_margin)
            left_count = sum(1 for p in cubes.values() if p[0] < table_ref_x - side_margin)
            right_count = sum(1 for p in cubes.values() if p[0] > table_ref_x + side_margin)
            middle_count = len(cubes) - left_count - right_count
            return cubes, set(), {
                "uniform_table_layout": True,
                "source_zone_requested_by_sampler": requested_zone,
                "cube_side_counts": {
                    "left": int(left_count),
                    "right": int(right_count),
                    "middle": int(middle_count),
                },
                "cube_side_counts_table": {
                    "left": int(left_count),
                    "right": int(right_count),
                    "middle": int(middle_count),
                },
            }

        hard_modes = {
            "edge_heavy_scatter",
            "corner_edge_scatter",
            "source_front_edge",
            "source_back_edge",
            "left_edge_cluster",
            "right_edge_cluster",
            "source_corner_left_front",
            "source_corner_right_front",
            "source_corner_left_back",
            "source_corner_right_back",
            "source_far_edge",
            "source_far_corner",
        }
        if mode not in hard_modes:
            return super()._sample_cubes_for_mode(
                rng=rng,
                handles=handles,
                bins=bins,
                red_bin=red_bin,
                green_bin=green_bin,
                cube_mode=cube_mode,
                source_cube=source_cube,
                target_bin=target_bin,
            )

        x_min, x_max, y_min, y_max = self._effective_cube_bounds()
        min_cube_dist = float(self.args.layout_min_cube_dist)
        min_cube_bin_dist = float(self.args.layout_min_cube_bin_dist)
        band_x, band_y = self._edge_band_widths()
        jitter = max(0.0, float(getattr(self.args, "layout_edge_jitter", 0.006)))

        cube_names = sorted(handles.cube_names)
        source_name = str(source_cube) if source_cube is not None and str(source_cube) in cube_names else cube_names[0]
        rest_names = [name for name in cube_names if name != source_name]
        rng.shuffle(rest_names)
        order = [source_name] + rest_names
        reach_ref_xy = getattr(self, "_active_layout_reach_ref_xy", None)
        reach_ref = None if reach_ref_xy is None else np.asarray(reach_ref_xy, dtype=np.float64).reshape(2)

        cubes: dict[str, np.ndarray] = {}
        allow_near_bin: set[str] = set()

        def _zone(edge: str) -> tuple[float, float, float, float]:
            if edge == "left":
                return x_min, min(x_min + band_x, x_max), y_min, y_max
            if edge == "right":
                return max(x_max - band_x, x_min), x_max, y_min, y_max
            if edge == "front":
                return x_min, x_max, y_min, min(y_min + band_y, y_max)
            if edge == "back":
                return x_min, x_max, max(y_max - band_y, y_min), y_max
            return x_min, x_max, y_min, y_max

        def _corner(name: str) -> np.ndarray:
            corners = {
                "left_front": (x_min, y_min),
                "right_front": (x_max, y_min),
                "left_back": (x_min, y_max),
                "right_back": (x_max, y_max),
            }
            base_x, base_y = corners[name]
            return np.asarray(
                [
                    float(np.clip(base_x + rng.uniform(-jitter, jitter), x_min, x_max)),
                    float(np.clip(base_y + rng.uniform(-jitter, jitter), y_min, y_max)),
                ],
                dtype=np.float64,
            )

        def _valid(name: str, p: np.ndarray) -> bool:
            if not self._in_xy_bounds(p, x_min, x_max, y_min, y_max):
                return False
            if any(float(np.linalg.norm(p - q)) < min_cube_dist for q in cubes.values()):
                return False
            if name not in allow_near_bin and any(
                float(np.linalg.norm(p - bp)) < min_cube_bin_dist for bp in bins.values()
            ):
                return False
            return True

        def _add_random(name: str, zone: tuple[float, float, float, float], tries: int = 500) -> bool:
            zx_min, zx_max, zy_min, zy_max = zone
            if zx_min >= zx_max or zy_min >= zy_max:
                return False
            for _ in range(tries):
                p = np.asarray(
                    [float(rng.uniform(zx_min, zx_max)), float(rng.uniform(zy_min, zy_max))],
                    dtype=np.float64,
                )
                if _valid(name, p):
                    cubes[name] = p
                    return True
            return False

        def _add_point(name: str, p: np.ndarray) -> bool:
            if _valid(name, p):
                cubes[name] = p
                return True
            return False

        def _distance_from_reach_ref(p: np.ndarray) -> float:
            if reach_ref is None:
                return float("inf")
            return float(np.linalg.norm(np.asarray(p[:2], dtype=np.float64) - reach_ref))

        def _add_far_source(name: str, zones: list[tuple[float, float, float, float]], tries: int = 1200) -> bool:
            min_far = float(getattr(self.args, "layout_far_source_min_dist", 0.35))
            best: tuple[float, np.ndarray] | None = None
            for _ in range(tries):
                zone = zones[int(rng.integers(0, len(zones)))]
                zx_min, zx_max, zy_min, zy_max = zone
                p = np.asarray(
                    [float(rng.uniform(zx_min, zx_max)), float(rng.uniform(zy_min, zy_max))],
                    dtype=np.float64,
                )
                if not _valid(name, p):
                    continue
                dist = _distance_from_reach_ref(p)
                if best is None or dist > best[0]:
                    best = (dist, p)
                if dist >= min_far:
                    cubes[name] = p
                    return True
            if best is not None and reach_ref is None:
                cubes[name] = best[1]
                return True
            return False

        source_corner = {
            "source_corner_left_front": "left_front",
            "source_corner_right_front": "right_front",
            "source_corner_left_back": "left_back",
            "source_corner_right_back": "right_back",
        }.get(mode)

        if source_corner is not None:
            placed_source = False
            for _ in range(120):
                if _add_point(source_name, _corner(source_corner)):
                    placed_source = True
                    break
            if not placed_source:
                raise RuntimeError(f"Failed to place source cube at {source_corner}.")
            edge_cycle = ["left", "right", "front", "back"]
            for i, name in enumerate(rest_names):
                if not _add_random(name, _zone(edge_cycle[i % len(edge_cycle)])):
                    raise RuntimeError("Failed to place remaining cubes for corner-source mode.")
        elif mode == "source_front_edge":
            if not _add_random(source_name, _zone("front")):
                raise RuntimeError("Failed to place source cube on front edge.")
            for i, name in enumerate(rest_names):
                if not _add_random(name, _zone("back" if i % 2 == 0 else "front")):
                    raise RuntimeError("Failed front/back hard cube placement.")
        elif mode == "source_back_edge":
            if not _add_random(source_name, _zone("back")):
                raise RuntimeError("Failed to place source cube on back edge.")
            for i, name in enumerate(rest_names):
                if not _add_random(name, _zone("front" if i % 2 == 0 else "back")):
                    raise RuntimeError("Failed back/front hard cube placement.")
        elif mode == "source_far_edge":
            far_zones = [_zone(edge) for edge in ("left", "right", "front", "back")]
            if not _add_far_source(source_name, far_zones):
                raise RuntimeError("Failed to place source cube at required far distance.")
            for i, name in enumerate(rest_names):
                if not _add_random(name, _zone(["left", "right", "front", "back"][i % 4])):
                    raise RuntimeError("Failed source_far_edge remaining cube placement.")
        elif mode == "source_far_corner":
            far_corner_points = []
            for corner_name in ("left_front", "right_front", "left_back", "right_back"):
                for _ in range(80):
                    p = _corner(corner_name)
                    if _valid(source_name, p):
                        far_corner_points.append((_distance_from_reach_ref(p), p))
            far_corner_points.sort(key=lambda item: item[0], reverse=True)
            min_far = float(getattr(self.args, "layout_far_source_min_dist", 0.35))
            placed = False
            for dist, p in far_corner_points:
                if reach_ref is None or dist >= min_far:
                    cubes[source_name] = p
                    placed = True
                    break
            if not placed:
                raise RuntimeError("Failed to place source cube at a far corner.")
            for i, name in enumerate(rest_names):
                if not _add_random(name, _zone(["left", "right", "front", "back"][i % 4])):
                    raise RuntimeError("Failed source_far_corner remaining cube placement.")
        elif mode == "left_edge_cluster":
            for name in order:
                if not _add_random(name, _zone("left"), tries=800):
                    raise RuntimeError("Failed left-edge clustered cube placement.")
        elif mode == "right_edge_cluster":
            for name in order:
                if not _add_random(name, _zone("right"), tries=800):
                    raise RuntimeError("Failed right-edge clustered cube placement.")
        elif mode == "corner_edge_scatter":
            corners = ["left_front", "right_back", "left_back", "right_front"]
            for i, name in enumerate(order):
                placed = False
                for _ in range(120):
                    if _add_point(name, _corner(corners[i % len(corners)])):
                        placed = True
                        break
                if not placed and not _add_random(name, _zone(["left", "right", "front", "back"][i % 4])):
                    raise RuntimeError("Failed corner/edge scatter cube placement.")
        else:
            edge_cycle = ["left", "right", "front", "back"]
            for i, name in enumerate(order):
                if not _add_random(name, _zone(edge_cycle[i % len(edge_cycle)])):
                    raise RuntimeError("Failed edge-heavy scatter cube placement.")

        if len(cubes) != len(cube_names):
            raise RuntimeError(f"Incomplete hard cube placement for mode={cube_mode}: {len(cubes)} / {len(cube_names)}")

        table_ref_x = 0.5 * (x_min + x_max)
        side_margin = float(self.args.layout_side_margin)
        left_count = sum(1 for p in cubes.values() if p[0] < table_ref_x - side_margin)
        right_count = sum(1 for p in cubes.values() if p[0] > table_ref_x + side_margin)
        middle_count = len(cubes) - left_count - right_count
        meta = {
            "hard_layout": True,
            "cube_side_counts": {"left": int(left_count), "right": int(right_count), "middle": int(middle_count)},
            "cube_side_counts_table": {"left": int(left_count), "right": int(right_count), "middle": int(middle_count)},
        }
        return cubes, allow_near_bin, meta

    def _sample_uniform_continuous_positions(
        self,
        *,
        handles,
        rng: np.random.Generator,
        seed_hint: int | None,
        source_cube: str | None,
        target_bin: str | None,
        reach_ref_xy: np.ndarray | None,
        task_text: str | None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
        bx_min, bx_max, by_min, by_max = self._effective_bin_bounds()
        cx_min, cx_max, cy_min, cy_max = self._effective_cube_bounds()
        semantic_candidates = max(1, min(int(self.args.layout_sample_tries), 128))
        geometric_attempts = 0

        for _ in range(semantic_candidates):
            sampled = sample_uniform_layout(
                rng=rng,
                bin_names=handles.bin_names,
                cube_names=handles.cube_names,
                bin_bounds=XYBounds(bx_min, bx_max, by_min, by_max),
                cube_bounds=XYBounds(cx_min, cx_max, cy_min, cy_max),
                min_bin_distance=float(self.args.layout_min_bin_dist),
                min_cube_distance=float(self.args.layout_min_cube_dist),
                min_cube_bin_distance=float(self.args.layout_min_cube_bin_dist),
                max_candidates=int(self.args.layout_uniform_max_candidates),
            )
            geometric_attempts += int(sampled.candidate_attempts)
            bins = sampled.bins
            cubes = sampled.cubes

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

            return bins, cubes, {
                "scenario_index": -1,
                "scenario_name": "uniform_continuous",
                "bin_mode": "uniform_continuous",
                "cube_mode": "uniform_continuous",
                "sampling_method": "independent_uniform_whole_layout_rejection",
                "geometric_candidate_attempts": int(geometric_attempts),
                "seed_hint": None if seed_hint is None else int(seed_hint),
                "mirrored": False,
                "mirror_mode": "none",
                "source_cube": resolved_source_cube,
                "target_bin": resolved_target_bin,
                "source_color": str(resolved["source_color"]),
                "target_color": str(resolved["target_color"]),
                "task_text": str(resolved["task_text"]),
            }

        raise RuntimeError(
            "Continuous-uniform sampling produced geometrically valid candidates but none passed "
            f"task/reach constraints after {semantic_candidates} candidates."
        )

    def _sample_layout_positions(self, *args, **kwargs) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
        previous = getattr(self, "_active_layout_reach_ref_xy", None)
        self._active_layout_reach_ref_xy = kwargs.get("reach_ref_xy", previous)
        try:
            if str(getattr(self.args, "layout_randomization_mode", "uniform")).strip().lower() == "uniform":
                return self._sample_uniform_continuous_positions(
                    handles=kwargs["handles"],
                    rng=kwargs["rng"],
                    seed_hint=kwargs.get("seed_hint"),
                    source_cube=kwargs.get("source_cube"),
                    target_bin=kwargs.get("target_bin"),
                    reach_ref_xy=kwargs.get("reach_ref_xy"),
                    task_text=kwargs.get("task_text"),
                )
            return super()._sample_layout_positions(*args, **kwargs)
        finally:
            self._active_layout_reach_ref_xy = previous

    def _augment_layout_meta(
        self,
        *,
        bins: dict[str, np.ndarray],
        cubes: dict[str, np.ndarray],
        reach_ref_xy: np.ndarray | None,
    ) -> dict[str, Any]:
        meta = dict(getattr(self, "_last_layout_meta", {}) or {})
        source_cube = str(meta.get("source_cube") or meta.get("source_cube_name") or "")
        target_bin = str(meta.get("target_bin") or meta.get("target_bin_name") or "")
        source_distance = None
        target_distance = None
        if reach_ref_xy is not None:
            ref = np.asarray(reach_ref_xy, dtype=np.float64).reshape(2)
            if source_cube in cubes:
                source_distance = float(np.linalg.norm(np.asarray(cubes[source_cube][:2], dtype=np.float64) - ref))
            if target_bin in bins:
                target_distance = float(np.linalg.norm(np.asarray(bins[target_bin][:2], dtype=np.float64) - ref))

        cx_min, cx_max, cy_min, cy_max = self._effective_cube_bounds()
        table_ref_x = 0.5 * (cx_min + cx_max)
        side_margin = float(self.args.layout_side_margin)
        edge_band_x, edge_band_y = self._edge_band_widths()
        source_xy = np.asarray(cubes[source_cube][:2], dtype=np.float64) if source_cube in cubes else None
        if source_xy is not None:
            source_side_table = self._x_side(float(source_xy[0]), table_ref_x, side_margin)
            source_table_zone = _source_zone_name_from_xy(
                source_xy,
                {"x_min": float(cx_min), "x_max": float(cx_max), "y_min": float(cy_min), "y_max": float(cy_max)},
            )
            source_edge_flags = {
                "left": bool(float(source_xy[0]) <= cx_min + edge_band_x),
                "right": bool(float(source_xy[0]) >= cx_max - edge_band_x),
                "front": bool(float(source_xy[1]) <= cy_min + edge_band_y),
                "back": bool(float(source_xy[1]) >= cy_max - edge_band_y),
            }
        else:
            source_side_table = "unknown"
            source_table_zone = "unknown"
            source_edge_flags = {"left": False, "right": False, "front": False, "back": False}
        requested_scenario = str(getattr(self.args, "_forced_layout_scenario_name", "") or "")
        requested_source_zone = str(getattr(self.args, "_forced_source_zone_name", "") or "")
        far_source_scenarios = {
            "hard_far_source_edge",
        }
        if (
            requested_scenario in far_source_scenarios
            and source_distance is not None
            and source_distance < float(getattr(self.args, "layout_far_source_min_dist", 0.35))
        ):
            raise RuntimeError(
                f"Requested far-source scenario {requested_scenario} sampled source distance "
                f"{source_distance:.3f} m below minimum {float(self.args.layout_far_source_min_dist):.3f} m."
            )

        meta["layout_snapshot"] = {
            "bins_xy": _json_xy_dict(bins),
            "cubes_xy": _json_xy_dict(cubes),
            "source_cube": source_cube or None,
            "target_bin": target_bin or None,
        }
        meta["source_distance_from_eef_xy_m"] = source_distance
        meta["target_distance_from_eef_xy_m"] = target_distance
        meta["source_distance_bucket"] = _source_distance_bucket(source_distance)
        meta["source_side_table"] = source_side_table
        meta["source_table_zone"] = source_table_zone
        meta["source_edge_flags"] = source_edge_flags
        meta["workspace_center_bounds"] = {
            "cube": {"x_min": float(cx_min), "x_max": float(cx_max), "y_min": float(cy_min), "y_max": float(cy_max)},
            "bin": {
                "x_min": float(self.args.layout_bin_x_min),
                "x_max": float(self.args.layout_bin_x_max),
                "y_min": float(self.args.layout_bin_y_min) + float(getattr(self.args, "layout_global_y_offset", 0.0)),
                "y_max": float(self.args.layout_bin_y_max) + float(getattr(self.args, "layout_global_y_offset", 0.0)),
            },
        }
        meta["requested_layout_scenario"] = requested_scenario
        meta["requested_source_table_zone"] = requested_source_zone
        return meta

    def _apply_layout_randomization(self, *args, **kwargs) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        previous_reach_ref = getattr(self, "_active_layout_reach_ref_xy", None)
        reach_ref_xy = kwargs.get("reach_ref_xy")
        requested_source_zone = str(getattr(self.args, "_forced_source_zone_name", "") or "")
        max_zone_retries = max(1, int(getattr(self.args, "layout_source_zone_retries", 80)))
        last_source_zone = "unknown"
        last_error: str | None = None
        for _ in range(max_zone_retries):
            self._active_layout_reach_ref_xy = kwargs.get("reach_ref_xy", previous_reach_ref)
            try:
                bins, cubes = super()._apply_layout_randomization(*args, **kwargs)
            except RuntimeError as exc:
                last_error = str(exc)
                continue
            finally:
                self._active_layout_reach_ref_xy = previous_reach_ref
            meta = self._augment_layout_meta(bins=bins, cubes=cubes, reach_ref_xy=reach_ref_xy)
            last_source_zone = str(meta.get("source_table_zone", "unknown"))
            if requested_source_zone and last_source_zone != requested_source_zone:
                continue
            self._last_layout_meta = meta
            return bins, cubes

        raise RuntimeError(
            "Failed to sample requested source table zone "
            f"{requested_source_zone!r} after {max_zone_retries} tries "
            f"(last_source_zone={last_source_zone!r}, last_error={last_error!r})."
        )

    def _failure(
        self,
        *,
        frames: list[dict[str, Any]],
        success: bool,
        steps: int,
        reason: str,
        task_text: str,
        task_id: int,
        seed: int,
        open_cmd: float,
        close_cmd: float,
        layout_meta: dict[str, Any],
    ) -> RolloutResult:
        return RolloutResult(
            frames=frames,
            success=bool(success),
            steps=int(steps),
            reason=str(reason),
            task_text=str(task_text),
            task_id=int(task_id),
            seed=int(seed),
            open_cmd=float(open_cmd),
            close_cmd=float(close_cmd),
            applied_delay_steps=0,
            applied_noise_std=0.0,
            layout_meta=dict(layout_meta),
        )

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
        self._attempt_deadline_monotonic = time.monotonic() + timeout_s if timeout_s > 0.0 else None
        try:
            obs, _ = vec_env.reset(seed=seed)
            libero_env = vec_env.envs[0]
            self._reset_temporal_ensembler()

            rng = np.random.default_rng(seed)
            disturbance = ActionDisturbance(delay_steps=0, noise_std=0.0)
            layout_meta: dict[str, Any] = {
                "scenario_index": -1,
                "scenario_name": "layout_randomization_disabled",
                "seed_hint": int(seed),
                "mirrored": False,
                "mirror_mode": str(getattr(self.args, "layout_mirror_mode", "none")),
            }

            obj_of_interest = list(libero_env._env.obj_of_interest)
            if len(obj_of_interest) != 2:
                task_text = str(libero_env.task_description)
                return self._failure(
                    frames=[],
                    success=False,
                    steps=0,
                    reason="invalid_obj_of_interest",
                    task_text=task_text,
                    task_id=task_id,
                    seed=seed,
                    open_cmd=open_cmd,
                    close_cmd=close_cmd,
                    layout_meta=layout_meta,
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
                    return self._failure(
                        frames=[],
                        success=False,
                        steps=0,
                        reason=f"filtered_curriculum_split_{requested_curriculum_split}",
                        task_text=task_text_hint,
                        task_id=task_id,
                        seed=seed,
                        open_cmd=open_cmd,
                        close_cmd=close_cmd,
                        layout_meta=layout_meta,
                    )

            if self.args.domain_rand:
                self._apply_domain_randomization(libero_env, rng)

            # Refresh observation from the raw env to align with collection frames.
            action_dim = self._action_dim(libero_env)
            raw_obs, _, _, _ = libero_env._env.step(get_libero_dummy_action(action_dim))
            obs = self._with_leading_batch_dim(libero_env._format_raw_obs(raw_obs))
            task_text = str(libero_env.task_description).strip()
            if not task_text:
                source_color = self._cube_color(str(cube_name))
                target_color = self._bin_color(str(bin_name))
                task_text = f"Pick the {source_color} cube and place it in the {target_color} bin."

            layout_meta["source_cube"] = str(cube_name)
            layout_meta["target_bin"] = str(bin_name)
            layout_meta["source_color"] = self._cube_color(str(cube_name))
            layout_meta["target_color"] = self._bin_color(str(bin_name))

            if bool(libero_env._env.check_success()):
                return self._failure(
                    frames=[],
                    success=False,
                    steps=0,
                    reason="already_success_at_start",
                    task_text=task_text,
                    task_id=task_id,
                    seed=seed,
                    open_cmd=open_cmd,
                    close_cmd=close_cmd,
                    layout_meta=layout_meta,
                )

            frames: list[dict[str, Any]] = []
            total_steps = 0
            eef_quat_target = self._eef_quat(obs)
            cube_start = self._body_pos(libero_env, cube_name)
            grasped = False
            grasp_attempts = max(1, int(self.args.grasp_retry_count) + 1)

            for grasp_pass in range(grasp_attempts):
                cube_target = self._body_pos(libero_env, cube_name)
                cube_hover = cube_target + np.asarray([0.0, 0.0, self.args.pick_hover_z_offset], dtype=np.float32)
                retry_depth = float(grasp_pass) * float(self.args.grasp_retry_depth_step)
                cube_grasp = cube_target + np.asarray([0.0, 0.0, self.args.pick_grasp_z_offset - retry_depth], dtype=np.float32)
                cube_close_lift = cube_target + np.asarray([0.0, 0.0, self.args.pick_close_lift_z_offset], dtype=np.float32)
                cube_lift = cube_target + np.asarray([0.0, 0.0, self.args.pick_lift_z_offset], dtype=np.float32)

                grasp_plan: list[tuple[str, dict[str, Any]]] = []
                if int(self.args.pre_open_steps) > 0:
                    grasp_plan.append(("hold", {"cmd": open_cmd, "n": int(self.args.pre_open_steps)}))
                grasp_plan.extend(
                    [
                        ("move", {"target": cube_hover, "cmd": open_cmd, "tol": self.args.cartesian_tolerance}),
                        ("move", {"target": cube_grasp, "cmd": open_cmd, "tol": self.args.cartesian_tolerance}),
                        ("move", {"target": cube_close_lift, "cmd": close_cmd, "tol": self.args.cartesian_tolerance}),
                        ("move", {"target": cube_lift, "cmd": close_cmd, "tol": self.args.cartesian_tolerance}),
                    ]
                )

                for op, cfg in grasp_plan:
                    if total_steps >= self.args.max_steps_per_episode:
                        break
                    remaining = int(self.args.max_steps_per_episode - total_steps)
                    if remaining <= 0:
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
                            max_steps=min(int(self.args.max_motion_steps), remaining),
                            tol=float(cfg["tol"]),
                            disturbance=disturbance,
                            rng=rng,
                        )
                    else:
                        obs, done, is_success, used = self._hold(
                            vec_env=vec_env,
                            obs=obs,
                            gripper_cmd=cfg["cmd"],
                            target_quat_xyzw=eef_quat_target,
                            n_steps=min(int(cfg["n"]), remaining),
                            task_text=task_text,
                            frames=frames,
                            disturbance=disturbance,
                            rng=rng,
                        )
                    total_steps += used
                    if self._attempt_timed_out:
                        return self._failure(
                            frames=frames,
                            success=False,
                            steps=total_steps,
                            reason="attempt_timeout",
                            task_text=task_text,
                            task_id=task_id,
                            seed=seed,
                            open_cmd=open_cmd,
                            close_cmd=close_cmd,
                            layout_meta=layout_meta,
                        )
                    if done:
                        return self._failure(
                            frames=frames,
                            success=bool(is_success),
                            steps=total_steps,
                            reason="env_terminated_during_grasp",
                            task_text=task_text,
                            task_id=task_id,
                            seed=seed,
                            open_cmd=open_cmd,
                            close_cmd=close_cmd,
                            layout_meta=layout_meta,
                        )

                cube_after_lift = self._body_pos(libero_env, cube_name)
                grasped = bool(cube_after_lift[2] > (cube_start[2] + self.args.min_cube_lift_for_grasp))
                if grasped:
                    break

            if not grasped:
                return self._failure(
                    frames=frames,
                    success=False,
                    steps=total_steps,
                    reason="grasp_failed",
                    task_text=task_text,
                    task_id=task_id,
                    seed=seed,
                    open_cmd=open_cmd,
                    close_cmd=close_cmd,
                    layout_meta=layout_meta,
                )

            bin_pos = self._body_pos(libero_env, bin_name)
            transfer_z = float(self._eef_pos(obs)[2])
            bin_xy_transfer = np.asarray([float(bin_pos[0]), float(bin_pos[1]), transfer_z], dtype=np.float32)
            pre_release = bin_pos + np.asarray([0.0, 0.0, self.args.place_pre_release_z_offset], dtype=np.float32)
            bin_place = bin_pos + np.asarray([0.0, 0.0, self.args.place_final_z_offset], dtype=np.float32)

            def finish_with_open_tail(current_obs: dict[str, Any], total_steps_now: int, success: bool) -> RolloutResult:
                remaining = max(0, int(self.args.max_steps_per_episode - total_steps_now))
                min_visible_open_steps = 2
                if remaining < min_visible_open_steps:
                    layout_meta["release_confirm_steps"] = 0
                    layout_meta["release_confirmed"] = False
                    return self._failure(
                        frames=frames,
                        success=False,
                        steps=total_steps_now,
                        reason="success_without_release_budget" if success else "place_failed",
                        task_text=task_text,
                        task_id=task_id,
                        seed=seed,
                        open_cmd=open_cmd,
                        close_cmd=close_cmd,
                        layout_meta=layout_meta,
                    )
                tail_steps = min(max(min_visible_open_steps, int(self.args.open_steps_after_place)), remaining)
                obs_after_tail = current_obs
                used_tail = 0
                tail_success = bool(success)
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
                layout_meta["release_confirm_steps"] = int(used_tail)
                layout_meta["release_confirmed"] = bool(used_tail >= min_visible_open_steps)
                return self._failure(
                    frames=frames,
                    success=bool(tail_success and used_tail >= min_visible_open_steps),
                    steps=int(total_steps_now + used_tail),
                    reason="success_with_release_tail" if tail_success else "place_failed_after_release_tail",
                    task_text=task_text,
                    task_id=task_id,
                    seed=seed,
                    open_cmd=open_cmd,
                    close_cmd=close_cmd,
                    layout_meta=layout_meta,
                )

            place_plan = [
                ("move", {"target": bin_xy_transfer, "cmd": close_cmd, "tol": self.args.cartesian_tolerance}),
                ("move", {"target": pre_release, "cmd": close_cmd, "tol": self.args.cartesian_tolerance}),
                ("move", {"target": bin_place, "cmd": close_cmd, "tol": self.args.cartesian_tolerance, "mark_drop": True}),
                ("hold", {"cmd": close_cmd, "n": self.args.place_settle_close_steps}),
                ("hold", {"cmd": open_cmd, "n": self.args.open_steps_after_place}),
            ]
            if int(self.args.pre_release_open_steps) > 0:
                place_plan.insert(-1, ("hold", {"cmd": open_cmd, "n": self.args.pre_release_open_steps}))

            release_started = False
            drop_reached = False
            explicit_release_observed = False
            release_confirm_steps = 0
            release_sequence_completed = False
            for place_idx, (op, cfg) in enumerate(place_plan):
                if total_steps >= self.args.max_steps_per_episode:
                    break
                remaining_total = int(self.args.max_steps_per_episode - total_steps)
                if remaining_total <= 0:
                    break
                is_open_cmd = float(cfg["cmd"]) == float(open_cmd)
                if is_open_cmd:
                    release_started = True
                reserve_release_steps = 0
                if not release_started:
                    reserve_release_steps = max(
                        2,
                        int(self.args.pre_release_open_steps) + int(self.args.open_steps_after_place),
                    )
                step_budget = remaining_total if release_started else max(0, remaining_total - reserve_release_steps)
                if step_budget <= 0:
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
                        max_steps=min(int(self.args.max_motion_steps), int(step_budget)),
                        tol=float(cfg["tol"]),
                        disturbance=disturbance,
                        rng=rng,
                        stop_on_success=not release_started,
                    )
                else:
                    obs, done, is_success, used = self._hold(
                        vec_env=vec_env,
                        obs=obs,
                        gripper_cmd=cfg["cmd"],
                        target_quat_xyzw=eef_quat_target,
                        n_steps=min(int(cfg["n"]), int(step_budget)),
                        task_text=task_text,
                        frames=frames,
                        disturbance=disturbance,
                        rng=rng,
                        stop_on_success=not release_started,
                    )
                total_steps += used
                if op == "move" and bool(cfg.get("mark_drop", False)) and used > 0:
                    drop_reached = True
                if is_open_cmd and drop_reached and used > 0:
                    explicit_release_observed = True
                    release_confirm_steps += int(used)
                if place_idx == len(place_plan) - 1 and used >= 0:
                    release_sequence_completed = True

                if self._attempt_timed_out:
                    layout_meta["release_confirm_steps"] = int(release_confirm_steps)
                    layout_meta["release_confirmed"] = bool(explicit_release_observed and release_confirm_steps >= 2)
                    layout_meta["release_sequence_completed"] = bool(release_sequence_completed)
                    return self._failure(
                        frames=frames,
                        success=False,
                        steps=total_steps,
                        reason="attempt_timeout",
                        task_text=task_text,
                        task_id=task_id,
                        seed=seed,
                        open_cmd=open_cmd,
                        close_cmd=close_cmd,
                        layout_meta=layout_meta,
                    )
                if done:
                    done_success = bool(is_success or libero_env._env.check_success())
                    release_confirmed = bool(explicit_release_observed and release_confirm_steps >= 2)
                    layout_meta["release_confirm_steps"] = int(release_confirm_steps)
                    layout_meta["release_confirmed"] = release_confirmed
                    layout_meta["release_sequence_completed"] = bool(release_sequence_completed)
                    layout_meta["drop_reached"] = bool(drop_reached)
                    if done_success and drop_reached and not release_confirmed:
                        return finish_with_open_tail(obs, total_steps, True)
                    return self._failure(
                        frames=frames,
                        success=bool(done_success and drop_reached and release_confirmed),
                        steps=total_steps,
                        reason="env_terminated_after_release_confirm" if release_confirmed else "env_terminated_before_release_confirm",
                        task_text=task_text,
                        task_id=task_id,
                        seed=seed,
                        open_cmd=open_cmd,
                        close_cmd=close_cmd,
                        layout_meta=layout_meta,
                    )

            success = bool(libero_env._env.check_success())
            release_confirmed = bool(explicit_release_observed and release_confirm_steps >= 2)
            needs_release_completion = bool((not drop_reached) or (not release_confirmed))
            if (not success or needs_release_completion) and total_steps < self.args.max_steps_per_episode:
                retry_drop = bin_pos + np.asarray([0.0, 0.0, self.args.place_drop_retry_z_offset], dtype=np.float32)
                retry_plan = []
                if not drop_reached:
                    retry_plan.append(
                        ("move", {"target": retry_drop, "cmd": close_cmd, "tol": self.args.cartesian_tolerance, "mark_drop": True})
                    )
                retry_plan.extend(
                    [
                        ("hold", {"cmd": open_cmd, "n": self.args.open_steps_retry}),
                    ]
                )
                for retry_idx, (op, cfg) in enumerate(retry_plan):
                    if total_steps >= self.args.max_steps_per_episode:
                        break
                    remaining_total = int(self.args.max_steps_per_episode - total_steps)
                    if remaining_total <= 0:
                        break
                    is_open_cmd = float(cfg["cmd"]) == float(open_cmd)
                    if op == "move":
                        obs, done, is_success, used = self._move_to(
                            vec_env=vec_env,
                            obs=obs,
                            target_xyz=cfg["target"],
                            gripper_cmd=cfg["cmd"],
                            target_quat_xyzw=eef_quat_target,
                            task_text=task_text,
                            frames=frames,
                            max_steps=min(int(self.args.max_motion_steps), remaining_total),
                            tol=float(cfg["tol"]),
                            disturbance=disturbance,
                            rng=rng,
                            stop_on_success=False,
                        )
                    else:
                        obs, done, is_success, used = self._hold(
                            vec_env=vec_env,
                            obs=obs,
                            gripper_cmd=cfg["cmd"],
                            target_quat_xyzw=eef_quat_target,
                            n_steps=min(int(cfg["n"]), remaining_total),
                            task_text=task_text,
                            frames=frames,
                            disturbance=disturbance,
                            rng=rng,
                            stop_on_success=False,
                        )
                    total_steps += used
                    if op == "move" and bool(cfg.get("mark_drop", False)) and used > 0:
                        drop_reached = True
                    if is_open_cmd and used > 0:
                        explicit_release_observed = True
                        release_confirm_steps += int(used)
                    if retry_idx == len(retry_plan) - 1 and used >= 0:
                        release_sequence_completed = True
                    if self._attempt_timed_out:
                        layout_meta["release_confirm_steps"] = int(release_confirm_steps)
                        layout_meta["release_confirmed"] = bool(explicit_release_observed and release_confirm_steps >= 2)
                        layout_meta["release_sequence_completed"] = bool(release_sequence_completed)
                        return self._failure(
                            frames=frames,
                            success=False,
                            steps=total_steps,
                            reason="attempt_timeout",
                            task_text=task_text,
                            task_id=task_id,
                            seed=seed,
                            open_cmd=open_cmd,
                            close_cmd=close_cmd,
                            layout_meta=layout_meta,
                        )
                    if done:
                        success = bool(is_success or libero_env._env.check_success())
                        break
                if not success:
                    success = bool(libero_env._env.check_success())

            release_confirmed = bool(explicit_release_observed and release_confirm_steps >= 2)
            layout_meta["release_confirm_steps"] = int(release_confirm_steps)
            layout_meta["release_confirmed"] = release_confirmed
            layout_meta["release_sequence_completed"] = bool(release_sequence_completed)
            layout_meta["drop_reached"] = bool(drop_reached)
            if success and drop_reached and not release_confirmed:
                return finish_with_open_tail(obs, total_steps, True)

            success_with_required_release = bool(success and drop_reached and release_confirmed)
            return self._failure(
                frames=frames,
                success=success_with_required_release,
                steps=total_steps,
                reason="success_after_release_confirm"
                if success_with_required_release
                else (
                    "place_success_without_drop_confirm"
                    if success and not drop_reached
                    else ("place_success_without_release_confirm" if success else "place_failed")
                ),
                task_text=task_text,
                task_id=task_id,
                seed=seed,
                open_cmd=open_cmd,
                close_cmd=close_cmd,
                layout_meta=layout_meta,
            )
        finally:
            self._attempt_deadline_monotonic = None
            self._attempt_timed_out = False


def _run_parallel_collection_parent(
    args: argparse.Namespace,
    parent_argv_tokens: list[str],
    artifact_run_dir: Path,
) -> bool:
    if int(args.num_collector_workers) <= 1:
        return False
    if args.seed_list:
        raise ValueError("--seed-list-file is not supported with --num-collector-workers > 1.")

    target_workers = min(int(args.num_collector_workers), int(args.num_episodes))
    if target_workers <= 1:
        return False

    episode_counts = _split_episode_counts(int(args.num_episodes), target_workers)
    root_parent = Path(args.root).expanduser().resolve()
    final_dataset_root = root_parent / str(args.repo_id)

    if final_dataset_root.exists():
        if not bool(args.overwrite):
            raise FileExistsError(
                f"Parallel target dataset path exists: {final_dataset_root}. Use --overwrite true or choose another --repo-id."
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
        _upsert_cli_arg(worker_tokens, "--seed", int(args.seed) + worker_idx * int(args.parallel_worker_seed_stride))
        _upsert_cli_arg(worker_tokens, "--num-collector-workers", 1)
        _upsert_cli_arg(worker_tokens, "--parallel-merge-shards", "false")
        _upsert_cli_arg(worker_tokens, "--cleanup-shard-datasets", "false")
        _upsert_cli_arg(worker_tokens, "--overwrite", "true")

        log_path = worker_log_dir / f"worker_{worker_idx:02d}.log"
        log_fh = open(log_path, "w", encoding="utf-8")
        cmd = [sys.executable, "-m", COLLECTOR_MODULE, *worker_tokens]
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            cwd=str(Path.cwd()),
            env=dict(os.environ),
        )
        worker_specs.append((worker_idx, int(n_eps), shard_repo_id, proc, log_path, log_fh))
        logging.info(
            "Started SmolVLA dataset collector worker %d/%d | episodes=%d | seed=%d | repo_id=%s | log=%s",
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
            "SmolVLA dataset collector worker %d completed | episodes=%d | repo_id=%s",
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
        raise RuntimeError(f"Parallel collection failed in {len(failed_workers)} worker(s). See logs under {worker_log_dir}.")

    if not bool(args.parallel_merge_shards):
        summary = {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "parallel_sharded_collect_only",
            "repo_id": str(args.repo_id),
            "dataset_target": str(args.dataset_target),
            "dataset_contract": str(args.dataset_contract),
            "artifacts_dir": str(artifact_run_dir),
            "episode_videos_dir": str(artifact_run_dir / "videos"),
            "save_episode_mp4": bool(args.save_episode_mp4),
            "save_failed_attempt_mp4": bool(args.save_failed_attempt_mp4),
            "num_collector_workers": int(target_workers),
            "worker_episode_counts": [int(x) for x in episode_counts],
            "shard_repo_ids": shard_repo_ids,
            "root_parent": str(root_parent),
        }
        (artifact_run_dir / "parallel_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return True

    logging.info("All parallel worker shards completed. Starting shard merge into %s", final_dataset_root)
    shard_datasets = [LeRobotDataset(repo_id=shard_repo_id, root=root_parent / shard_repo_id) for shard_repo_id in shard_repo_ids]
    merged_dataset = merge_datasets(datasets=shard_datasets, output_repo_id=str(args.repo_id), output_dir=final_dataset_root)

    if bool(args.push_to_hub):
        merged_dataset.push_to_hub()

    if bool(args.cleanup_shard_datasets):
        for shard_repo_id in shard_repo_ids:
            shard_root = root_parent / shard_repo_id
            if shard_root.exists():
                shutil.rmtree(shard_root)

    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "parallel_sharded_collect_and_merge",
        "repo_id": str(args.repo_id),
        "dataset_target": str(args.dataset_target),
        "dataset_contract": str(args.dataset_contract),
        "artifacts_dir": str(artifact_run_dir),
        "episode_videos_dir": str(artifact_run_dir / "videos"),
        "save_episode_mp4": bool(args.save_episode_mp4),
        "save_failed_attempt_mp4": bool(args.save_failed_attempt_mp4),
        "layout_randomization_mode": str(args.layout_randomization_mode),
        "num_collector_workers": int(target_workers),
        "worker_episode_counts": [int(x) for x in episode_counts],
        "shard_repo_ids": shard_repo_ids,
        "merged_dataset_root": str(final_dataset_root),
        "merged_total_episodes": int(merged_dataset.meta.total_episodes),
        "merged_total_frames": int(merged_dataset.meta.total_frames),
    }
    (artifact_run_dir / "parallel_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return True


def main() -> None:
    cli_args = parse_args()
    args = build_internal_args(cli_args)

    ensure_libero_config_non_interactive()

    if args.num_episodes <= 0:
        raise ValueError("--num-episodes must be > 0.")
    if args.max_attempts_per_episode <= 0:
        raise ValueError("--max-attempts-per-episode must be > 0.")
    if args.seed_list and args.num_collector_workers > 1:
        raise ValueError("--seed-list-file cannot be combined with --num-collector-workers > 1.")
    if args.layout_edge_band_ratio <= 0.0:
        raise ValueError("--layout-edge-band-ratio must be > 0.")
    if args.layout_edge_jitter < 0.0:
        raise ValueError("--layout-edge-jitter must be >= 0.")
    if args.layout_far_source_min_dist < 0.0:
        raise ValueError("--layout-far-source-min-dist must be >= 0.")
    if args.layout_source_zone_retries <= 0:
        raise ValueError("--layout-source-zone-retries must be > 0.")
    if args.layout_uniform_max_candidates <= 0:
        raise ValueError("--layout-uniform-max-candidates must be > 0.")
    if args.dr_color_jitter < 0.0 or args.dr_table_color_jitter < 0.0:
        raise ValueError("Domain-randomization color jitter values must be >= 0.")
    if args.layout_randomization_mode == "uniform":
        incompatible_uniform_options = []
        if args.layout_curriculum_mode != "none":
            incompatible_uniform_options.append("--layout-curriculum-mode")
        if args.layout_scenario_names:
            incompatible_uniform_options.append("--layout-scenario-names")
        if args.layout_hard_scenarios:
            incompatible_uniform_options.append("--layout-hard-scenarios")
        if args.layout_source_zone_policy != "none" or args.layout_source_zone_names:
            incompatible_uniform_options.append("--layout-source-zone-policy/--layout-source-zone-names")
        if args.layout_mirror_mode != "none":
            incompatible_uniform_options.append("--layout-mirror-mode")
        if args.balance_source_sides:
            incompatible_uniform_options.append("--balance-source-sides")
        if incompatible_uniform_options:
            raise ValueError(
                "Uniform randomization cannot be combined with structured layout controls: "
                + ", ".join(incompatible_uniform_options)
                + ". Use --layout-randomization-mode scenario for those controls."
            )
    if args.place_settle_close_steps < 0:
        raise ValueError("--place-settle-close-steps must be >= 0.")
    if args.pre_release_open_steps < 0:
        raise ValueError("--pre-release-open-steps must be >= 0.")
    if args.open_steps_after_place < 0:
        raise ValueError("--post-release-open-steps must be >= 0.")
    if args.open_steps_retry < 0:
        raise ValueError("--open-steps-retry must be >= 0.")
    if args.post_place_open_steps < 0:
        raise ValueError("--post-place-open-steps must be >= 0.")

    run_id = f"{args.repo_id}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    artifact_run_dir = Path(args.episode_artifacts_root) / run_id
    artifact_run_dir.mkdir(parents=True, exist_ok=True)

    handlers = [logging.StreamHandler()]
    if args.write_collector_log_file:
        handlers.append(logging.FileHandler(artifact_run_dir / "collector.log", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )

    (artifact_run_dir / "run_config.json").write_text(
        json.dumps({"cli_args": vars(cli_args), "resolved_args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()}}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    logging.info("SmolVLA dataset collector runtime: CPU-bound (MuJoCo simulation + video encoding).")
    episode_videos_dir = artifact_run_dir / "videos"
    logging.info("Collection artifacts directory: %s", artifact_run_dir)
    logging.info(
        "Episode MP4 output: %s | save_episode_mp4=%s | save_failed_attempt_mp4=%s",
        episode_videos_dir,
        bool(args.save_episode_mp4),
        bool(args.save_failed_attempt_mp4),
    )
    logging.info("Dataset rotation convention: stored frames rotated by 180 deg to match LeRobot LIBERO processing.")
    logging.info(
        "Teacher profile: clean scripted relative-control teacher | explicit drop and short open-gripper release confirmation before success save."
    )
    logging.info(
        "Layout workspace: %.2f x %.2f m centered at (%.3f, %.3f) | "
        "cube centers x=[%.4f, %.4f] y=[%.4f, %.4f] | "
        "bin centers x=[%.4f, %.4f] y=[%.4f, %.4f]",
        float(args.workspace_width_m),
        float(args.workspace_height_m),
        float(args.workspace_center_x),
        float(args.workspace_center_y),
        float(args.layout_cube_x_min),
        float(args.layout_cube_x_max),
        float(args.layout_cube_y_min),
        float(args.layout_cube_y_max),
        float(args.layout_bin_x_min),
        float(args.layout_bin_x_max),
        float(args.layout_bin_y_min),
        float(args.layout_bin_y_max),
    )
    logging.info(
        "Layout randomization mode: %s | uniform_max_candidates=%d",
        str(args.layout_randomization_mode),
        int(args.layout_uniform_max_candidates),
    )
    logging.info(
        "Domain randomization: enabled=%s | lighting=%s | cube_color_jitter=%.4f | table_color_jitter=%.4f",
        bool(args.domain_rand),
        bool(args.dr_lighting),
        float(args.dr_color_jitter),
        float(args.dr_table_color_jitter),
    )

    parent_tokens = sys.argv[1:]
    if _run_parallel_collection_parent(args=args, parent_argv_tokens=parent_tokens, artifact_run_dir=artifact_run_dir):
        return

    dataset_root = Path(args.root).expanduser().resolve() / str(args.repo_id)
    dataset_root_resolved = dataset_root.resolve()
    if dataset_root.exists():
        if not bool(args.overwrite):
            raise FileExistsError(f"Dataset path exists: {dataset_root}. Use --overwrite true or choose another --repo-id.")
        shutil.rmtree(dataset_root)

    attempt_log_path = artifact_run_dir / "attempts.jsonl"
    summary_path = artifact_run_dir / "summary.json"
    if args.save_episode_mp4 or args.save_failed_attempt_mp4:
        episode_videos_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = make_env_config(
        "libero",
        task=args.suite,
        camera_name="agentview_image,robot0_eye_in_hand_image",
        control_mode="relative",
        fps=args.fps,
        episode_length=args.max_steps_per_episode,
        observation_width=args.observation_width,
        observation_height=args.observation_height,
        robot=args.robot,
        init_states=args.init_states,
    )
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False, trust_remote_code=False)
    dataset = None

    try:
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
                "Configured LIBERO wrapper for SmolVLA collection | task_id=%d terminate_on_success=%s auto_reset_on_termination=%s",
                int(tid),
                False,
                False,
            )
        logging.info(
            "Collector LIBERO wrapper mode: terminate_on_success=%s auto_reset_on_termination=%s",
            False,
            False,
        )
        task_ids = sorted(int(x) for x in suite_envs.keys())
        if not task_ids:
            raise RuntimeError(f"No task ids found for suite '{args.suite}'.")
        if args.task_mode == "fixed" and args.fixed_task_id is None:
            raise ValueError("--fixed-task-id is required when --task-mode=fixed.")
        if args.task_mode == "balanced_random" and int(args.num_episodes) % int(len(task_ids)) != 0:
            raise ValueError("--task-mode balanced_random requires --num-episodes to be divisible by the number of task ids.")

        sample_env = suite_envs[task_ids[0]]
        sample_obs, _ = sample_env.reset(seed=args.seed)
        main_h, main_w = np.asarray(sample_obs["pixels"]["image"][0]).shape[:2]
        wrist_h, wrist_w = np.asarray(sample_obs["pixels"]["image2"][0]).shape[:2]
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

        collector = SmolVLAUR5SortingCollector(args)
        structured_scenarios_enabled = (
            args.layout_rand and str(args.layout_randomization_mode).strip().lower() == "scenario"
        )
        scenario_target_names = _layout_scenario_names_for_args(args) if structured_scenarios_enabled else []
        source_zone_forcing_enabled = (
            args.layout_rand
            and str(args.layout_source_zone_policy) != "none"
            and "uniform_table_source_zone" in scenario_target_names
        )
        source_zone_target_names = (
            _layout_source_zone_names_for_args(args)
            if source_zone_forcing_enabled
            else []
        )
        rng = random.Random(args.seed)

        total_attempts = 0
        saved_episodes = 0
        successful_rollouts = 0
        per_task_saved_counts: dict[int, int] = collections.Counter()
        per_task_scenario_saved_counts: collections.Counter[tuple[int, str]] = collections.Counter()
        per_task_source_zone_saved_counts: collections.Counter[tuple[int, str]] = collections.Counter()
        scenario_attempt_counts: collections.Counter[str] = collections.Counter()
        source_zone_attempt_counts: collections.Counter[str] = collections.Counter()
        scenario_saved_counts: collections.Counter[str] = collections.Counter()
        source_distance_saved_counts: collections.Counter[str] = collections.Counter()
        source_zone_saved_counts: collections.Counter[str] = collections.Counter()
        curriculum_split_saved_counts: collections.Counter[str] = collections.Counter()
        per_task_target = int(args.num_episodes) // int(len(task_ids)) if args.task_mode == "balanced_random" else None
        if scenario_target_names:
            logging.info(
                "Layout scenario policy: %s | target_scenarios=%d | names=%s",
                str(args.layout_scenario_policy),
                len(scenario_target_names),
                ",".join(scenario_target_names),
            )
        if source_zone_target_names:
            logging.info(
                "Layout source-zone policy: %s | applies_to=uniform_table_source_zone | target_zones=%d | names=%s",
                str(args.layout_source_zone_policy),
                len(source_zone_target_names),
                ",".join(source_zone_target_names),
            )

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
            requested_layout_scenario = ""
            requested_source_zone = ""
            if args.layout_rand and scenario_target_names:
                scenario_policy = str(args.layout_scenario_policy)
                if scenario_policy == "balanced_cycle":
                    requested_layout_scenario = _select_balanced_layout_scenario(
                        scenario_names=scenario_target_names,
                        per_task_scenario_saved_counts=per_task_scenario_saved_counts,
                        task_id=task_id,
                        saved_episodes=saved_episodes,
                    )
                elif scenario_policy == "seed_cycle":
                    requested_layout_scenario = scenario_target_names[int(saved_episodes) % len(scenario_target_names)]
                elif scenario_policy == "random":
                    requested_layout_scenario = rng.choice(scenario_target_names)
            if args.layout_rand and source_zone_target_names:
                source_zone_policy = str(args.layout_source_zone_policy)
                if source_zone_policy == "balanced_cycle":
                    requested_source_zone = _select_balanced_source_zone(
                        source_zone_names=source_zone_target_names,
                        per_task_source_zone_saved_counts=per_task_source_zone_saved_counts,
                        task_id=task_id,
                        saved_episodes=saved_episodes,
                    )
                elif source_zone_policy == "seed_cycle":
                    requested_source_zone = source_zone_target_names[int(saved_episodes) % len(source_zone_target_names)]
                elif source_zone_policy == "random":
                    requested_source_zone = rng.choice(source_zone_target_names)
            if requested_source_zone and requested_layout_scenario != "uniform_table_source_zone":
                requested_source_zone = ""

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

                args._forced_layout_scenario_name = requested_layout_scenario
                args._forced_source_zone_name = requested_source_zone
                try:
                    result = collector.collect_episode(vec_env=vec_env, task_id=task_id, seed=seed)
                except RuntimeError as exc:
                    result = RolloutResult(
                        frames=[],
                        success=False,
                        steps=0,
                        reason=f"collector_runtime_error:{type(exc).__name__}:{exc}",
                        task_text="",
                        task_id=int(task_id),
                        seed=int(seed),
                        open_cmd=float(args.open_gripper_cmd),
                        close_cmd=float(args.close_gripper_cmd),
                        applied_delay_steps=0,
                        applied_noise_std=0.0,
                        layout_meta={
                            "requested_layout_scenario": requested_layout_scenario,
                            "requested_source_table_zone": requested_source_zone,
                            "scenario_name": "layout_sampling_error",
                            "seed_hint": int(seed),
                        },
                    )
                actual_curriculum_split = str(result.layout_meta.get("curriculum_split_label", "unspecified"))
                scenario_name = str(result.layout_meta.get("scenario_name", "unknown"))
                source_distance_bucket = str(result.layout_meta.get("source_distance_bucket", "unknown"))
                source_zone = str(result.layout_meta.get("source_table_zone", "unknown"))
                if scenario_name not in {"unknown", "layout_sampling_error"}:
                    scenario_attempt_counts[scenario_name] += 1
                if source_zone != "unknown":
                    source_zone_attempt_counts[source_zone] += 1
                video_path: Path | None = None

                if not result.frames:
                    logging.info(
                        "Skipping attempt task_id=%d seed=%d | reason=%s",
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

                if result.success or args.save_failed:
                    for frame in result.frames:
                        dataset.add_frame(frame)
                    dataset.save_episode(parallel_encoding=False)
                    saved_episodes += 1
                    per_task_saved_counts[int(task_id)] += 1
                    per_task_scenario_saved_counts[(int(task_id), scenario_name)] += 1
                    per_task_source_zone_saved_counts[(int(task_id), source_zone)] += 1
                    scenario_saved_counts[scenario_name] += 1
                    source_distance_saved_counts[source_distance_bucket] += 1
                    source_zone_saved_counts[source_zone] += 1
                    curriculum_split_saved_counts[actual_curriculum_split] += 1
                    if result.success:
                        successful_rollouts += 1
                    episode_saved = True

                    if args.save_episode_mp4:
                        suffix = "success" if result.success else "failed"
                        video_name = f"episode_{saved_episodes:05d}_task{task_id:03d}_seed{seed}_{suffix}.mp4"
                        video_path = episode_videos_dir / video_name
                        _write_episode_mp4(
                            frames=result.frames,
                            out_path=video_path,
                            fps=args.fps,
                            view=args.episode_video_view,
                            rotate_deg=int(args.camera_rotate_deg),
                        )

                    logging.info(
                        "Saved episode %d/%d | task_id=%d | seed=%d | steps=%d | success=%s | reason=%s",
                        saved_episodes,
                        args.num_episodes,
                        task_id,
                        seed,
                        result.steps,
                        bool(result.success),
                        result.reason,
                    )
                    if requested_layout_scenario and scenario_name != requested_layout_scenario:
                        logging.warning(
                            "Requested layout scenario %s but saved scenario %s | task_id=%d seed=%d",
                            requested_layout_scenario,
                            scenario_name,
                            task_id,
                            seed,
                        )
                    if requested_source_zone and source_zone != requested_source_zone:
                        logging.warning(
                            "Requested source table zone %s but saved zone %s | task_id=%d seed=%d",
                            requested_source_zone,
                            source_zone,
                            task_id,
                            seed,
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
                                "saved_to_dataset": True,
                                "saved_episode_index": saved_episodes,
                                "status": "saved_success" if result.success else "saved_failed",
                                "success": bool(result.success),
                                "reason": result.reason,
                                "steps": int(result.steps),
                                "num_frames": len(result.frames),
                                "task_text": result.task_text,
                                "layout_meta": result.layout_meta,
                                "open_cmd": float(result.open_cmd),
                                "close_cmd": float(result.close_cmd),
                                "video_path": str(video_path) if video_path is not None else None,
                            },
                        )
                    break

                if args.save_failed_attempt_mp4:
                    video_name = f"attempt_{total_attempts:06d}_task{task_id:03d}_seed{seed}_failed.mp4"
                    video_path = episode_videos_dir / video_name
                    _write_episode_mp4(
                        frames=result.frames,
                        out_path=video_path,
                        fps=args.fps,
                        view=args.episode_video_view,
                        rotate_deg=int(args.camera_rotate_deg),
                    )

                logging.info(
                    "Retrying task_id=%d (try %d/%d) | seed=%d | reason=%s",
                    task_id,
                    local_try + 1,
                    args.max_attempts_per_episode,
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
                            "status": "retry",
                            "success": False,
                            "reason": result.reason,
                            "steps": int(result.steps),
                            "num_frames": len(result.frames),
                            "task_text": result.task_text,
                            "layout_meta": result.layout_meta,
                            "open_cmd": float(result.open_cmd),
                            "close_cmd": float(result.close_cmd),
                            "video_path": str(video_path) if video_path is not None else None,
                        },
                    )

            if not episode_saved:
                logging.warning(
                    "Failed to collect a saved episode for task_id=%d after %d attempts. Moving on.",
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
        summary_path.write_text(
            json.dumps(
                {
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "repo_id": args.repo_id,
                    "dataset_target": str(args.dataset_target),
                    "dataset_contract": str(args.dataset_contract),
                    "smolvla_training_compatible": True,
                    "suite": args.suite,
                    "episodes_saved": saved_episodes,
                    "attempts": total_attempts,
                    "successful_rollouts": successful_rollouts,
                    "success_rate": success_rate,
                    "dataset_root": str(dataset_root),
                    "artifacts_dir": str(artifact_run_dir),
                    "episode_videos_dir": str(episode_videos_dir),
                    "save_episode_mp4": bool(args.save_episode_mp4),
                    "save_failed_attempt_mp4": bool(args.save_failed_attempt_mp4),
                    "episode_video_view": str(args.episode_video_view),
                    "camera_rotate_deg": int(args.camera_rotate_deg),
                    "layout_randomization_mode": str(args.layout_randomization_mode),
                    "layout_uniform_max_candidates": int(args.layout_uniform_max_candidates),
                    "layout_scenario_policy": str(args.layout_scenario_policy),
                    "layout_scenario_preset": str(args.layout_scenario_preset),
                    "scenario_target_names": list(scenario_target_names),
                    "layout_source_zone_policy": str(args.layout_source_zone_policy),
                    "layout_source_zone_forcing_enabled": bool(source_zone_forcing_enabled),
                    "layout_source_zone_forcing_scenario": (
                        "uniform_table_source_zone" if source_zone_forcing_enabled else ""
                    ),
                    "source_zone_target_names": list(source_zone_target_names),
                    "scenario_saved_counts": dict(sorted(scenario_saved_counts.items())),
                    "scenario_attempt_counts": dict(sorted(scenario_attempt_counts.items())),
                    "source_distance_saved_counts": dict(sorted(source_distance_saved_counts.items())),
                    "source_zone_saved_counts": dict(sorted(source_zone_saved_counts.items())),
                    "source_zone_attempt_counts": dict(sorted(source_zone_attempt_counts.items())),
                    "curriculum_split_saved_counts": dict(sorted(curriculum_split_saved_counts.items())),
                    "per_task_saved_counts": {str(k): int(v) for k, v in sorted(per_task_saved_counts.items())},
                    "per_task_scenario_saved_counts": {
                        f"{task_id}:{scenario_name}": int(count)
                        for (task_id, scenario_name), count in sorted(per_task_scenario_saved_counts.items())
                    },
                    "per_task_source_zone_saved_counts": {
                        f"{task_id}:{source_zone}": int(count)
                        for (task_id, source_zone), count in sorted(per_task_source_zone_saved_counts.items())
                    },
                    "teacher_profile": "clean_scripted_pick_short_release_confirm",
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
            if bool(args.repair_dataset_consistency):
                repair = _repair_dataset_orphan_rows(dataset_root)
                logging.info("Dataset consistency repair: %s", repair)
        close_envs(envs)


if __name__ == "__main__":
    main()
