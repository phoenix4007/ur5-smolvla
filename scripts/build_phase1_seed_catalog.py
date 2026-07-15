#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from lerobot.envs.factory import make_env, make_env_config
from lerobot.envs.utils import close_envs
from lerobot.scripts import lerobot_record_ur5_cube_sorting as collector_mod


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build balanced Phase 1 train/val/test seed lists.")
    parser.add_argument("--suite", default="libero_ur5_cube_sorting")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--seed-start", type=int, default=43)
    parser.add_argument("--seed-end", type=int, default=4000)
    parser.add_argument("--catalog-dir", required=True)
    parser.add_argument("--train-max-episodes", type=int, default=480)
    parser.add_argument("--val-max-episodes", type=int, default=80)
    parser.add_argument("--test-max-episodes", type=int, default=80)
    parser.add_argument("--train-seed-buffer", type=int, default=0)
    parser.add_argument("--val-seed-buffer", type=int, default=0)
    parser.add_argument("--test-seed-buffer", type=int, default=0)
    parser.add_argument("--train-max-per-signature", type=int, default=8)
    parser.add_argument("--val-max-per-signature", type=int, default=2)
    parser.add_argument("--test-max-per-signature", type=int, default=2)
    parser.add_argument("--robot", default="UR5e")
    parser.add_argument("--observation-width", type=int, default=256)
    parser.add_argument("--observation-height", type=int, default=256)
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
    parser.add_argument("--curriculum-split-modulus", type=int, default=5)
    parser.add_argument("--curriculum-split-train-buckets", default="0,1,2")
    parser.add_argument("--curriculum-split-val-buckets", default="3")
    parser.add_argument("--curriculum-split-test-buckets", default="4")
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def _build_collector_args(args: argparse.Namespace):
    collector_argv = [
        "lerobot_record_ur5_cube_sorting.py",
        "--suite", args.suite,
        "--task-mode", "fixed",
        "--fixed-task-id", str(args.task_id),
        "--num-episodes", "1",
        "--seed", str(args.seed_start),
        "--robot", args.robot,
        "--init-states", "false",
        "--layout-rand", "true",
        "--layout-curriculum-mode", "cubes_sweep",
        "--layout-curriculum-red-bin-x", str(args.layout_curriculum_red_bin_x),
        "--layout-curriculum-red-bin-y", str(args.layout_curriculum_red_bin_y),
        "--layout-curriculum-green-bin-x", str(args.layout_curriculum_green_bin_x),
        "--layout-curriculum-green-bin-y", str(args.layout_curriculum_green_bin_y),
        "--layout-curriculum-grid-x", str(args.layout_curriculum_grid_x),
        "--layout-curriculum-grid-y", str(args.layout_curriculum_grid_y),
        "--layout-curriculum-jitter", str(args.layout_curriculum_jitter),
        "--layout-curriculum-phase-stride", str(args.layout_curriculum_phase_stride),
        "--layout-curriculum-cube-stride", str(args.layout_curriculum_cube_stride),
        "--layout-curriculum-phase-tries", str(args.layout_curriculum_phase_tries),
        "--curriculum-split-modulus", str(args.curriculum_split_modulus),
        "--curriculum-split-train-buckets", str(args.curriculum_split_train_buckets),
        "--curriculum-split-val-buckets", str(args.curriculum_split_val_buckets),
        "--curriculum-split-test-buckets", str(args.curriculum_split_test_buckets),
        "--observation-width", str(args.observation_width),
        "--observation-height", str(args.observation_height),
        "--domain-rand", "false",
        "--teacher-action-disturbance", "false",
        "--balance-source-sides", "false",
    ]
    with patch.object(sys, "argv", collector_argv):
        collector_args = collector_mod.parse_args()

    bool_fields = [
        "init_states",
        "auto_swap_gripper",
        "save_failed",
        "push_to_hub",
        "overwrite",
        "save_episode_mp4",
        "save_failed_attempt_mp4",
        "write_attempt_log_jsonl",
        "write_collector_log_file",
        "log_randomization_stats",
        "verify_seed_behavior",
        "verify_layout_coverage",
        "analysis_only",
        "layout_rand",
        "balance_source_sides",
        "author_temporal_ensemble",
        "strict_release_check",
        "maintain_eef_orientation",
        "parallel_video_encoding",
        "repair_dataset_consistency",
        "parallel_merge_shards",
        "cleanup_shard_datasets",
        "constant_seed_per_episode",
        "domain_rand",
        "dr_lighting",
        "teacher_action_disturbance",
    ]
    for name in bool_fields:
        setattr(collector_args, name, collector_mod.parse_bool(getattr(collector_args, name)))
    collector_args.curriculum_split_train_buckets = collector_mod.parse_int_csv(
        collector_args.curriculum_split_train_buckets
    )
    collector_args.curriculum_split_val_buckets = collector_mod.parse_int_csv(
        collector_args.curriculum_split_val_buckets
    )
    collector_args.curriculum_split_test_buckets = collector_mod.parse_int_csv(
        collector_args.curriculum_split_test_buckets
    )
    collector_args.seed_list = []
    return collector_args


def _round_robin_select(
    seed_map: dict[str, list[int]],
    max_episodes: int,
    max_per_signature: int,
) -> list[int]:
    selected: list[int] = []
    used_per_sig = {sig: 0 for sig in seed_map}
    ordered_sigs = sorted(seed_map)
    cursor = {sig: list(seeds) for sig, seeds in seed_map.items()}

    while len(selected) < int(max_episodes):
        progressed = False
        for sig in ordered_sigs:
            if used_per_sig[sig] >= int(max_per_signature):
                continue
            if not cursor[sig]:
                continue
            selected.append(int(cursor[sig].pop(0)))
            used_per_sig[sig] += 1
            progressed = True
            if len(selected) >= int(max_episodes):
                break
        if not progressed:
            break
    return selected


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO), format="%(asctime)s | %(levelname)s | %(message)s")

    if args.seed_end < args.seed_start:
        raise ValueError("--seed-end must be >= --seed-start.")

    catalog_dir = Path(args.catalog_dir)
    catalog_dir.mkdir(parents=True, exist_ok=True)

    collector_args = _build_collector_args(args)
    collector = collector_mod.UR5SortingCollector(collector_args)

    env_cfg = make_env_config(
        "libero",
        task=args.suite,
        camera_name="agentview_image,robot0_eye_in_hand_image",
        observation_width=args.observation_width,
        observation_height=args.observation_height,
        obs_type="pixels_agent_pos",
        robot=args.robot,
        init_states=False,
        control_mode="relative",
    )

    envs = None
    try:
        envs = make_env(env_cfg, n_envs=1, use_async_envs=False, trust_remote_code=False)
        suite_envs = envs[args.suite]
        vec_env = suite_envs[int(args.task_id)]
        for sub_env in getattr(vec_env, "envs", []) or []:
            if hasattr(sub_env, "terminate_on_success"):
                setattr(sub_env, "terminate_on_success", False)
            if hasattr(sub_env, "auto_reset_on_termination"):
                setattr(sub_env, "auto_reset_on_termination", False)

        split_to_sig_to_seeds: dict[str, dict[str, list[int]]] = {
            "train": defaultdict(list),
            "val": defaultdict(list),
            "test": defaultdict(list),
            "other": defaultdict(list),
        }
        rows: list[dict[str, object]] = []

        for seed in range(int(args.seed_start), int(args.seed_end) + 1):
            _, _, meta = collector_mod._positions_for_seed(vec_env=vec_env, seed=seed, collector=collector)
            collector._annotate_curriculum_split_meta(meta)
            split = str(meta.get("curriculum_split_label", "other"))
            signature = str(meta.get("curriculum_cell_signature", ""))
            bucket = int(meta.get("curriculum_split_bucket", -1))
            split_to_sig_to_seeds.setdefault(split, defaultdict(list))[signature].append(int(seed))
            rows.append(
                {
                    "seed": int(seed),
                    "split": split,
                    "bucket": bucket,
                    "signature": signature,
                    "anchor_indices": meta.get("curriculum_anchor_indices", {}),
                }
            )
            if int(args.progress_every) > 0:
                scanned = int(seed - args.seed_start + 1)
                if scanned % int(args.progress_every) == 0:
                    logging.info(
                        "Catalog progress: scanned=%d/%d | signatures(train=%d,val=%d,test=%d) | seeds(train=%d,val=%d,test=%d)",
                        scanned,
                        int(args.seed_end - args.seed_start + 1),
                        len([sig for sig in split_to_sig_to_seeds["train"].keys() if sig]),
                        len([sig for sig in split_to_sig_to_seeds["val"].keys() if sig]),
                        len([sig for sig in split_to_sig_to_seeds["test"].keys() if sig]),
                        int(sum(len(v) for v in split_to_sig_to_seeds["train"].values())),
                        int(sum(len(v) for v in split_to_sig_to_seeds["val"].values())),
                        int(sum(len(v) for v in split_to_sig_to_seeds["test"].values())),
                    )

        selections = {
            "train": _round_robin_select(
                split_to_sig_to_seeds["train"],
                max_episodes=int(args.train_max_episodes + args.train_seed_buffer),
                max_per_signature=int(args.train_max_per_signature),
            ),
            "val": _round_robin_select(
                split_to_sig_to_seeds["val"],
                max_episodes=int(args.val_max_episodes + args.val_seed_buffer),
                max_per_signature=int(args.val_max_per_signature),
            ),
            "test": _round_robin_select(
                split_to_sig_to_seeds["test"],
                max_episodes=int(args.test_max_episodes + args.test_seed_buffer),
                max_per_signature=int(args.test_max_per_signature),
            ),
        }

        for split, seeds in selections.items():
            out_path = catalog_dir / f"{split}_seeds.txt"
            out_path.write_text("".join(f"{int(seed)}\n" for seed in seeds), encoding="utf-8")

        (catalog_dir / "catalog_rows.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )

        summary = {
            "suite": str(args.suite),
            "task_id": int(args.task_id),
            "seed_start": int(args.seed_start),
            "seed_end": int(args.seed_end),
            "scan_count": int(args.seed_end - args.seed_start + 1),
            "discovered_signatures": {
                split: len([sig for sig in sig_to_seeds.keys() if sig])
                for split, sig_to_seeds in split_to_sig_to_seeds.items()
            },
            "discovered_seed_counts": {
                split: int(sum(len(v) for v in sig_to_seeds.values()))
                for split, sig_to_seeds in split_to_sig_to_seeds.items()
            },
            "selected_seed_counts": {split: len(seeds) for split, seeds in selections.items()},
            "max_per_signature": {
                "train": int(args.train_max_per_signature),
                "val": int(args.val_max_per_signature),
                "test": int(args.test_max_per_signature),
            },
            "max_episodes": {
                "train": int(args.train_max_episodes),
                "val": int(args.val_max_episodes),
                "test": int(args.test_max_episodes),
            },
            "seed_buffer": {
                "train": int(args.train_seed_buffer),
                "val": int(args.val_seed_buffer),
                "test": int(args.test_seed_buffer),
            },
        }
        (catalog_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        logging.info("Catalog written to %s", str(catalog_dir))
        logging.info("Selected seeds | train=%d val=%d test=%d", len(selections["train"]), len(selections["val"]), len(selections["test"]))
        logging.info("Discovered signatures | train=%d val=%d test=%d", summary["discovered_signatures"]["train"], summary["discovered_signatures"]["val"], summary["discovered_signatures"]["test"])
    finally:
        if envs is not None:
            close_envs(envs)


if __name__ == "__main__":
    main()
