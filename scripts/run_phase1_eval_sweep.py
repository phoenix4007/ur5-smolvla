#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def jsonable(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    return obj


def read_seed_file(path: Path, limit: int | None) -> list[int]:
    seeds: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        seeds.append(int(line))
        if limit is not None and len(seeds) >= limit:
            break
    return seeds


def parse_episode_summary(run_dir: Path) -> dict:
    runner_log = run_dir / "runner.log"
    if not runner_log.exists():
        raise FileNotFoundError(f"Missing runner.log: {runner_log}")
    lines = runner_log.read_text(encoding="utf-8").splitlines()
    for line in reversed(lines):
        marker = "Episode summary: "
        if marker in line:
            payload = line.split(marker, 1)[1].strip()
            return ast.literal_eval(payload)
    raise RuntimeError(f"Episode summary not found in {runner_log}")


def latest_child_dir(path: Path) -> Path:
    children = [p for p in path.iterdir() if p.is_dir()]
    if not children:
        raise RuntimeError(f"No run dir created under {path}")
    return max(children, key=lambda p: p.stat().st_mtime)


def run_one(
    *,
    workspace: Path,
    policy_path: str,
    outdir: Path,
    run_name: str,
    seed: int,
    args: argparse.Namespace,
) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python3",
        "-m",
        "lerobot.scripts.lerobot_eval_smolvla",
        "--policy-path",
        policy_path,
        "--env-type",
        "libero",
        "--libero-suite",
        args.libero_suite,
        "--libero-task-id",
        str(args.libero_task_id),
        "--camera-name",
        "agentview_image,robot0_eye_in_hand_image",
        "--control-mode",
        "relative",
        "--n-envs",
        "1",
        "--episode-length",
        str(args.episode_length),
        "--max-steps",
        str(args.max_steps),
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--outdir",
        str(outdir),
        "--run-name",
        run_name,
        "--print-every",
        str(args.print_every),
        "--robot",
        args.robot,
        "--init-states",
        "false",
        "--collector-layout-rand",
        "true",
        "--collector-layout-curriculum-mode",
        "cubes_sweep",
        "--collector-layout-red-bin-x",
        "-0.20",
        "--collector-layout-red-bin-y",
        "-0.04",
        "--collector-layout-green-bin-x",
        "0.00",
        "--collector-layout-green-bin-y",
        "-0.04",
        "--collector-layout-grid-x",
        "14",
        "--collector-layout-grid-y",
        "10",
        "--collector-layout-jitter",
        "0.004",
        "--collector-layout-phase-stride",
        "1",
        "--collector-layout-cube-stride",
        "19",
    ]
    if args.amp:
        cmd.append("--amp")
    if args.record_video:
        cmd.extend(
            [
                "--record-video",
                "--video-camera",
                "agentview_image",
                "--video-fps",
                str(args.video_fps),
                "--video-rotate",
                str(args.video_rotate),
            ]
        )

    log_path = outdir / f"{run_name}.log"
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.run(
            cmd,
            cwd=workspace,
            env=os.environ.copy(),
            stdout=logf,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed for {run_name}; see {log_path}")

    run_dir = latest_child_dir(outdir)
    summary = parse_episode_summary(run_dir)
    total_reward = float(summary["total_reward"][0])
    done = bool(summary["done"][0])
    steps = int(summary["steps"])
    return {
        "seed": seed,
        "run_name": run_name,
        "outdir": str(outdir),
        "run_dir": str(run_dir),
        "log_path": str(log_path),
        "jsonl_path": summary["jsonl_path"],
        "video_path": summary["video_path"],
        "steps": steps,
        "done": done,
        "total_reward": total_reward,
        "success": total_reward > 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, default=Path("/workspace"))
    ap.add_argument("--checkpoint-root", type=Path, required=True)
    ap.add_argument("--checkpoint-steps", default="2000,4000,6000,8000")
    ap.add_argument("--val-seed-file", type=Path, required=True)
    ap.add_argument("--test-seed-file", type=Path, required=True)
    ap.add_argument("--val-count", type=int, default=32)
    ap.add_argument("--test-count", type=int, default=32)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--libero-suite", default="libero_ur5_cube_sorting")
    ap.add_argument("--libero-task-id", type=int, default=0)
    ap.add_argument("--robot", default="UR5e")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--episode-length", type=int, default=250)
    ap.add_argument("--max-steps", type=int, default=250)
    ap.add_argument("--print-every", type=int, default=100)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--record-video", action="store_true")
    ap.add_argument("--video-fps", type=int, default=20)
    ap.add_argument("--video-rotate", type=int, default=180)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    ckpt_steps = [int(x.strip()) for x in args.checkpoint_steps.split(",") if x.strip()]
    val_seeds = read_seed_file(args.val_seed_file, args.val_count)
    test_seeds = read_seed_file(args.test_seed_file, args.test_count)

    manifest = {
        "checkpoint_steps": ckpt_steps,
        "val_seeds": val_seeds,
        "test_seeds": test_seeds,
        "args": jsonable(vars(args)),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    all_rows: list[dict] = []
    for step in ckpt_steps:
        policy_path = str(args.checkpoint_root / f"{step:06d}" / "pretrained_model")
        for split_name, seeds in (("val", val_seeds), ("test", test_seeds)):
            split_root = args.out_root / f"{step:06d}" / split_name
            split_root.mkdir(parents=True, exist_ok=True)
            for i, seed in enumerate(seeds, start=1):
                seed_root = split_root / f"seed_{seed}"
                run_name = f"{split_name}_seed_{seed}"
                result_path = seed_root / "result.json"
                if args.skip_existing and result_path.exists():
                    row = json.loads(result_path.read_text(encoding="utf-8"))
                    all_rows.append(row)
                    print(f"[skip] ckpt={step:06d} split={split_name} seed={seed}")
                    continue
                print(f"[eval] ckpt={step:06d} split={split_name} seed={seed} ({i}/{len(seeds)})", flush=True)
                row = run_one(
                    workspace=args.workspace,
                    policy_path=policy_path,
                    outdir=seed_root,
                    run_name=run_name,
                    seed=seed,
                    args=args,
                )
                row.update({"checkpoint_step": step, "split": split_name})
                seed_root.mkdir(parents=True, exist_ok=True)
                result_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
                all_rows.append(row)

            split_rows = [r for r in all_rows if r["checkpoint_step"] == step and r["split"] == split_name]
            success_count = sum(1 for r in split_rows if r["success"])
            summary = {
                "checkpoint_step": step,
                "split": split_name,
                "episodes": len(split_rows),
                "successes": success_count,
                "success_rate": (success_count / len(split_rows)) if split_rows else 0.0,
                "avg_total_reward": (sum(r["total_reward"] for r in split_rows) / len(split_rows)) if split_rows else 0.0,
                "avg_steps": (sum(r["steps"] for r in split_rows) / len(split_rows)) if split_rows else 0.0,
                "successful_seeds": [r["seed"] for r in split_rows if r["success"]],
            }
            (split_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = args.out_root / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "checkpoint_step",
                "split",
                "seed",
                "success",
                "total_reward",
                "steps",
                "done",
                "run_dir",
                "video_path",
                "jsonl_path",
                "log_path",
            ],
        )
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    final_summary: dict[str, dict[str, dict]] = {}
    for step in ckpt_steps:
        step_key = f"{step:06d}"
        final_summary[step_key] = {}
        for split_name in ("val", "test"):
            summary_path = args.out_root / step_key / split_name / "summary.json"
            final_summary[step_key][split_name] = json.loads(summary_path.read_text(encoding="utf-8"))
    (args.out_root / "final_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(json.dumps(final_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
