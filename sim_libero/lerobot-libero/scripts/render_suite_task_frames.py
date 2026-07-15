#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Render one visualization frame per LIBERO task.")
    ap.add_argument("--suite", default="libero_ur5_cube_sorting", help="LIBERO suite name")
    ap.add_argument("--robot", default="UR5e", help="Robot name used by the environment")
    ap.add_argument("--outdir", default="outputs/libero_task_frames", help="Output directory for PNG files")
    ap.add_argument("--camera-height", type=int, default=256)
    ap.add_argument("--camera-width", type=int, default=256)
    ap.add_argument("--settle-steps", type=int, default=5, help="Number of zero-action settle steps")
    return ap.parse_args()


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def main() -> None:
    args = parse_args()
    bench_dict = benchmark.get_benchmark_dict()
    if args.suite not in bench_dict:
        raise ValueError(f"Unknown suite '{args.suite}'. Available: {sorted(bench_dict.keys())}")

    suite = bench_dict[args.suite]()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[info] Rendering {suite.get_num_tasks()} tasks from suite '{args.suite}' into {outdir}")

    for task_id in range(suite.get_num_tasks()):
        task = suite.get_task(task_id)
        bddl_path = suite.get_task_bddl_file_path(task_id)
        init_states = suite.get_task_init_states(task_id)
        if len(init_states) == 0:
            raise RuntimeError(f"Task {task_id} ({task.name}) has no init states.")

        env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            robots=[args.robot],
            camera_heights=args.camera_height,
            camera_widths=args.camera_width,
        )
        env.reset()
        obs = env.set_init_state(init_states[0])
        for _ in range(max(0, args.settle_steps)):
            obs, _, _, _ = env.step([0.0] * 7)

        rgb = _to_uint8_rgb(obs["agentview_image"])
        filename = f"{task_id:03d}_{task.name}.png"
        imageio.imwrite(outdir / filename, rgb)
        env.close()
        print(f"[ok] task_id={task_id:03d} -> {filename}")

    print("[ok] Rendering completed.")


if __name__ == "__main__":
    main()
