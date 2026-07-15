import argparse
import os
from pathlib import Path

import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def _get_suite(name: str):
    bench = benchmark.get_benchmark_dict()
    if name not in bench:
        raise ValueError(f"Unknown LIBERO suite '{name}'. Available: {', '.join(sorted(bench.keys()))}")
    return bench[name]()


def _make_env(task_bddl_file: str, robot: str, obs_h: int, obs_w: int):
    env = OffScreenRenderEnv(
        bddl_file_name=task_bddl_file,
        robots=[robot],
        camera_heights=obs_h,
        camera_widths=obs_w,
    )
    env.reset()
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial", help="Suite name (e.g., libero_spatial)")
    ap.add_argument("--robot", default="Panda", help="Robot name registered in robosuite (e.g., Panda, UR5e)")
    ap.add_argument("--num-states", type=int, default=50, help="Number of init states per task")
    ap.add_argument("--task-id", type=int, default=None, help="Optional single task id to regenerate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--output-root",
        default=None,
        help="Override init_states root. Defaults to get_libero_path('init_states').",
    )
    ap.add_argument("--obs-h", type=int, default=128)
    ap.add_argument("--obs-w", type=int, default=128)
    args = ap.parse_args()

    suite = _get_suite(args.suite)
    init_root = args.output_root or get_libero_path("init_states")
    init_root = os.path.abspath(os.path.expanduser(init_root))
    print(f"[info] Writing init states to: {init_root}")

    task_ids = [args.task_id] if args.task_id is not None else list(range(len(suite.tasks)))
    for task_id in task_ids:
        task = suite.get_task(task_id)
        task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = _make_env(task_bddl_file, args.robot, args.obs_h, args.obs_w)
        env.seed(args.seed)

        states = []
        for k in range(args.num_states):
            env.seed(args.seed + k)
            env.reset()
            states.append(env.get_sim_state().copy())

        env.close()
        states = torch.as_tensor(np.stack(states, axis=0))
        out_dir = Path(init_root) / task.problem_folder
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / task.init_states_file
        torch.save(states, out_path)
        print(f"[ok] task_id={task_id} file={out_path} shape={tuple(states.shape)}")


if __name__ == "__main__":
    main()
