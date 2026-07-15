# Tri-Color Cube Sorting Workflow

This suite is the simpler three-object version of the sorting setup:

- task id `0`: pick the red cube and place it in the red bin
- task id `1`: pick the green cube and place it in the green bin
- task id `2`: pick the blue cube and place it in the blue bin

The collector defaults to `--init-states false`; the BDDL files provide a valid reset layout, then the collector replaces it after reset with a seeded, continuous-uniform procedural layout.

The default `--layout-randomization-mode uniform` samples every cube and bin center independently over its full legal rectangle. It rejects the complete candidate only when footprint, spacing, reach, or task-validity constraints fail. It does not use a grid, named source zones, mirroring, scenario cycling, or edge/corner anchors. The old structured generator remains available only with `--layout-randomization-mode scenario` for deliberate stress testing; do not use that mode for the primary training dataset.

## Workspace

The SmolVLA collector exposes a rectangular placement workspace:

- default footprint: `0.54 m x 0.50 m`
- default center: `x=-0.11`, `y=-0.06`
- derived cube-center bounds: `x=[-0.3515, 0.1315]`, `y=[-0.2815, 0.1615]`
- derived bin-center bounds: `x=[-0.3050, 0.0850]`, `y=[-0.2350, 0.1150]`

The derived bounds subtract cube/bin half extents so the object footprint stays inside the requested workspace.

## Environment Check

From the repo root:

```bash
export MUJOCO_GL=egl
export PYTHONPATH=$PWD/sim_libero/lerobot-libero:$PWD/lerobot/src

python3 -m py_compile \
  lerobot/src/lerobot/scripts/lerobot_record_ur5_cube_sorting.py \
  lerobot/src/lerobot/scripts/lerobot_record_ur5_cube_sorting_streamlined.py \
  lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py \
  lerobot/src/lerobot/envs/libero.py \
  sim_libero/lerobot-libero/libero/libero/envs/problems/tri_color_cube_sorting_manipulation.py

PYTHONPATH=$PWD/lerobot/src \
python3 lerobot/tests/test_lerobot_randomize_tri_color_layout.py -v
```

The randomization test samples hundreds of constrained layouts, verifies deterministic replay for a fixed seed, checks all spacing constraints, confirms occupancy of all nine coarse table regions, and fails if the distribution collapses to corners.

After a smoke or full collection, audit the accepted layouts against an independently sampled constrained-uniform reference:

```bash
PYTHONPATH=$PWD/lerobot/src \
python3 scripts/audit_tri_color_randomization.py \
  --attempts outputs/tri_color_collection_artifacts/<run>/attempts.jsonl \
  --summary outputs/tri_color_collection_artifacts/<run>/summary.json \
  --reference-layouts 5000 \
  --output-json outputs/tri_color_collection_artifacts/<run>/randomization_audit.json
```

Position randomization and domain randomization are separate. Keep domain randomization disabled for an initial simulation-only baseline. For robustness testing or sim-to-real training, add a second dataset with modest physics and appearance variation:

```bash
  --domain-rand true \
  --dr-lighting true \
  --dr-color-jitter 0.03 \
  --dr-table-color-jitter 0.03
```

Do not use large color jitter: cube and bin color is part of the task semantics.

## Recommended Smoke Collection

Run this before a long collection and inspect all 27 MP4s:

```bash
export MUJOCO_GL=egl
export PYTHONPATH=$PWD/sim_libero/lerobot-libero:$PWD/lerobot/src

python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting_streamlined \
  --repo-id local/tri_color_uniform_smoke_27 \
  --root outputs/lerobot_datasets \
  --suite tri_color_cube_sorting \
  --num-episodes 27 \
  --num-collector-workers 1 \
  --task-mode balanced_random \
  --seed 7052026 \
  --init-states false \
  --layout-rand true \
  --layout-randomization-mode uniform \
  --layout-uniform-max-candidates 5000 \
  --workspace-width-m 0.54 \
  --workspace-height-m 0.50 \
  --workspace-center-x -0.11 \
  --workspace-center-y -0.06 \
  --save-episode-mp4 true \
  --episode-video-view side_by_side \
  --overwrite true
```

## Collect One Task

Example: collect only red-cube sorting.

```bash
export MUJOCO_GL=egl
export PYTHONPATH=$PWD/sim_libero/lerobot-libero:$PWD/lerobot/src

python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting_streamlined \
  --repo-id local/tri_color_red_100ep \
  --root outputs/lerobot_datasets \
  --suite tri_color_cube_sorting \
  --num-episodes 100 \
  --task-mode fixed \
  --fixed-task-id 0 \
  --seed 0 \
  --init-states false \
  --layout-rand true \
  --layout-randomization-mode uniform \
  --layout-uniform-max-candidates 5000 \
  --workspace-width-m 0.54 \
  --workspace-height-m 0.50 \
  --workspace-center-x -0.11 \
  --workspace-center-y -0.06 \
  --overwrite true
```

Use `--fixed-task-id 1` for green or `--fixed-task-id 2` for blue.

## Evaluate the Latest Fine-Tune Run

Seeds are arbitrary integer RNG keys; their magnitude has no special meaning. The
collection base seed `7052026` was a date-style mnemonic, and the 150 saved training
layouts actually used seeds `7052027` through `7052176`. Reusing those layouts would
measure in-sample replay, not held-out generalization.

Run this command from the host while `lerobot-ur5sim` is running. It evaluates all
three tasks on 20 predeclared validation seeds (`1000` through `1019`) that are
disjoint from every local tri-color collection. It applies the same validation set
to every checkpoint in `outputs/tri_train_ep150`; the latest checkpoint is `018000`
and runs last. Keep this range reserved for validation and never add it to a training
dataset.

```bash
docker exec -it lerobot-ur5sim bash -lc '
set -e
cd /workspace
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/workspace/sim_libero/lerobot-libero/.libero
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

VAL_SEEDS=1000,1001,1002,1003,1004,1005,1006,1007,1008,1009,1010,1011,1012,1013,1014,1015,1016,1017,1018,1019

for CKPT in 002000 004000 006000 008000 010000 012000 014000 016000 018000; do
  EVAL_DIR="/workspace/outputs/eval_tri_train_ep150/validation/${CKPT}"
  if [ -f "${EVAL_DIR}/batch_summary.json" ] && \
     python3 -c "import json,sys; s=json.load(open(sys.argv[1])); raise SystemExit(0 if s.get(\"complete\") is True and s.get(\"expected_episodes\") == 60 else 1)" \
       "${EVAL_DIR}/batch_summary.json"; then
    echo "[skip complete] ${CKPT}"
    continue
  fi
  if [ -e "${EVAL_DIR}" ]; then
    echo "[partial output] inspect or move ${EVAL_DIR} before retrying" >&2
    exit 1
  fi

  python3 -m lerobot.scripts.lerobot_eval_smolvla \
    --policy-path "/workspace/outputs/tri_train_ep150/checkpoints/${CKPT}/pretrained_model" \
    --libero-suite tri_color_cube_sorting \
    --libero-task-ids all \
    --robot UR5e \
    --init-states false \
    --episode-length 250 \
    --seed-list "${VAL_SEEDS}" \
    --collector-layout-source seed \
    --record-video \
    --compact-output \
    --outdir "${EVAL_DIR}" \
    --no-export-prog
done
'
```

The loop is checkpoint-major and sequential. Each Python process loads one policy,
then runs task `0` on every seed, task `1` on every seed, and task `2` on every seed.
It writes its batch summary and exits only after all 60 task/seed episodes finish.
`set -e` stops the sweep instead of loading the next weights if an evaluation fails
or is interrupted. The command omits runner arguments already covered by the correct
defaults, including CUDA, cameras, image size, relative control, 10 FPS, and uniform
layout randomization.

The `250`-step evaluation horizon matches the command and evaluator default. Collection
may use the longer `360`-step cap for scripted demonstrations. Rerunning the shell command
skips checkpoints whose summary proves all 60 planned episodes completed. It stops on a
partial checkpoint directory so incomplete and new artifacts cannot mix.

This command evaluates `9 checkpoints x 3 tasks x 20 validation seeds = 540` episodes.
Because every checkpoint is compared on these seeds, use them for checkpoint selection,
not as the final test score. Reserve a second disjoint range such as `2000` through
`2019` for one final 60-episode run of the selected checkpoint only; do not sweep all
checkpoint weights on the test range.

Compact output creates only one meaningful directory per checkpoint and two artifact
subdirectories. There are no timestamp or per-episode directories:

```text
outputs/eval_tri_train_ep150/validation/
  002000/
    batch_summary.json
    episodes.jsonl
    run_meta.json
    runner.log
    rollouts/
      task0_seed1000.jsonl
      task1_seed1000.jsonl
      task2_seed1000.jsonl
    videos/
      task0_seed1000.mp4
      task1_seed1000.mp4
      task2_seed1000.mp4
```

Each MP4 is checked for existence and nonzero size before its episode is accepted.
Compact mode refuses a nonempty checkpoint directory so reruns cannot silently mix
old and new results. `batch_summary.json` includes overall, macro-average, and
per-task success rates, plus the exact completed task/seed schedule.

## Collect All Tasks

Use `balanced_random` when you want the same number of episodes per task. `--num-episodes` must be divisible by `3`.

```bash
export MUJOCO_GL=egl
export PYTHONPATH=$PWD/sim_libero/lerobot-libero:$PWD/lerobot/src

python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting_streamlined \
  --repo-id local/tri_color_all_900ep \
  --root outputs/lerobot_datasets \
  --suite tri_color_cube_sorting \
  --num-episodes 900 \
  --task-mode balanced_random \
  --seed 0 \
  --init-states false \
  --layout-rand true \
  --layout-randomization-mode uniform \
  --layout-uniform-max-candidates 5000 \
  --workspace-width-m 0.54 \
  --workspace-height-m 0.50 \
  --workspace-center-x -0.11 \
  --workspace-center-y -0.06 \
  --num-collector-workers 2 \
  --parallel-merge-shards true \
  --cleanup-shard-datasets true \
  --overwrite true
```

## Custom Workspace

For a smaller or shifted workspace, change the footprint and center:

```bash
python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting_streamlined \
  --repo-id local/tri_color_custom_workspace \
  --num-episodes 60 \
  --task-mode balanced_random \
  --layout-rand true \
  --layout-randomization-mode uniform \
  --layout-uniform-max-candidates 5000 \
  --workspace-width-m 0.50 \
  --workspace-height-m 0.44 \
  --workspace-center-x -0.12 \
  --workspace-center-y -0.05 \
  --overwrite true
```

For exact control, pass explicit center bounds; explicit bounds override the workspace-derived defaults:

```bash
python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting_streamlined \
  --repo-id local/tri_color_explicit_bounds \
  --num-episodes 60 \
  --task-mode balanced_random \
  --layout-rand true \
  --layout-randomization-mode uniform \
  --layout-uniform-max-candidates 5000 \
  --layout-cube-x-min -0.32 \
  --layout-cube-x-max 0.12 \
  --layout-cube-y-min -0.25 \
  --layout-cube-y-max 0.16 \
  --layout-bin-x-min -0.28 \
  --layout-bin-x-max 0.08 \
  --layout-bin-y-min -0.20 \
  --layout-bin-y-max 0.12 \
  --overwrite true
```

Episode MP4s are written under `outputs/tri_color_collection_artifacts/.../videos/`; the LeRobot dataset is written under `outputs/lerobot_datasets/<repo-id>/`.
