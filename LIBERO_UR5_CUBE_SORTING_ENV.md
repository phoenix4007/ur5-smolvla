# LIBERO UR5e Cube Sorting (4-Task Pipeline)

This is the current, aligned setup for `libero_ur5_cube_sorting` in this repo.

## Concurrent Gazebo and URSim

If you run Gazebo trace generation at the same time as URSim or real-robot replay, do not put them on the same ROS graph.

Use:

- Gazebo / LIBERO / policy runner: `ROS_DOMAIN_ID=11`
- URSim / real UR5 / replay: `ROS_DOMAIN_ID=77`

Verified Gazebo runner example:

```bash
docker exec -it lerobot-ur5sim bash

export ROS_DOMAIN_ID=11
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
cd /workspace

python3 /workspace/lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py \
  --policy-path /workspace/outputs/train_kaggle_task0/checkpoints/016000/pretrained_model \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 0 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --device cuda \
  --amp \
  --max-steps 5 \
  --print-every 1 \
  --ros-domain-id 11 \
  --gazebo-gui false \
  --gazebo-headless true \
  --action-trace-path /workspace/outputs/latest_policy_actions.jsonl \
  --export-prog \
  --export-prog-path /workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog
```

If a replay shell on `ROS_DOMAIN_ID=77` shows `GazeboSystem` under `ros2 control list_hardware_components`, you are on the wrong graph.

## Active tasks (exactly 4)

Task IDs are now fixed to:

1. `Pick the red cube closest to the robot and place it in the red bin`
2. `Pick the red cube farthest from the robot and place it in the red bin`
3. `Pick the green cube closest to the robot and place it in the green bin`
4. `Pick the green cube farthest from the robot and place it in the green bin`

Backed by:
- `sim_libero/lerobot-libero/libero/libero/benchmark/libero_suite_task_map.py`
- `sim_libero/lerobot-libero/libero/libero/bddl_files/libero_ur5_cube_sorting/tasks_info.txt`
- 4 BDDL files + 4 matching `.pruned_init` files

## 1) Regenerate suite files (optional, but recommended after edits)

```bash
cd /workspace/sim_libero/lerobot-libero
python3 scripts/generate_libero_ur5_cube_sorting_suite.py --task-count 4 --seed-base 2000
```

## 2) Randomized dataset collection (equal episodes per task)

Run from repo root on host:

```bash

PYTHONPATH=sim_libero/lerobot-libero:lerobot/src \
python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting \
  --repo-id libero_ur5_cube_sorting_4task_rand_v1 \
  --root outputs/lerobot_datasets \
  --suite libero_ur5_cube_sorting \
  --num-episodes 1600 \
  --num-collector-workers 1 \
  --fps 10 \
  --task-mode balanced_random \
  --seed 0 \
  --init-states false \
  --overwrite true \
  --save-failed false \
  --save-episode-mp4 true \
  --save-failed-attempt-mp4 false \
  --episode-video-view side_by_side \
  --camera-rotate-deg 0 \
  --write-attempt-log-jsonl true \
  --write-collector-log-file true \
  --episode-artifacts-root outputs/libero_collection_artifacts \
  --layout-rand true \
  --layout-mode-policy random \
  --layout-mirror-mode seed_toggle \
  --layout-rand-settle-steps 6 \
  --layout-post-settle-retries 8 \
  --layout-robot-relation-mode table_y_axis \
  --layout-robot-relation-min-gap 0.03 \
  --layout-min-bin-dist 0.18 \
  --layout-min-cube-dist 0.095 \
  --layout-min-cube-bin-dist 0.12 \
  --layout-max-bin-eef-dist 0.40 \
  --layout-max-cube-eef-dist 0.45 \
  --layout-max-source-cube-eef-dist 0.38 \
  --layout-max-target-bin-eef-dist 0.34 \
  --domain-rand true \
  --dr-lighting false \
  --dr-color-jitter 0.0 \
  --dr-table-color-jitter 0.0 \
  --dr-cube-friction-min 0.90 \
  --dr-cube-friction-max 1.05 \
  --dr-table-friction-min 0.55 \
  --dr-table-friction-max 0.75 \
  --dr-gripper-friction-min 0.95 \
  --dr-gripper-friction-max 1.20 \
  --dr-cube-mass-scale-min 0.95 \
  --dr-cube-mass-scale-max 1.05 \
  --teacher-action-disturbance false \
  --translation-action-scale 0.0160 \
  --motion-smoothing-alpha 0.12 \
  --motion-max-delta 0.24 \
  --motion-max-norm 0.80 \
  --motion-slowdown-radius-m 0.10 \
  --motion-deadband-m 0.0015 \
  --motion-step-size-m 0.014 \
  --cartesian-tolerance 0.0120 \
  --max-motion-steps 130 \
  --max-steps-per-episode 180
```

Notes:
- `balanced_random` guarantees equal saved episodes per task.
- `--num-episodes` must be divisible by number of tasks (4 here).
- `balanced_random` currently requires `--num-collector-workers 1` for strict equality.
- For collection commands, use `--camera-rotate-deg 0` if you want the saved artifact/debug MP4s to look upright. Dataset-root videos are stored separately with canonical 180deg rotation by the collector.

## 2b) One-task randomized dataset collection (task 3 example)

Use this when you want a true single-task dataset under the current active randomized collection contract.

Task `3` is:
- `Pick the green cube farthest from the robot and place it in the green bin`

```bash
PYTHONPATH=sim_libero/lerobot-libero:lerobot/src \
python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting \
  --repo-id dataset_task3_new \
  --root outputs/lerobot_datasets \
  --suite libero_ur5_cube_sorting \
  --num-episodes 880 \
  --num-collector-workers 1 \
  --fps 10 \
  --task-mode fixed \
  --fixed-task-id 3 \
  --seed 0 \
  --init-states false \
  --overwrite true \
  --save-failed false \
  --save-episode-mp4 true \
  --save-failed-attempt-mp4 false \
  --episode-video-view side_by_side \
  --camera-rotate-deg 0 \
  --write-attempt-log-jsonl true \
  --write-collector-log-file true \
  --episode-artifacts-root outputs/libero_collection_artifacts \
  --layout-rand true \
  --layout-curriculum-mode none \
  --layout-mode-policy random \
  --layout-mirror-mode seed_toggle \
  --layout-rand-settle-steps 6 \
  --layout-post-settle-retries 8 \
  --layout-robot-relation-mode table_y_axis \
  --layout-robot-relation-min-gap 0.03 \
  --layout-min-bin-dist 0.18 \
  --layout-min-cube-dist 0.095 \
  --layout-min-cube-bin-dist 0.12 \
  --layout-max-bin-eef-dist 0.40 \
  --layout-max-cube-eef-dist 0.45 \
  --layout-max-source-cube-eef-dist 0.38 \
  --layout-max-target-bin-eef-dist 0.34 \
  --domain-rand true \
  --dr-lighting false \
  --dr-color-jitter 0.0 \
  --dr-table-color-jitter 0.0 \
  --dr-cube-friction-min 0.90 \
  --dr-cube-friction-max 1.05 \
  --dr-table-friction-min 0.55 \
  --dr-table-friction-max 0.75 \
  --dr-gripper-friction-min 0.95 \
  --dr-gripper-friction-max 1.20 \
  --dr-cube-mass-scale-min 0.95 \
  --dr-cube-mass-scale-max 1.05 \
  --teacher-action-disturbance false \
  --translation-action-scale 0.0160 \
  --motion-smoothing-alpha 0.12 \
  --motion-max-delta 0.24 \
  --motion-max-norm 0.80 \
  --motion-slowdown-radius-m 0.10 \
  --motion-deadband-m 0.0015 \
  --motion-step-size-m 0.014 \
  --cartesian-tolerance 0.0120 \
  --max-motion-steps 180 \
  --max-steps-per-episode 180
```

Notes:
- This is the current one-task counterpart of the active 4-task randomized collector above.
- `--task-mode fixed --fixed-task-id 3` selects this task exclusively.
- `880` episodes is the current target for this dataset; adjust it explicitly when changing the collection budget.

## 2c) Controlled-randomness smoke gate (one task, fixed bins, cube sweep)

Use this only as a controlled-random smoke/debug gate before or after the full randomized command above.

```bash
PYTHONPATH=sim_libero/lerobot-libero:lerobot/src \
python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting \
  --repo-id tmp_curriculum_t0_smoke8 \
  --root outputs/lerobot_datasets \
  --suite libero_ur5_cube_sorting \
  --num-episodes 8 \
  --task-mode fixed \
  --fixed-task-id 0 \
  --seed 0 \
  --init-states false \
  --overwrite true \
  --save-failed false \
  --save-episode-mp4 false \
  --save-failed-attempt-mp4 false \
  --camera-rotate-deg 0 \
  --layout-rand true \
  --layout-curriculum-mode cubes_sweep \
  --layout-mirror-mode none \
  --layout-mode-policy seed_cycle \
  --layout-curriculum-red-bin-x -0.20 \
  --layout-curriculum-red-bin-y -0.04 \
  --layout-curriculum-green-bin-x 0.00 \
  --layout-curriculum-green-bin-y -0.04 \
  --layout-curriculum-grid-x 14 \
  --layout-curriculum-grid-y 10 \
  --layout-curriculum-jitter 0.004 \
  --layout-curriculum-phase-stride 1 \
  --layout-curriculum-cube-stride 19 \
  --layout-robot-relation-mode table_y_axis \
  --layout-robot-relation-min-gap 0.03 \
  --balance-source-sides false \
  --domain-rand false \
  --teacher-action-disturbance false \
  --max-steps-per-episode 220 \
  --max-motion-steps 130
```

Optional analysis-only check for deterministic seeds + fixed-bin spread:

```bash
PYTHONPATH=sim_libero/lerobot-libero:lerobot/src \
python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting \
  --repo-id tmp_curriculum_analysis \
  --root outputs/lerobot_datasets \
  --suite libero_ur5_cube_sorting \
  --task-mode fixed \
  --fixed-task-id 0 \
  --analysis-task-id 0 \
  --num-episodes 1 \
  --seed 0 \
  --init-states false \
  --analysis-only true \
  --log-randomization-stats true \
  --rand-stats-resets 12 \
  --verify-seed-behavior true \
  --layout-rand true \
  --layout-curriculum-mode cubes_sweep \
  --layout-mirror-mode none \
  --layout-mode-policy seed_cycle \
  --layout-robot-relation-mode table_y_axis \
  --layout-robot-relation-min-gap 0.03 \
  --balance-source-sides false \
  --domain-rand false \
  --teacher-action-disturbance false
```

## 3) Fine-tuning command (high-capacity setting that worked in debug)

Run inside container:

```bash
export MUJOCO_GL=egl
lerobot-train \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.use_peft=false \
  --policy.train_expert_only=false \
  --policy.input_features=null \
  --policy.output_features=null \
  --dataset.root=/workspace/outputs/lerobot_datasets/dataset_task0 \
  --dataset.repo_id=dataset_task0 \
  --batch_size=1 \
  --steps=40000 \
  --save_freq=2000 \
  --log_freq=50 \
  --eval_freq=0 \
  --num_workers=0 \
  --wandb.mode=offline \
  --output_dir=/workspace/outputs/train_laptop_task0 \
  --job_name=cube_sort_task0_train_laptop

```

Why this configuration:
- `train_expert_only=false` was required in strict overfit debugging.
- `batch_size=1` avoids OOM on ~6GB VRAM GPUs.

## 3b) SmolVLA one-task smoke overfit (controlled dataset)

```bash
docker exec -it lerobot-ur5sim bash -lc '
  set -e
  export MUJOCO_GL=egl
  export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src
  lerobot-train \
    --policy.path=HuggingFaceVLA/smolvla_libero \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --policy.use_peft=false \
    --policy.train_expert_only=false \
    --policy.input_features=null \
    --policy.output_features=null \
    --dataset.root=/workspace/outputs/lerobot_datasets/tmp_curriculum_t0_smoke8 \
    --dataset.repo_id=tmp_curriculum_t0_smoke8 \
    --batch_size=1 \
    --steps=1000 \
    --save_freq=500 \
    --log_freq=50 \
    --eval_freq=0 \
    --num_workers=0 \
    --wandb.mode=offline \
    --output_dir=/workspace/outputs/smolvla_curriculum_t0_smoke8_train \
    --job_name=smolvla_curriculum_t0_smoke8
'
```

Quick eval of the 1k checkpoint:

```bash
docker exec -it lerobot-ur5sim bash -lc '
  set -e
  export MUJOCO_GL=egl
  export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src
  lerobot-eval \
    --policy.path=/workspace/outputs/smolvla_curriculum_t0_smoke8_train/checkpoints/001000/pretrained_model \
    --policy.device=cuda \
    --policy.use_amp=false \
    --env.type=libero \
    --env.task=libero_ur5_cube_sorting \
    --env.task_ids=\"[0]\" \
    --env.robot=UR5e \
    --env.camera_name=agentview_image,robot0_eye_in_hand_image \
    --env.control_mode=relative \
    --env.observation_height=256 \
    --env.observation_width=256 \
    --env.fps=10 \
    --env.init_states=false \
    --env.episode_length=220 \
    --eval.n_episodes=2 \
    --eval.batch_size=2 \
    --output_dir=/workspace/outputs/eval_smolvla_curriculum_t0_smoke8_ckpt1000_n2
'
```

## 4) Recommended Eval: custom runner checkpoint sweep (all 4 tasks)

Use the custom runner for this project. It matches the UR5e + collector-layout contract used during collection and training.

```bash
docker exec -it lerobot-ur5sim bash -lc '
set -euo pipefail
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

CKPT_ROOT=lerobot-remote/checkpoint_pull_kaggle/outputs/train/20260326T133558875008Z/checkpoints
EVAL_ROOT=/workspace/outputs/kaggle_eval
CKPT_FROM=004000
CKPT_TO=012000
TASK_IDS=(0)
SEEDS=(0 43 73 148 269 333 487 555 698 748 801 905 1023 1053 1140 1175 1188 1274 1325 1458 1569 1635 1718 1895 1919 2025 2125 2235 100000 6959655)

mkdir -p "$EVAL_ROOT"

for ckpt_dir in $(find "$CKPT_ROOT" -maxdepth 1 -mindepth 1 -type d -name "[0-9][0-9][0-9][0-9][0-9][0-9]" | sort); do
  ckpt=$(basename "$ckpt_dir")
  step=$((10#$ckpt))
  if (( step < CKPT_FROM || step > CKPT_TO )); then
    continue
  fi

  model_dir="$ckpt_dir/pretrained_model"
  [ -f "$model_dir/config.json" ] || continue

  for task_id in "${TASK_IDS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      outdir="$EVAL_ROOT/$ckpt/task${task_id}"
      python3 -m lerobot.scripts.lerobot_eval_smolvla \
        --policy-path "$model_dir" \
        --env-type libero \
        --libero-suite libero_ur5_cube_sorting \
        --libero-task-id "$task_id" \
        --camera-name agentview_image,robot0_eye_in_hand_image \
        --observation-width 256 \
        --observation-height 256 \
        --robot UR5e \
        --init-states false \
        --control-mode relative \
        --fps 10 \
        --episode-length 250 \
        --max-steps 250 \
        --seed "$seed" \
        --device cuda \
        --outdir "$outdir" \
        --run-name "seed_${seed}" \
        --print-every 25 \
        --record-video \
        --video-camera agentview_image \
        --video-fps 10 \
        --video-rotate 180 \
        --collector-warmup-steps 1 \
        --collector-warmup-gripper-cmd -1.0 \
        --collector-layout-rand true \
        --collector-layout-curriculum-mode none \
        --collector-layout-red-bin-x -0.20 \
        --collector-layout-red-bin-y -0.04 \
        --collector-layout-green-bin-x 0.00 \
        --collector-layout-green-bin-y -0.04 \
        --collector-layout-grid-x 14 \
        --collector-layout-grid-y 10 \
        --collector-layout-jitter 0.004 \
        --collector-layout-phase-stride 1 \
        --collector-layout-cube-stride 19 \
        --collector-layout-phase-tries 96
    done
  done
done

## 6) LIBERO -> UR5 Gazebo replay command

This is the current best command for replaying the `train_laptop_task0` SmolVLA policy in Gazebo with the current bridge.

Verified checkpoint / seed:
- checkpoint: `outputs/train_laptop_task0/checkpoints/016000/pretrained_model`
- seed: `327`

```bash
docker exec lerobot-ur5sim bash -lc '
pkill -x gzclient || true
pkill -x gzserver || true

export ROS_DOMAIN_ID=11
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src:$PYTHONPATH

python3 /workspace/lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py \
  --policy-path /workspace/outputs/train_kaggle_task0/checkpoints/016000/pretrained_model \
  --device cuda \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 0 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --robot UR5e \
  --init-states false \
  --control-mode relative \
  --fps 10 \
  --observation-width 256 \
  --observation-height 256 \
  --episode-length 220 \
  --max-steps 220 \
  --collector-layout-source real \
  --command-source libero_next_joints \
  --startup-joints-mode libero_obs \
  --trajectory-time-sec 2.0 \
  --command-joint-tol-rad 0.02 \
  --init-settle-sec 2.0 \
  --ros-domain-id 11 \
  --auto-launch-gazebo \
  --gazebo-gui true \
  --gazebo-headless false \
  --restart-gazebo \
  --record-video \
  --record-gazebo-video \
  --record-comparison-video \
  --video-camera agentview_image \
  --video-fps 10 \
  --video-rotate 180 \
  --gazebo-video-rotate 0 \
  --gazebo-video-flip horizontal \
  --collector-warmup-steps 1 \
  --collector-warmup-gripper-cmd -1.0 \
  --collector-layout-rand true \
  --collector-layout-curriculum-mode none \
  --collector-layout-red-bin-x -0.20 \
  --collector-layout-red-bin-y -0.04 \
  --collector-layout-green-bin-x 0.00 \
  --collector-layout-green-bin-y -0.04 \
  --collector-layout-grid-x 14 \
  --collector-layout-grid-y 10 \
  --collector-layout-jitter 0.004 \
  --collector-layout-phase-stride 1 \
  --collector-layout-cube-stride 19 \
  --collector-layout-phase-tries 96 \
  --action-trace-path /workspace/outputs/latest_policy_actions.jsonl \
  --export-prog \
  --export-prog-path /workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog \
  --outdir /workspace/outputs/gazebo \
  --run-name task0_ckpt016000_seed327_tooldown_full \
  --print-every 10
```

Notes:
- `--command-source libero_next_joints` is the correct bridge mode for the current Gazebo replay path.
- `--ros-domain-id 11` keeps this Gazebo replay isolated from URSim / real-robot replay on domain `77`.
- `--trajectory-time-sec 2.0` is intentional. The default bridge timing is too aggressive for exact startup matching in Gazebo.
- `--command-joint-tol-rad 0.02` is also intentional. It captures the startup pose as soon as Gazebo is close enough instead of waiting until the arm drifts again.
- `--gazebo-video-flip horizontal` is the correct saved-video handedness for the current raw Gazebo camera path.
- The bridge now uses the corrected SmolVLA gripper convention internally:
  - policy `-1` -> close
  - policy `+1` -> open
- The Gazebo Robotiq coupler is now rotated so the tool points downward toward the table while the gripper front face still points toward the camera and both fingers remain visible left/right in `agentview`.
- Table height did not need further lowering for this fix. Verified finger-related URDF frames remain above the LIBERO-equivalent table plane at startup.
- Known-good successful runs with the corrected tool-down bridge:
  - `outputs/gazebo/task0_ckpt016000_seed327_tooldown_full_20260402_231203_1775171523658`
  - `outputs/gazebo/task0_ckpt016000_seed80085_tooldown_full_20260402_231727_1775171847677`
- Run outputs are stored under:
  - `outputs/gazebo/`
- The overwritten action trace for later real-UR5 execution is:
  - `outputs/latest_policy_actions.jsonl`
- Convert it to the new in-container `ur5_curobo_control` program format with:

```bash
docker exec -it lerobot-ur5sim bash -lc '
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
cd /workspace

ros2 run lerobot_smolvla_bridge export_policy_program \
  --actions-jsonl /workspace/outputs/latest_policy_actions.jsonl \
  --output-program /workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog \
  --step-time 0.1
'
```

That exporter now writes the real-robot program in the reference
`jointdelta(...)` format instead of dense `movetojoint(...)` lines, and it
only emits binary gripper transitions (`opengripper` / `closegripper`) when the
trace crosses a real open/close threshold.

## 5) Recommended Eval: best-checkpoint full seed sweep (all 4 tasks)

After the checkpoint sweep identifies the best checkpoint, run a larger seed spread on that one checkpoint only.

```bash
docker exec -it lerobot-ur5sim bash -lc '
set -euo pipefail
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

BEST_CKPT=012000
MODEL_DIR=lerobot-remote/checkpoint_pull_kaggle/outputs/train/20260326T133558875008Z/checkpoints/${BEST_CKPT}/pretrained_model
EVAL_ROOT=/workspace/outputs/kaggle_012000
TASK_IDS=(0 1 2 3)
SEEDS=(43 73 269 487 698 801 1023 1053 1140 1175 1188 1274 1499 1775 2027 4099 6969 10003 80085 100025 505378 700001 900001 1200003)

mkdir -p "$EVAL_ROOT"

for task_id in "${TASK_IDS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    outdir="$EVAL_ROOT/task${task_id}"
    python3 -m lerobot.scripts.lerobot_eval_smolvla \
      --policy-path "$MODEL_DIR" \
      --env-type libero \
      --libero-suite libero_ur5_cube_sorting \
      --libero-task-id "$task_id" \
      --camera-name agentview_image,robot0_eye_in_hand_image \
      --observation-width 256 \
      --observation-height 256 \
      --robot UR5e \
      --init-states false \
      --control-mode relative \
      --fps 10 \
      --video-max-seconds 5.0 \
      --episode-length 250 \
      --max-steps 250 \
      --seed "$seed" \
      --device cuda \
      --outdir "$outdir" \
      --run-name "seed_${seed}" \
      --print-every 25 \
      --record-video \
      --video-camera agentview_image \
      --video-fps 10 \
      --video-rotate 180 \
      --collector-warmup-steps 1 \
      --collector-warmup-gripper-cmd -1.0 \
      --collector-layout-rand true \
      --collector-layout-curriculum-mode none \
      --collector-layout-red-bin-x -0.20 \
      --collector-layout-red-bin-y -0.04 \
      --collector-layout-green-bin-x 0.00 \
      --collector-layout-green-bin-y -0.04 \
      --collector-layout-grid-x 14 \
      --collector-layout-grid-y 10 \
      --collector-layout-jitter 0.004 \
      --collector-layout-phase-stride 1 \
      --collector-layout-cube-stride 19 \
      --collector-layout-phase-tries 96
  done
done
'
```

Notes:
- This is `24` distributed seeds per task, i.e. `96` episodes total on the selected checkpoint.
- Replace `BEST_CKPT=016000` with the actual best checkpoint from the sweep.

## 6) Official LeRobot Eval (single task)

```bash
docker exec -it lerobot-ur5sim bash -lc '
  PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src \
  lerobot-eval \
    --policy.path=/workspace/outputs/train_cube_sort_4task_fullft/checkpoints/last/pretrained_model \
    --policy.device=cuda \
    --policy.use_amp=false \
    --env.type=libero \
    --env.task=libero_ur5_cube_sorting \
    --env.task_ids="[0]" \
    --env.robot=UR5e \
    --env.camera_name=agentview_image,robot0_eye_in_hand_image \
    --env.control_mode=relative \
    --env.init_states=false \
    --env.episode_length=200 \
    --env.observation_height=256 \
    --env.observation_width=256 \
    --env.fps=10 \
    --eval.n_episodes=20 \
    --eval.batch_size=1 \
    --output_dir=/workspace/outputs/eval_cube_sort_4task/task0 \
    --job_name=eval_cube_sort_4task_task0
'
```

## 7) Official LeRobot Eval (all 4 tasks)

```bash
docker exec -it lerobot-ur5sim bash -lc '
  PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src \
  lerobot-eval \
    --policy.path=/workspace/outputs/train_cube_sort_4task_fullft/checkpoints/last/pretrained_model \
    --policy.device=cuda \
    --policy.use_amp=false \
    --env.type=libero \
    --env.task=libero_ur5_cube_sorting \
    --env.task_ids="[0,1,2,3]" \
    --env.robot=UR5e \
    --env.camera_name=agentview_image,robot0_eye_in_hand_image \
    --env.control_mode=relative \
    --env.observation_height=256 \
    --env.observation_width=256 \
    --env.fps=10 \
    --env.init_states=false \
    --env.episode_length=200 \
    --eval.n_episodes=80 \
    --eval.batch_size=4 \
    --output_dir=/workspace/outputs/eval_cube_sort_4task/all_tasks \
    --job_name=eval_cube_sort_4task_all
'
```

## 8) Evaluate checkpoints while training is running (second terminal)

```bash
docker exec -it lerobot-ur5sim bash -lc '
  set -e
  TRAIN_DIR=/workspace/outputs/train_cube_sort_4task_fullft/checkpoints
  DONE_FILE=/workspace/outputs/eval_cube_sort_4task/.evaluated_checkpoints.txt
  mkdir -p /workspace/outputs/eval_cube_sort_4task
  touch "$DONE_FILE"

  while true; do
    for ckpt in $(find "$TRAIN_DIR" -maxdepth 1 -mindepth 1 -type d -name "0*" | sort); do
      model_dir="$ckpt/pretrained_model"
      if [ ! -f "$model_dir/config.json" ]; then
        continue
      fi
      if grep -Fxq "$ckpt" "$DONE_FILE"; then
        continue
      fi
      echo "Evaluating $ckpt"
      PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src \
      lerobot-eval \
        --policy.path="$model_dir" \
        --policy.device=cuda \
        --policy.use_amp=false \
        --env.type=libero \
        --env.task=libero_ur5_cube_sorting \
        --env.task_ids="[0,1,2,3]" \
        --env.robot=UR5e \
        --env.camera_name=agentview_image,robot0_eye_in_hand_image \
        --env.control_mode=relative \
        --env.init_states=false \
        --env.episode_length=200 \
        --eval.n_episodes=40 \
        --eval.batch_size=4 \
        --output_dir="/workspace/outputs/eval_cube_sort_4task/$(basename "$ckpt")" \
        --job_name="eval_$(basename "$ckpt")"
      echo "$ckpt" >> "$DONE_FILE"
    done
    sleep 120
  done
'
```

## 9) Post-training checkpoint sweep (auto-rank + best model)

Run this after training finishes. It evaluates every numeric checkpoint, writes a ranked summary, and prints the best checkpoint path.

```bash
docker exec -it lerobot-ur5sim bash -lc '
set -euo pipefail
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

CKPT_ROOT=/workspace/outputs/train_cube_sort/checkpoints
EVAL_ROOT=/workspace/outputs/eval_cube_sort_4task_ckpt_sweep
mkdir -p "$EVAL_ROOT"

for ckpt in $(find "$CKPT_ROOT" -mindepth 1 -maxdepth 1 -type d -name "[0-9][0-9][0-9][0-9][0-9][0-9]" | sort); do
  step=$(basename "$ckpt")
  model_dir="$ckpt/pretrained_model"
  outdir="$EVAL_ROOT/$step"

  if [ -f "$outdir/eval_info.json" ]; then
    echo "[skip] $step already evaluated"
    continue
  fi

  echo "[eval] $step"
  lerobot-eval \
    --policy.path="$model_dir" \
    --policy.device=cuda \
    --policy.use_amp=false \
    --env.type=libero \
    --env.task=libero_ur5_cube_sorting \
    --env.task_ids="[0,1,2,3]" \
    --env.robot=UR5e \
    --env.camera_name=agentview_image,robot0_eye_in_hand_image \
    --env.control_mode=relative \
    --env.init_states=false \
    --env.episode_length=200 \
    --eval.n_episodes=10 \
    --eval.batch_size=4 \
    --output_dir="$outdir" \
    --job_name="eval_${step}"
done

python3 - <<'"'"'PY'"'"'
from pathlib import Path
import json, csv

root = Path("/workspace/outputs/eval_cube_sort_4task_ckpt_sweep")
rows = []
for p in sorted(root.glob("*/eval_info.json")):
    step = int(p.parent.name)
    data = json.loads(p.read_text())
    o = data.get("overall", {})
    rows.append({
        "step": step,
        "pc_success": float(o.get("pc_success", 0.0)),
        "avg_sum_reward": float(o.get("avg_sum_reward", 0.0)),
        "avg_max_reward": float(o.get("avg_max_reward", 0.0)),
        "n_episodes": int(o.get("n_episodes", 0)),
        "path": str(p.parent),
    })

if not rows:
    raise SystemExit("No eval_info.json found.")

rows.sort(key=lambda r: (r["pc_success"], r["avg_sum_reward"], r["step"]), reverse=True)

csv_path = root / "summary.csv"
with csv_path.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["step","pc_success","avg_sum_reward","avg_max_reward","n_episodes","path"])
    w.writeheader()
    w.writerows(rows)

print("=== CHECKPOINT SUMMARY (best first) ===")
for r in rows:
    print(f"step={r['step']:06d} | success={r['pc_success']:.4f} | avg_sum={r['avg_sum_reward']:.4f} | avg_max={r['avg_max_reward']:.4f} | n={r['n_episodes']} | {r['path']}")

best = rows[0]
print("\\n=== BEST MODEL ===")
print(f"step={best['step']:06d}")
print(f"model_path=/workspace/outputs/train_cube_sort/checkpoints/{best['step']:06d}/pretrained_model")
print(f"eval_dir={best['path']}")
print(f"summary_csv={csv_path}")
PY
'
```

## Historical Stage D Verified Commands (2026-03-08)

### 1) One-task controlled-random collection (fixed bins + cube sweep)
```bash
PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src \
python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting \
  --repo-id stageD_t0_ctrlrand240 \
  --root outputs/lerobot_datasets \
  --suite libero_ur5_cube_sorting \
  --num-episodes 240 \
  --num-collector-workers 2 \
  --parallel-worker-seed-stride 1000000 \
  --parallel-merge-shards true \
  --cleanup-shard-datasets true \
  --task-mode fixed \
  --fixed-task-id 0 \
  --seed 100 \
  --init-states false \
  --overwrite true \
  --save-failed false \
  --save-episode-mp4 false \
  --save-failed-attempt-mp4 false \
  --write-attempt-log-jsonl true \
  --write-collector-log-file true \
  --max-steps-per-episode 180 \
  --layout-curriculum-mode cubes_sweep \
  --layout-curriculum-red-bin-x 0.00 \
  --layout-curriculum-red-bin-y -0.04 \
  --layout-curriculum-green-bin-x -0.20 \
  --layout-curriculum-green-bin-y -0.04 \
  --balance-source-sides false \
  --domain-rand false \
  --teacher-action-disturbance false
```

### 2) Full SmolVLA finetune (non-PEFT, full expert train)
```bash
export MUJOCO_GL=egl

lerobot-train \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.use_peft=false \
  --policy.train_expert_only=false \
  --policy.input_features=null \
  --policy.output_features=null \
  --dataset.root=/workspace/outputs/lerobot_datasets/stageD_t0_ctrlrand240 \
  --dataset.repo_id=stageD_t0_ctrlrand240 \
  --batch_size=4 \
  --steps=6000 \
  --save_freq=2000 \
  --log_freq=50 \
  --eval_freq=0 \
  --num_workers=0 \
  --wandb.mode=offline \
  --output_dir=/workspace/outputs/stageD_train_t0_ctrlrand240 \
  --job_name=smolvla_stageD_t0_ctrlrand240_full
```

Resume continuation without changing run contract:
```bash
export MUJOCO_GL=egl
lerobot-train \
  --config_path=/workspace/outputs/stageD_train_t0_ctrlrand240/checkpoints/last/pretrained_model/train_config.json \
  --resume=true \
  --steps=6000
```

### 3) Clean eval gate (single task, no tqdm spam)
```bash
export MUJOCO_GL=egl
export SLURM_JOB_ID=1
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

OUT=/workspace/outputs/stageD_eval_t0_ctrlrand240_ckpt4000_n5
rm -rf "$OUT" && mkdir -p "$OUT"

lerobot-eval \
  --policy.path=/workspace/outputs/stageD_train_t0_ctrlrand240/checkpoints/004000/pretrained_model \
  --policy.device=cuda \
  --policy.use_amp=false \
  --env.type=libero \
  --env.task=libero_ur5_cube_sorting \
  --env.task_ids=[0] \
  --env.init_states=false \
  --env.control_mode=relative \
  --env.observation_height=256 \
  --env.observation_width=256 \
  --env.fps=10 \
  --env.episode_length=180 \
  --eval.n_episodes=5 \
  --eval.batch_size=1 \
  --output_dir="$OUT" \
  > "$OUT/eval.log" 2>&1

python3 - <<'PY'
import json
p="/workspace/outputs/stageD_eval_t0_ctrlrand240_ckpt4000_n5/eval_info.json"
d=json.load(open(p))
print(d["overall"])
PY
```

Correct Eval command:
```bash
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

for ckpt in 002000 004000 006000 008000 010000 012000 014000 016000 018000 020000 022000 024000 026000 028000 030000 032000 034000 036000 038000 040000 042000 044000 046000 048000 050000; do
  for s in 0 43 149 258 327 444 569 658 777 888 999 1053 1140 1275 1388 1458 1555 1696 1785 2500 2968 3457 4800 5687 6969 7777 8956 9075 10502 80085; do
    python3 -m lerobot.scripts.lerobot_eval_smolvla \
      --policy-path /workspace/outputs/train_kaggle_task0/checkpoints/${ckpt}/pretrained_model \
      --env-type libero \
      --libero-suite libero_ur5_cube_sorting \
      --libero-task-id 0 \
      --camera-name agentview_image,robot0_eye_in_hand_image \
      --observation-width 256 \
      --observation-height 256 \
      --robot UR5e \
      --init-states false \
      --control-mode relative \
      --fps 10 \
      --episode-length 220 \
      --max-steps 220 \
      --seed ${s} \
      --device cuda \
      --video-max-seconds 5.0 \
      --outdir /workspace/outputs/eval_kaggle_task0/${ckpt} \
      --run-name seed_${s} \
      --print-every 25 \
      --record-video \
      --video-camera agentview_image \
      --video-fps 10 \
      --video-rotate 180 \
      --collector-warmup-steps 1 \
      --collector-warmup-gripper-cmd -1.0 \
      --collector-layout-rand true \
      --collector-layout-curriculum-mode none \
      --collector-layout-red-bin-x -0.20 \
      --collector-layout-red-bin-y -0.04 \
      --collector-layout-green-bin-x 0.00 \
      --collector-layout-green-bin-y -0.04 \
      --collector-layout-grid-x 14 \
      --collector-layout-grid-y 10 \
      --collector-layout-jitter 0.004 \
      --collector-layout-phase-stride 1 \
      --collector-layout-cube-stride 19 \
      --collector-layout-phase-tries 96
  done
done
```

For loading checkpoint once only:
```bash
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

SEEDS="12,57,91,134,208,271,346,419,502,611,704,815,927,1036,1178,1291,1417,1562,1689,1793,1907,2054,2198,2333,2481,2627,2794,2941,3106,3278,3449,3611,3797,3982,4176,4369,4588,4791,5017,5234,5479,5692,5938,6181,6427,6674,6931,7218,7486,7751,8033,8329,8614,8897,9182,9476,9781,10123,10498,10841,11276,11609,12044,12481,12937,13402,13876,14321,14895,15368,15904,16477,17021,17688,18254,18917,19583,20249,20911,21674,22338,23105,23971,24736,25502,26389,27241,28117,29003,29981,30944,31907,32995,34018,35126,36209,37391,38504,39776,40931,42108,43372,44619,45994,47311,48706,50192,51637,53144,54709,56328,57916,59583,61247,63011,64829,66703,68681,70634,72617,74792,76944,79208,81591,84037,86519,89074,91723,94481,97316,100219,103487,106731,110064,113529,117083,120744,124519,128403,132497,136684,140993,145511,150208,155103,160417,165872,171496,177308,183291,189574,196043,202811,209906,217341,225114,233287,241809,250771,260204,270091,280473,291338,302771,314809,327462,340817,354908,369731,385417,401983,419506,438074,457731,478542,500603,523947,548701,574913,602744,632309,663728,697163,732789,770766,811315,854643,900004,950011,1000003,1050037,1100081,1150129,1200187,1250251,1300333,1350419,1400527,1450639,1500751"

for ckpt in 002000 004000 006000 008000 010000; do
  MODEL_DIR=/workspace/outputs/train_kaggle_task2/checkpoints/${ckpt}/pretrained_model
  [ -d "${MODEL_DIR}" ] || continue

  python3 -m lerobot.scripts.lerobot_eval_smolvla \
    --policy-path "${MODEL_DIR}" \
    --env-type libero \
    --libero-suite libero_ur5_cube_sorting \
    --libero-task-id 2 \
    --camera-name agentview_image,robot0_eye_in_hand_image \
    --observation-width 256 \
    --observation-height 256 \
    --robot UR5e \
    --init-states false \
    --control-mode relative \
    --fps 10 \
    --episode-length 220 \
    --max-steps 220 \
    --device cuda \
    --video-max-seconds 5.0 \
    --outdir /workspace/outputs/eval_kaggle_task2_200ep/${ckpt} \
    --run-name broad_seed_eval \
    --print-every 25 \
    --record-video \
    --video-camera agentview_image \
    --video-fps 10 \
    --video-rotate 180 \
    --collector-warmup-steps 1 \
    --collector-warmup-gripper-cmd -1.0 \
    --collector-layout-rand true \
    --collector-layout-curriculum-mode none \
    --collector-layout-red-bin-x -0.20 \
    --collector-layout-red-bin-y -0.04 \
    --collector-layout-green-bin-x 0.00 \
    --collector-layout-green-bin-y -0.04 \
    --collector-layout-grid-x 14 \
    --collector-layout-grid-y 10 \
    --collector-layout-jitter 0.004 \
    --collector-layout-phase-stride 1 \
    --collector-layout-cube-stride 19 \
    --collector-layout-phase-tries 96 \
    --seed-list "${SEEDS}"
done
```

For loading a checkpoint once and driving each episode from the real tabletop
instead of seeded collector layouts:

```bash
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

python3 -m lerobot.scripts.lerobot_eval_smolvla \
  --policy-path /workspace/outputs/train_kaggle_task2/checkpoints/010000/pretrained_model \
  --env-type libero \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 2 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --observation-width 256 \
  --observation-height 256 \
  --robot UR5e \
  --init-states false \
  --control-mode relative \
  --fps 10 \
  --episode-length 220 \
  --max-steps 220 \
  --device cuda \
  --outdir /workspace/outputs/eval_kaggle_task2_real/010000 \
  --run-name real_layout_eval \
  --print-every 25 \
  --record-video \
  --video-camera agentview_image \
  --video-fps 10 \
  --video-rotate 180 \
  --collector-layout-source real \
  --episode-count 5 \
  --episode-trigger enter
```

Persistent real-table session with one checkpoint load until interrupted:

```bash
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

python3 -m lerobot.scripts.lerobot_eval_smolvla \
  --policy-path /workspace/outputs/train_kaggle_task0/checkpoints/014000/pretrained_model \
  --env-type libero \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 0 \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --observation-width 256 \
  --observation-height 256 \
  --robot UR5e \
  --init-states false \
  --control-mode relative \
  --fps 10 \
  --episode-length 220 \
  --max-steps 220 \
  --device cuda \
  --outdir /workspace/outputs/eval_kaggle_task0_real/014000 \
  --run-name real_layout_session \
  --print-every 25 \
  --record-video \
  --video-camera agentview_image \
  --video-fps 10 \
  --video-rotate 180 \
  --collector-layout-source real \
  --episode-count 0 \
  --action-trace-path /workspace/outputs/latest_policy_actions.jsonl \
  --export-prog \
  --export-prog-path /workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog \
  --episode-trigger enter
```

Each SmolVLA evaluator episode writes:

- `episode_XXX_seed_YYY/rollout.mp4`

For persistent Gazebo batch runs using one policy load and one Gazebo launch:

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

PYTHONPATH=/workspace/lerobot/src python3 /workspace/lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py \
  --policy-path /workspace/outputs/train_kaggle_task2/checkpoints/010000/pretrained_model \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 2 \
  --device cuda \
  --collector-layout-source real \
  --episode-count 5 \
  --episode-trigger enter \
  --ros-domain-id 11 \
  --gazebo-gui false \
  --gazebo-headless true \
  --keep-launched-gazebo \
  --no-restart-gazebo \
  --action-trace-path /workspace/outputs/latest_policy_actions.jsonl \
  --export-prog \
  --export-prog-path /workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog
```

Persistent Gazebo session with one policy load and one Gazebo launch until interrupted:

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

PYTHONPATH=/workspace/lerobot/src python3 /workspace/lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py \
  --policy-path /workspace/outputs/train_kaggle_task0/checkpoints/014000/pretrained_model \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id 0 \
  --device cuda \
  --collector-layout-source real \
  --episode-count 0 \
  --episode-trigger enter \
  --ros-domain-id 11 \
  --gazebo-gui false \
  --gazebo-headless true \
  --keep-launched-gazebo \
  --no-restart-gazebo \
  --action-trace-path /workspace/outputs/latest_policy_actions.jsonl \
  --export-prog \
  --export-prog-path /workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog \
  --print-every 25
```
