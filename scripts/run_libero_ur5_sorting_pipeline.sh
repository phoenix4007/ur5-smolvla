#!/usr/bin/env bash
set -euo pipefail

# Ensure local editable sources are importable when run from repo root.
export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}sim_libero/lerobot-libero:lerobot/src"

# Ensure LIBERO config exists in non-interactive runs (avoids first-import prompt).
if [ -z "${LIBERO_CONFIG_PATH:-}" ]; then
  export LIBERO_CONFIG_PATH="${PWD}/outputs/libero_config"
fi
mkdir -p "${LIBERO_CONFIG_PATH}"
if [ ! -f "${LIBERO_CONFIG_PATH}/config.yaml" ]; then
  cat >"${LIBERO_CONFIG_PATH}/config.yaml" <<YAML
benchmark_root: ${PWD}/sim_libero/lerobot-libero/libero/libero
bddl_files: ${PWD}/sim_libero/lerobot-libero/libero/libero/bddl_files
init_states: ${PWD}/sim_libero/lerobot-libero/libero/libero/init_files
datasets: ${PWD}/sim_libero/lerobot-libero/libero/datasets
assets: ${PWD}/sim_libero/lerobot-libero/libero/libero/assets
YAML
fi

# End-to-end autonomous pipeline:
# 1) Collect randomized LIBERO UR5e sorting dataset in LeRobot v3 format.
# 2) Verify schema, video decoding, and SmolVLA pre/post processor shapes.
# 3) Run short SmolVLA fine-tune smoke.
# 4) Run short eval smoke on the fine-tuned checkpoint.

DATASET_REPO_ID="${DATASET_REPO_ID:-libero_ur5_cube_sorting_auto}"
DATASET_ROOT="${DATASET_ROOT:-outputs/lerobot_datasets}"
NUM_EPISODES="${NUM_EPISODES:-50}"
SEED="${SEED:-0}"

POLICY_BASE="${POLICY_BASE:-HuggingFaceVLA/smolvla_libero}"
TRAIN_OUT="${TRAIN_OUT:-outputs/train/libero_ur5_sorting_smolvla_smoke}"
TRAIN_STEPS="${TRAIN_STEPS:-2}"

EVAL_OUT="${EVAL_OUT:-outputs/lerobot_eval_smolvla_smoke_finetuned}"
EVAL_TASK_ID="${EVAL_TASK_ID:-0}"
EVAL_MAX_STEPS="${EVAL_MAX_STEPS:-80}"

echo "[1/4] Collecting dataset: ${DATASET_ROOT}/${DATASET_REPO_ID}"
python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting \
  --repo-id "${DATASET_REPO_ID}" \
  --root "${DATASET_ROOT}" \
  --num-episodes "${NUM_EPISODES}" \
  --fps 10 \
  --task-mode random \
  --max-steps-per-episode 300 \
  --max-motion-steps 130 \
  --max-attempts-per-episode 8 \
  --max-total-attempts 10000 \
  --seed "${SEED}" \
  --init-states false \
  --overwrite true \
  --save-failed false \
  --save-episode-mp4 true \
  --save-failed-attempt-mp4 false \
  --episode-video-view side_by_side \
  --camera-rotate-deg 180 \
  --write-attempt-log-jsonl true \
  --write-collector-log-file true \
  --episode-artifacts-root outputs/libero_collection_artifacts \
  --vcodec h264 \
  --layout-rand true \
  --layout-mode-policy random \
  --layout-mirror-mode seed_toggle \
  --balance-source-sides true \
  --balance-side-tolerance 2 \
  --layout-rand-settle-steps 6 \
  --layout-post-settle-retries 8 \
  --layout-global-y-offset 0.0 \
  --layout-bin-x-min -0.26 \
  --layout-bin-x-max 0.04 \
  --layout-bin-y-min -0.16 \
  --layout-bin-y-max 0.10 \
  --layout-cube-x-min -0.30 \
  --layout-cube-x-max 0.08 \
  --layout-cube-y-min -0.24 \
  --layout-cube-y-max 0.12 \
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
  --auto-swap-gripper false \
  --translation-action-scale 0.0160 \
  --motion-smoothing-alpha 0.12 \
  --motion-max-delta 0.24 \
  --motion-max-norm 0.80 \
  --motion-slowdown-radius-m 0.10 \
  --motion-deadband-m 0.0015 \
  --motion-step-size-m 0.014 \
  --author-temporal-ensemble false \
  --temporal-ensemble-coeff 0.01 \
  --temporal-ensemble-horizon 8 \
  --log-randomization-stats false \
  --rand-stats-resets 50 \
  --verify-layout-coverage false \
  --coverage-resets 60 \
  --verify-seed-behavior false \
  --seed-repro-tolerance 0.005

DATASET_PATH="${DATASET_ROOT}/${DATASET_REPO_ID}"

echo "[2/4] Verifying dataset schema, videos, and processor shapes"
export DATASET_REPO_ID DATASET_PATH POLICY_BASE
python3 - <<'PY'
import json
import os
from pathlib import Path

import imageio.v3 as iio
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

repo_id = Path(os.environ["DATASET_REPO_ID"]).name
dataset_path = Path(os.environ["DATASET_PATH"])
policy_base = os.environ["POLICY_BASE"]

info = json.loads((dataset_path / "meta/info.json").read_text())
features = info["features"]

required = [
    "observation.state",
    "observation.images.image",
    "observation.images.image2",
    "action",
]
for k in required:
    if k not in features:
        raise KeyError(f"Missing required feature: {k}")

if features["action"]["shape"] != [7]:
    raise ValueError(f"Expected action shape [7], got {features['action']['shape']}")
if features["observation.state"]["shape"] != [8]:
    raise ValueError(
        f"Expected observation.state shape [8], got {features['observation.state']['shape']}"
    )

v1 = dataset_path / "videos/observation.images.image/chunk-000/file-000.mp4"
v2 = dataset_path / "videos/observation.images.image2/chunk-000/file-000.mp4"
if not v1.exists() or not v2.exists():
    raise FileNotFoundError("Expected camera videos were not found")

f1 = iio.imread(v1, index=0)
f2 = iio.imread(v2, index=0)
print("video decode shapes:", f1.shape, f2.shape)

ds = LeRobotDataset(repo_id=repo_id, root=dataset_path)
item = ds[0]
if "task" not in item:
    raise KeyError("Missing task string in dataset sample")

print("raw sample shapes:")
print("  observation.state", tuple(item["observation.state"].shape))
print("  observation.images.image", tuple(item["observation.images.image"].shape))
print("  observation.images.image2", tuple(item["observation.images.image2"].shape))
print("  action", tuple(item["action"].shape))

# Verify post-processed shapes with SmolVLA processors.
# For dataset-only checks we can use the base policy processors.
cfg = PreTrainedConfig.from_pretrained(policy_base)
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=policy_base)
proc = pre(
    {
        "observation.state": item["observation.state"],
        "observation.images.image": item["observation.images.image"],
        "observation.images.image2": item["observation.images.image2"],
        "task": item["task"],
    }
)
print("preprocessed shapes:")
print("  observation.state", tuple(proc["observation.state"].shape))
print("  observation.images.image", tuple(proc["observation.images.image"].shape))
print("  observation.images.image2", tuple(proc["observation.images.image2"].shape))
print("  observation.language.tokens", tuple(proc["observation.language.tokens"].shape))
print("  observation.language.attention_mask", tuple(proc["observation.language.attention_mask"].shape))

post_action = post(torch.zeros((1, 7), dtype=torch.float32))
print("postprocessed action shape", tuple(post_action.shape))
PY

echo "[3/4] Fine-tuning SmolVLA smoke (steps=${TRAIN_STEPS})"
rm -rf "${TRAIN_OUT}"
python3 -m lerobot.scripts.lerobot_train \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_PATH}" \
  --policy.path="${POLICY_BASE}" \
  --policy.push_to_hub=false \
  --batch_size=1 \
  --num_workers=0 \
  --steps="${TRAIN_STEPS}" \
  --log_freq=1 \
  --save_freq="${TRAIN_STEPS}" \
  --eval_freq=0 \
  --output_dir="${TRAIN_OUT}" \
  --wandb.enable=false

FT_POLICY_PATH="${TRAIN_OUT}/checkpoints/last/pretrained_model"
if [ ! -f "${FT_POLICY_PATH}/config.json" ]; then
  echo "Fine-tuned checkpoint not found at ${FT_POLICY_PATH}" >&2
  exit 1
fi

echo "[4/4] Eval smoke with fine-tuned checkpoint"
rm -rf "${EVAL_OUT}"
python3 -m lerobot.scripts.lerobot_run_smolvla \
  --policy-path "${FT_POLICY_PATH}" \
  --env-type libero \
  --libero-suite libero_ur5_cube_sorting \
  --libero-task-id "${EVAL_TASK_ID}" \
  --camera-name agentview_image,robot0_eye_in_hand_image \
  --robot UR5e \
  --init-states false \
  --prompt "pick the front red cube and place it in the red bin" \
  --control-mode relative \
  --n-envs 1 \
  --max-steps "${EVAL_MAX_STEPS}" \
  --seed "${SEED}" \
  --outdir "${EVAL_OUT}" \
  --print-every 20 \
  --device cuda

echo "Pipeline completed."
echo "Dataset: ${DATASET_PATH}"
echo "Fine-tuned checkpoint: ${FT_POLICY_PATH}"
echo "Eval logs: ${EVAL_OUT}"
