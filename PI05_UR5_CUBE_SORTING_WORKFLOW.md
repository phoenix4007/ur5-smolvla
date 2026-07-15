# PI05 UR5 Cube Sorting Workflow

## Why `pi05`

Use `pi05` as the first PI-family baseline for this project.

Reasons:
- LeRobot's LIBERO docs reproduce the official PI/OpenPI LIBERO setup with `pi05_libero` and `policy.n_action_steps=10`.
- LeRobot's PI05 docs report the strongest explicit LIBERO reproduction numbers among the PI-family docs exposed in this repo and document the normalization and evaluation path end-to-end.
- This repo already contains native LeRobot support for `pi05`, `pi0`, and `pi0_fast`, but `pi05_libero` is the published LIBERO-oriented checkpoint with the clearest official evaluation recipe.
- I did not pick GROOT or another policy family here because the goal was PI alongside SmolVLA; GROOT was only an incidental optional import inside LeRobot that had to be patched around in Kaggle.

References:
- `https://huggingface.co/docs/lerobot/pi05`
- `https://huggingface.co/docs/lerobot/libero`
- `https://github.com/Physical-Intelligence/openpi`
- local docs: `lerobot/docs/source/pi05.mdx`, `lerobot/docs/source/libero.mdx`

## Actual PI vs SmolVLA differences

The raw dataset keys do **not** need a separate PI-only naming scheme. Both policies use standard LeRobot keys such as:
- `observation.state`
- `observation.images.image`
- `observation.images.image2`
- `action`
- `task`

What differs for PI05 is the **policy config and internal preprocessing**, not the raw dataset field names:
- PI05 internally resizes images to `224x224`.
- PI05 uses quantile normalization for `STATE` and `ACTION` by default.
- PI05 uses chunked action execution and should be evaluated with `n_action_steps=10` on LIBERO.
- SmolVLA uses a different pretrained config, larger internal image preprocessing, and different fine-tuning defaults, but the external dataset contract stays in LeRobot format.
- In the Kaggle bridge, camera/state keys should be derived from the loaded model `input_features` when possible rather than hardcoded by hand.

## Files

- Shared streamlined LeRobot recorder: `lerobot/src/lerobot/scripts/lerobot_record_ur5_cube_sorting_streamlined.py`
- Kaggle bridge config: `lerobot-remote/config.yaml`
- Kaggle notebook generator: `lerobot-remote/pipeline/notebook_builder.py`
- Kaggle local eval bridge: `lerobot-remote/pipeline/libero_remote_env.py`

## Dataset contract

Keep this fixed unless you are intentionally running an ablation:
- suite: `libero_ur5_cube_sorting`
- robot: `UR5e`
- control mode: `relative`
- cameras: `agentview_image,robot0_eye_in_hand_image`
- stored observation size: `256x256`
- fps: `10`
- eval episode length: `250`
- state: `observation.state` with the same UR5 sorter state extractor already used by the SmolVLA pipeline

The dataset collector keeps the randomized layout surface from the main UR5 collector:
- randomized bins/cubes when `--layout-rand true`
- optional `cubes_sweep` curriculum mode
- mirroring and side balancing enabled by default
- no action disturbance / teacher noise / domain randomization

## 1. Collect a randomized PI dataset

This is the main randomized collection command. It is not a fixed-layout collector.

```bash
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

python3 -m lerobot.scripts.lerobot_record_ur5_cube_sorting_streamlined \
  --repo-id libero_ur5_cube_sorting_pi_4task \
  --root /workspace/outputs/lerobot_datasets \
  --suite libero_ur5_cube_sorting \
  --num-episodes 1600 \
  --num-collector-workers 2 \
  --parallel-worker-seed-stride 1000000 \
  --parallel-merge-shards true \
  --cleanup-shard-datasets true \
  --task-mode balanced_random \
  --seed 0 \
  --robot UR5e \
  --init-states false \
  --fps 10 \
  --observation-width 256 \
  --observation-height 256 \
  --layout-rand true \
  --layout-curriculum-mode none \
  --layout-mode-policy random \
  --layout-mirror-mode seed_toggle \
  --balance-source-sides true \
  --layout-wrong-bin-prob 0.25 \
  --save-episode-mp4 true \
  --episode-video-view side_by_side \
  --camera-rotate-deg 0 \
  --overwrite true
```

Notes:
- This collector intentionally removes disturbance/noise/domain-rand knobs.
- It keeps the layout coverage knobs needed for scenario diversity.
- Episode MP4s are written under `outputs/libero_collection_artifacts/.../videos/`.
- Dataset videos/parquet stay under `outputs/lerobot_datasets/<repo-id>/`.
- `balanced_random` requires `--num-episodes` to be divisible by the number of tasks.

## 2. Add PI05 quantile stats if needed

LeRobot's PI05 docs recommend quantile stats for state/action, and provide a fallback mean/std override if your dataset is not augmented.

```bash
export PYTHONPATH=/workspace/lerobot/src

python3 /workspace/lerobot/src/lerobot/datasets/v30/augment_dataset_quantile_stats.py \
  --repo-id libero_ur5_cube_sorting_pi_4task \
  --root /workspace/outputs/lerobot_datasets
```

If you intentionally skip quantile augmentation, use the documented fallback during training:

```bash
--policy.normalization_mapping='{"ACTION":"MEAN_STD","STATE":"MEAN_STD","VISUAL":"IDENTITY"}'
```

## 3. Laptop fine-tuning

Use `--policy.path`, not `--policy.type + --policy.pretrained_path`, so LeRobot loads the exact published pretrained config from the PI repo.

Laptop-oriented starting point:

```bash
export MUJOCO_GL=egl
export PYTHONPATH=/workspace/sim_libero/lerobot-libero:/workspace/lerobot/src

lerobot-train \
  --dataset.root=/workspace/outputs/lerobot_datasets/libero_ur5_cube_sorting_pi_4task \
  --dataset.repo_id=libero_ur5_cube_sorting_pi_4task \
  --policy.path=lerobot/pi05_libero \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.n_action_steps=10 \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.compile_model=false \
  --policy.train_expert_only=true \
  --policy.freeze_vision_encoder=false \
  --batch_size=1 \
  --steps=12000 \
  --save_freq=2000 \
  --log_freq=50 \
  --eval_freq=0 \
  --num_workers=0 \
  --wandb.mode=offline \
  --output_dir=/workspace/outputs/pi05_ur5_sorting_local \
  --job_name=pi05_ur5_sorting_local
```

If VRAM allows it, move toward:
- `--policy.train_expert_only=false`
- `--batch_size=2` or higher

## 4. Kaggle bridge for SmolVLA and PI

The Kaggle bridge now supports both model families from the same local pipeline.

Key points:
- `runtime.install_spec: auto` selects `lerobot[smolvla]` for SmolVLA and `lerobot[pi]` for PI-family policies.
- The generated notebooks patch the installed `lerobot/policies/__init__.py` and `lerobot/policies/factory.py` so Kaggle does not crash on the optional GROOT import path under Python 3.12.
- The train notebook now always uses `--policy.path=...`, which is the correct LeRobot path for published pretrained models.
- The inference notebook resolves the actual model type from the model repo's `config.json`, so it does not assume SmolVLA.
- The local tunnel wait loop now aborts immediately if the Kaggle inference kernel enters a terminal error state instead of hanging forever.

Recommended `lerobot-remote/config.yaml` settings for PI05:

```yaml
runtime:
  install_spec: "auto"

lerobot:
  local_dataset_path: "/workspace/outputs/lerobot_datasets/libero_ur5_cube_sorting_pi_4task"
  policy:
    type: "pi05"
    path: "lerobot/pi05_libero"
    n_action_steps: 10
    device: "cuda"
    use_amp: true
  training:
    batch_size: 1
    steps: 12000
    job_name: "pi05_kaggle_ft"
    num_workers: 4
    save_freq: 2000
    seed: 1000
    image_transforms: true
    upload_checkpoints: true
    resume_from_latest_checkpoint: true
    checkpoint_upload_interval_sec: 60
    extra_cli_args:
      - "--policy.gradient_checkpointing=true"
      - "--policy.compile_model=false"
      - "--policy.dtype=bfloat16"
      - "--policy.train_expert_only=true"
      - "--dataset.video_backend=pyav"
```

### Render the Kaggle notebooks

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode render-train
python3 pipeline/orchestrator.py --mode render-inference
```

### Push Kaggle training

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode train
```

### Practical Kaggle limitation for PI05

Verified on this project:
- The bridge and notebook generation now work for PI05.
- The current Kaggle bridge launches a single-process `lerobot-train` command from `lerobot-remote/pipeline/notebook_builder.py`; it does not use `accelerate`, `torchrun`, FSDP, or model sharding.
- Kaggle training still OOMed for `pi05_libero` even with:
  - `batch_size=1`
  - `--policy.gradient_checkpointing=true`
  - `--policy.train_expert_only=true`
  - `--policy.freeze_vision_encoder=true`
  - `--policy.dtype=bfloat16`

Official constraint to use for planning:
- OpenPI's README states the following single-GPU estimates:
  - inference: `> 8 GB`
  - fine-tuning (LoRA): `> 22.5 GB`
  - fine-tuning (full): `> 70 GB`
- The same README says multiple GPUs help only when you use model parallelism via `fsdp_devices` in the OpenPI training config.
- The OpenPI PyTorch support section also states that PyTorch training does not currently support FSDP training or LoRA training.

What this means for this bridge:
- Two Kaggle GPUs with `16 GB` each do **not** solve a `>22.5 GB` single-device requirement under the current bridge.
- Plain data parallelism would replicate the model on each GPU, not shard the memory.
- Because this project's Kaggle bridge is not using the OpenPI JAX/FSDP path, a PI05 Kaggle LoRA smoke is not a good use of quota on this hardware.

Decision:
- Use Kaggle for SmolVLA train+infer smoke.
- Use PI05 inference smoke only.
- Do **not** spend Kaggle GPU time on PI05 LoRA/full finetuning through this bridge unless you move to a different training stack that actually shards model memory.

### Push Kaggle inference

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode serve
```

Notes:
- `NGROK_AUTH_TOKEN` is effectively required on Kaggle for this bridge; anonymous ngrok startup failed with `ERR_NGROK_4018` in the verified runtime.
- The secret must be an actual ngrok authtoken from the ngrok dashboard. If you provide another ngrok credential type, tunnel startup fails with `ERR_NGROK_105`.
- The pip dependency resolver warnings Kaggle prints about `google-colab`, `pandas`, or `google-cloud-bigquery-storage` are non-fatal for this bridge; the real blockers to watch are model import errors, tunnel startup failures, and GPU memory OOMs.

### Start Kaggle inference + local eval

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode evaluate
```

## 5. Minimal Kaggle smoke workflow

Use this before launching a long run.

1. Collect a tiny local dataset, for example `8` episodes.
2. Point `lerobot-remote/config.yaml` at that dataset and a temporary model repo.
3. Set:
   - `training.steps: 500`
   - `training.save_freq: 500`
4. Run `python3 pipeline/orchestrator.py --mode train`.
5. Then run `python3 pipeline/orchestrator.py --mode evaluate` against the `500` checkpoint model repo.

This is the correct smoke gate for SmolVLA. For PI05 on current Kaggle hardware, stop at render/inference smoke unless you move to a memory-sharded training stack.

## 6. What to verify

After collection:
- inspect the side-by-side MP4s under `outputs/libero_collection_artifacts/.../videos/`
- verify the demonstrations cover varied layouts, not one fixed arrangement
- verify the gripper no longer does the old close-and-hover pause sequence

After training:
- select checkpoints by rollout success, not loss alone
- keep `policy_n_action_steps=10` during PI05 evaluation
- evaluate with the same UR5/LIBERO contract used for collection

## References

- `https://huggingface.co/docs/lerobot/pi05`
- `https://huggingface.co/docs/lerobot/libero`
- `https://github.com/Physical-Intelligence/openpi`
- `lerobot/docs/source/pi05.mdx`
- `lerobot/docs/source/libero.mdx`
