# Kaggle Bridge

This bridge lets you use Kaggle notebooks as remote GPU workers for:

- SmolVLA fine-tuning on a LeRobot dataset stored on Hugging Face
- Short-lived remote inference sessions served from Kaggle through `ngrok`
- Local Libero evaluation against that remote policy server

## What This Is

Kaggle is treated as an ephemeral compute node:

1. Your laptop uploads the dataset to Hugging Face.
2. The bridge renders a Kaggle notebook with your run configuration baked in.
3. Kaggle pulls the dataset/model, runs training or starts an inference server.
4. Artifacts go back to Hugging Face.
5. Your laptop only needs to download the checkpoint when you want it.

## Important Limits

- Kaggle is good for batch training jobs and temporary inference sessions.
- Kaggle is not a stable always-on remote GPU.
- Remote per-step inference over `ngrok` is fine for debugging or offline evaluation, but it is not a good fit for tight real-time robot control.
- Secrets are not injected by the Kaggle push API here. You set them once in the Kaggle UI and the notebook reads them with `UserSecretsClient`.

## 1. Start The Local Docker Workspace

Use the same main workspace image/container for Gazebo, URSim, and the Kaggle bridge. A second container is not required and can cause confusion if you accidentally run multiple UR drivers against the same URSim or robot.

Run these on the host before using the bridge.

Host X11 setup:

```bash
sudo apt-get update
sudo apt-get install -y x11-xserver-utils
xhost +local:root
```

Build the image from repo root:

```bash
cd /home/ahad/lerobot_ur5
docker rm -f lerobot-ur5sim 2>/dev/null || true
docker volume rm lerobot_venv 2>/dev/null || true
docker pull osrf/ros:humble-desktop
docker build -t lerobot-ur5-sim .
```

Start the container:

```bash
docker run --rm -it --name lerobot-ur5sim --gpus all --net=host \
  -e DISPLAY=${DISPLAY} \
  -e QT_X11_NO_MITSHM=1 \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /home/ahad/lerobot_ur5:/workspace \
  -v lerobot_venv:/opt/venv \
  -v lerobot_cache:/root/.cache \
  lerobot-ur5-sim
```

Notes:
- Build the image from the host, but run the bridge commands from inside the `lerobot-ur5sim` container shell.
- For extra shells, use `docker exec -it lerobot-ur5sim bash`.
- Do not use `docker exec -it lerobot-ur5sim /entrypoint.sh bash`; that reruns the startup repair logic.
- Because the repo is mounted at `/workspace`, all bridge paths in the rest of this README use `/workspace/...`.
- This image already includes the local Kaggle bridge dependencies and the ROS build-time Python deps. A fresh rebuild should not require extra `pip install` steps just to use the bridge.

## 2. Local Bridge Dependencies Inside The Container

For a fresh image build, no manual bridge dependency install should be needed. The image now includes:

- `huggingface_hub`
- `kaggle`
- `python-dotenv`
- `PyYAML`
- `requests`
- `empy==3.3.4`
- `lark`
- `torch==2.7.1`
- `torchvision==0.22.1`
- `torchaudio==2.7.1`
- `wandb==0.21.4`

If you are reusing an old `/opt/venv` volume and the bridge imports fail, rebuild after removing that stale volume as shown above.

Current local requirements are:
- `huggingface_hub>=0.30.0`
- `kaggle>=1.6.12`
- `python-dotenv>=1.0.1`
- `PyYAML>=6.0.2`
- `requests>=2.32.0`

## 3. One-Time Auth Setup

Export local credentials for the bridge machine:

```bash
cd /workspace/lerobot-remote
cat > .env <<'EOF'
HF_TOKEN=YOUR_HF_TOKEN
KAGGLE_USERNAME=mfakram
KAGGLE_KEY=YOUR_KAGGLE_KEY
EOF
```

Or put them in `lerobot-remote/.env`.

In the Kaggle UI, create these notebook secrets:
- `HF_TOKEN`
- `NGROK_AUTH_TOKEN`

Important:
- `config.yaml -> kaggle.secrets.hf_token` must be the Kaggle secret name, usually `HF_TOKEN`, not the token value.
- `config.yaml -> kaggle.secrets.ngrok_auth_token` must be the Kaggle secret name, usually `NGROK_AUTH_TOKEN`, not the credential value.

## 4. Point The Dataset Correctly

There are two different dataset locations in this bridge:

1. Local dataset path on your machine:
- `lerobot.local_dataset_path`
- example:
  - `/workspace/outputs/lerobot_datasets/dataset_task0`

2. Hugging Face dataset repo used by Kaggle training:
- `huggingface.dataset_repo`
- example:
  - `phoenix4007/dataset_task0`

How it works:
- `python3 pipeline/orchestrator.py --mode train` first uploads `lerobot.local_dataset_path` to `huggingface.dataset_repo`.
- The Kaggle training notebook then runs `lerobot-train` against `--dataset.repo_id=<huggingface.dataset_repo>`.
- Kaggle does not read your local path directly.

So the dataset directory you want to fine-tune on must be assigned here:

```yaml
lerobot:
  local_dataset_path: /workspace/outputs/lerobot_datasets/dataset_task0

huggingface:
  dataset_repo: phoenix4007/dataset_task0
```

The local dataset directory must be a valid LeRobot dataset root containing:
- `meta/info.json`
- `data/`
- `videos/`

## 5. Configure SmolVLA Full Fine-Tuning

If you want full SmolVLA fine-tuning and not PEFT/LoRA, make it explicit.

Why this matters:
- the bridge train notebook launches plain `lerobot-train` with `--policy.path=...`
- it does not automatically force `policy.use_peft=false`
- SmolVLA defaults also keep `train_expert_only=true`, which is not full-model fine-tuning

Relevant code:
- train command generation: `lerobot-remote/pipeline/notebook_builder.py`
- SmolVLA defaults: `lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py`
- PEFT wrapping condition: `lerobot/src/lerobot/scripts/lerobot_train.py`

Use a config like this for SmolVLA full fine-tuning on Kaggle:

```yaml
huggingface:
  dataset_repo: phoenix4007/dataset_task0
  dataset_private: true
  model_repo: phoenix4007/dataset_task0_smolvla_fullft
  model_private: true
  checkpoint_repo: phoenix4007/kaggle_bridge_train_task0
  checkpoint_private: true
  tunnel_repo: phoenix4007/kaggle_bridge_tunnel_task0
  tunnel_private: true

kaggle:
  kernels:
    train: mfakram/lerobot-smolvla-train-v2
    inference: mfakram/lerobot-smolvla-inference-v2
  secrets:
    hf_token: HF_TOKEN
    ngrok_auth_token: NGROK_AUTH_TOKEN
  dataset_sources: []
  competition_sources: []
  kernel_sources: []
  model_sources: []

runtime:
  install_spec: auto
  extra_pip_packages: []
  uninstall_packages:
    - torch
    - torchvision
    - torchaudio
    - triton
  torch_packages:
    - torch==2.7.1
    - torchvision==0.22.1
    - torchaudio==2.7.1
  torch_index_url: https://download.pytorch.org/whl/cu126

lerobot:
  local_dataset_path: /workspace/outputs/lerobot_datasets/dataset_task0
  policy:
    type: smolvla
    path: HuggingFaceVLA/smolvla_libero
    n_action_steps: null
    device: cuda
    use_amp: true
  training:
    batch_size: 1
    steps: 30000
    job_name: kaggle_smolvla_fullft_task0
    num_workers: 0
    save_freq: 2000
    seed: 0
    image_transforms: false
    upload_checkpoints: true
    resume_from_latest_checkpoint: true
    checkpoint_upload_interval_sec: 60
    extra_cli_args:
      - --policy.use_peft=false
      - --policy.train_expert_only=false
      - --policy.freeze_vision_encoder=true
      - --dataset.video_backend=pyav
```

Key settings for full finetuning:
- `--policy.use_peft=false`
- `--policy.train_expert_only=false`
- `--policy.freeze_vision_encoder=true`

If you omit those, you are not explicitly requesting full SmolVLA finetuning.

## 6. Inspect The Generated Kaggle Notebooks

Render the generated Kaggle notebooks locally first:

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode render-train
python3 pipeline/orchestrator.py --mode render-inference
```

This writes notebooks under:
- `lerobot-remote/rendered/train/`
- `lerobot-remote/rendered/inference/`

## 7. Start SmolVLA Fine-Tuning On Kaggle

Once `config.yaml` is set correctly:

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode train
```

If you do not want local checkpoint artifacts, use the model-only path:

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode train --model-only
```

What this does:
1. validates local auth
2. validates `config.yaml`
3. uploads `lerobot.local_dataset_path` to `huggingface.dataset_repo`
4. renders and pushes the Kaggle training notebook
5. waits for Kaggle completion
6. downloads either:
   - full Kaggle output files into `lerobot-remote/artifacts/train/`
   - only `huggingface.model_repo` into `lerobot-remote/artifacts/models/` when `--model-only` is used

Outputs to watch:
- final model repo:
  - `huggingface.model_repo`
- uploaded checkpoints repo:
  - `huggingface.checkpoint_repo`
- local downloaded artifacts:
  - `lerobot-remote/artifacts/train/`

Useful helper commands:

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode status
python3 pipeline/orchestrator.py --mode download-train-output
python3 pipeline/orchestrator.py --mode download-train-output --model-only
```

### Continue An Existing Kaggle Run To More Steps

If a run already finished at a lower step count and you want to extend it, increase:
- `lerobot.training.steps`

Then rerun:

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode train
```

The bridge resumes from `huggingface.checkpoint_repo` and now reapplies the updated:
- `--steps`
- `--save_freq`

Why this matters:
- plain `lerobot-train --resume=true --config_path=<old train_config.json>` defaults to the checkpoint's saved config
- if the old checkpoint was saved at `steps=16000`, a naive resume exits immediately at 16000 instead of continuing to 20000
- the bridge now overrides the resumed target horizon so a 16k run can continue to 20k correctly

If you previously saw an empty-commit message after increasing `steps`, that was typically a symptom of the resume command inheriting the old completed step limit from the checkpoint config.

### Download Model Or Saved Checkpoints

For evaluation, download only the final model repo. This avoids optimizer state and intermediate
checkpoint directories:

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode download-train-output --model-only
```

This writes under:
- `lerobot-remote/artifacts/models/<owner>__<model-repo>/`

Saved checkpoints are only needed when you want to resume training from an intermediate step.
There are two ways to pull saved checkpoints after Kaggle has uploaded them.

1. Download the full Kaggle notebook outputs into the local artifacts folder:

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode download-train-output
```

This writes under:
- `lerobot-remote/artifacts/train/<kernel-slug>/outputs/train/<run_id>/checkpoints/`

2. Download checkpoints directly from the Hugging Face checkpoint repo:

```bash
cd /workspace/lerobot-remote
hf download phoenix4007/kaggle_bridge_train_task0 --repo-type dataset --local-dir /workspace/lerobot-remote/checkpoints_hf
```

Download only one checkpoint:

```bash
cd /workspace/lerobot-remote
hf download phoenix4007/kaggle_bridge_train_task0 \
  --repo-type dataset \
  --include "runs/20260401T171926671455Z/checkpoints/010000/**" \
  --local-dir /workspace/lerobot-remote/checkpoints_hf
```

Download only the latest checkpoint manifest from the checkpoint repo:

```bash
cd /workspace/lerobot-remote
hf download phoenix4007/kaggle_bridge_train_task0 latest_checkpoint.json --repo-type dataset --local-dir /workspace/lerobot-remote/latest_checkpoint_manifest
```

After downloading the full checkpoint repo, the saved checkpoints will be under:
- `/workspace/lerobot-remote/checkpoints_hf/runs/<run_id>/checkpoints/<step>/`

### Continue Monitoring An Existing Training Run

If the Kaggle kernel was submitted but the local pipeline stopped while polling, do not run
`--mode train` again. That mode pushes another kernel version and can consume another GPU session.
Monitor the existing kernel and download its outputs with:

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode wait-train
```

If you only want the final model after the existing run completes, use:

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode wait-train --model-only
```

Kaggle kernel IDs must use canonical lowercase hyphenated slugs. For example, use
`mfakram/lerobot-smolvla-train-tri-color-ep150`, not an underscore variant. The pipeline now
rejects non-canonical IDs before submission and treats `Kernel push error` output as a failure even
when the Kaggle CLI incorrectly exits with status zero.

## 8. Start Kaggle Inference Or Evaluation

Start only the Kaggle inference server:

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode serve
```

Start the Kaggle inference server and run local Libero evaluation against it:

```bash
cd /workspace/lerobot-remote
python3 pipeline/orchestrator.py --mode evaluate
```

## Notes

- `runtime.install_spec: auto` pins `lerobot[smolvla]==0.5.1` for SmolVLA and `lerobot[pi]==0.5.1` for PI-family models. The retained tri-color checkpoint was created with the 0.5.1 schema: its PyPI wheel contains `wandb.add_tags`, `eval_freq`, `cudnn_deterministic`, `compile_model`, and `compile_mode` together. Earlier and later schemas do not reproduce this complete field set. The bridge validates the lightweight saved configuration before downloading full model/optimizer state and records package versions in future checkpoint manifests.
- Hugging Face downloads are accelerated by default through `runtime.hf_download`: `HF_XET_HIGH_PERFORMANCE=1`, `HF_XET_NUM_CONCURRENT_RANGE_GETS=32`, `HF_HUB_DOWNLOAD_TIMEOUT=60`, and `HF_HUB_ETAG_TIMEOUT=30`. The local bridge requirements and generated Kaggle notebooks install `hf-xet` so these settings are active. Set `runtime.hf_download.enabled: false` if you need to disable this behavior on a specific machine.
- The resume preflight imports the configured policy registration module before Draccus decodes `train_config.json`. Calling `TrainPipelineConfig.from_pretrained` directly without this import leaves the policy choice registry empty and produces a misleading `Couldn't find a choice class for 'smolvla'` error.
- `lerobot.policy.path` must be reachable from Kaggle. For SmolVLA in this repo, use `HuggingFaceVLA/smolvla_libero` unless you intentionally switch base models.
- The training run pushes the final model straight to `huggingface.model_repo` through `lerobot-train`.
- The inference server publishes its fresh tunnel URL into `huggingface.tunnel_repo`.
- The bridge train path is currently plain `lerobot-train`, not model-sharded multi-GPU training.
## Auth Troubleshooting
If `kaggle kernels push` returns `401 Unauthorized`, check the token inside the `lerobot-ur5sim` container.
The active Kaggle CLI token file path is `/root/.config/kaggle/kaggle.json`.
From the host, replace it with a freshly downloaded key using:
```bash
docker exec lerobot-ur5sim mkdir -p /root/.config/kaggle
docker cp ~/Downloads/kaggle.json lerobot-ur5sim:/root/.config/kaggle/kaggle.json
docker exec lerobot-ur5sim chmod 600 /root/.config/kaggle/kaggle.json
```
Then verify notebook API access before retrying training:
```bash
docker exec lerobot-ur5sim kaggle kernels list --mine
docker exec lerobot-ur5sim kaggle kernels status mfakram/lerobot-smolvla-train-v2
```
The placeholder `/path/to/downloaded/kaggle.json` is not a real path.
