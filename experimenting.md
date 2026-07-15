# Experimenting Log: ACT Baseline -> SmolVLA Decision

## Goal
- Stop looped trial-and-error.
- Prove dataset + env + eval health with a simpler policy (`ACT`) first.
- Only continue SmolVLA once ACT shows non-zero success on the same setup.

> Historical-reference note: filenames in this log use the current script names,
> while source line numbers recorded in dated experiment entries refer to the code
> revision used at that time and are not intended as current-source anchors.

## Hard Rules
- Train/eval do not run at the same time on this GPU.
- Every experiment has a clear pass/fail gate.
- Keep disk under control:
  - Keep only `last` + top 2 best checkpoints during active debugging.
  - Delete failed train/eval output folders after metrics are recorded.
- Use official LeRobot command structure and feature naming.

## Real-Robot Guardrail
- Do not export dense policy traces as one `movetojoint(...)` per JSONL row.
- Real robot policy replay must use:
  - exact alignment to trace step 0
  - `set_step_time(...)`
  - dense `jointdelta(...)` batches
  - binary `opengripper` / `closegripper` transitions only
- If the real gripper hardware is binary for the task, never emit continuous
  `gripper(x)` commands from the policy exporter.

## Docker Host Guardrail
- If `docker pull` or `docker build` fails before Docker even reads the
  `Dockerfile`, and errors mention missing paths under `/var/lib/containerd`,
  treat it as host containerd state corruption, not a repo bug.
- High-signal examples:
  - `.../io.containerd.content.v1.content/ingest/...: no such file or directory`
  - `.../io.containerd.snapshotter.v1.overlayfs/snapshots: no such file or directory`
  - `.../metadata.db: no such file or directory`
- Recovery order:
  1. `sudo systemctl restart containerd`
  2. `sudo systemctl restart docker`
  3. retry `docker pull osrf/ros:humble-desktop`
  4. if still broken, stop both services and move `/var/lib/containerd` aside,
     then start services again and retry
- Do not waste time debugging project files until `docker pull
  osrf/ros:humble-desktop` succeeds again.

## cuRobo Build Guardrail
- Do not `pip install /opt/curobo-src` during `docker build`.
- cuRobo's CUDA extension build path uses PyTorch arch detection and can crash
  in image builds where no GPU is visible, e.g. `IndexError: list index out of
  range` inside `torch.utils.cpp_extension._get_cuda_arch_flags`.
- Keep cuRobo source in the image at `/opt/curobo-src`, export
  `CUROBO_SRC_PATH=/opt/curobo-src/src`, and let cuRobo planning features
  compile their CUDA pieces at runtime inside `docker run --gpus all`.
- If the container runtime needs a health check, make cuRobo importable from
  the source tree via `PYTHONPATH`; do not force a wheel install in the repair
  path.

## Docker APT Guardrail
- Do not mask `apt-get update` failures with `|| true` in the image build.
- Do not combine CUDA toolkit packages, generic ROS/Gazebo packages, and the
  UR driver stack into one giant `apt-get install` step.
- Use explicit retries/timeouts:
  - `Acquire::Retries=10`
  - `Acquire::http::Timeout=120`
  - `Acquire::https::Timeout=120`
- Split the image install into separate layers:
  1. base tools
  2. NVIDIA keyring
  3. CUDA/tooling
  4. generic ROS/Gazebo/control packages
  5. UR-specific packages
- Reason: if a single ROS mirror fetch such as `ros-humble-ur-description`
  times out, only the UR layer should need to rerun, not the full multi-GB
  CUDA + ROS transaction.

## Real Robot Launcher Baseline
- The lab `ur5-robotiq-ros2-control` repo does not use ad hoc manual terminals
  for `.prog` execution. The actual operator flow is:
  `tmux kill-session -t ur5` followed by `./launch_all.sh --real`.
- The reference launcher uses separate tmux windows for the UR driver, gripper
  adapter, executor, and UI. Recreate that structure here instead of collapsing
  everything into one shell command.
- The lab launcher hard-codes the real robot IP as `192.168.0.105`; use that
  as the default `robot_ip` in the real-robot launch path and Robotiq adapter
  path unless there is an explicit reason to override it.

## Digital Twin Guardrail
- The active digital-twin path is the ArUCo tabletop sync in:
  `lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py`
- Do not reintroduce a separate JSON config for the twin. Edit `TWIN_CONFIG`
  directly in code so the phone stream URL, marker sizes, marker spacing, and
  bin-marker assumptions stay in one place.
- The current supported geometry is:
  - 4 fixed workspace markers on the table plane
  - movable bins with markers placed inside the bins and visible from the camera
  - cube detection by color after masking bin footprints
- LIBERO layout injection should use `--collector-layout-source real`; seeded
  layout should use `--collector-layout-source seed`.

## Official References
- ACT docs: `lerobot/docs/source/act.mdx`
- LIBERO docs (required feature keys + action/state conventions): `lerobot/docs/source/libero.mdx`
- SmolVLA docs (data variation requirements): `https://huggingface.co/docs/lerobot/main/en/smolvla`
- LIBERO docs (stable version): `https://huggingface.co/docs/lerobot/v0.4.3/libero`
- Related SmolVLA failure reports:
  - `https://github.com/huggingface/lerobot/issues/2207`
  - `https://github.com/huggingface/lerobot/issues/2259`
  - `https://github.com/huggingface/lerobot/issues/2354`

## Decision Matrix

### Stage A: ACT Control Baseline (must pass first)
1. A0: ACT overfit sanity on tiny deterministic set (already available `tmp_debug_rotcheck_t12_1ep2`).
   - Pass: reaches success on same seed/task eval.
2. A1: ACT one-task randomized (`ablation_a0_t0_rand60`).
   - Pass: >30% on task 0 eval (10 episodes) within practical budget.
3. A2: ACT four-task randomized (`libero_ur5_cube_sorting_4task_rand_v1`).
   - Pass: non-zero on all 4 tasks and >=20% aggregate in short sweep.

If Stage A fails, fix data/env/pipeline before any more SmolVLA.
If Stage A passes, proceed to Stage B.

### Stage B: SmolVLA (only after ACT pass)
1. B1: SmolVLA full fine-tune on same dataset split used by ACT pass.
2. B2: checkpoint sweep with same eval contract as ACT.
3. B3: compare ACT vs SmolVLA on identical tasks/seeds; decide keep/switch.

## Run Log

### 2026-03-06
- Audited running jobs: none active (`lerobot-train`, `lerobot-eval`, collector all idle).
- Inventory:
  - Datasets found: `libero_ur5_cube_sorting_4task_rand_v1`, `libero_ur5_cube_sorting_4task_rand_v2`, `ablation_a0_t0_rand60`, `tmp_debug_rotcheck_t12_1ep2`.
  - Task balance verified from parquet:
    - `4task_rand_v1`: 1600 episodes, exactly `{0:400,1:400,2:400,3:400}`
    - `4task_rand_v2`: 400 episodes, exactly `{0:100,1:100,2:100,3:100}`
    - `ablation_a0_t0_rand60`: 60 episodes, `{0:60}`
- Next action: execute Stage A ACT baseline runs and log metrics here.

### 2026-03-06 ACT Stage A1 (one-task randomized)
- Train run:
  - Dataset: `outputs/lerobot_datasets/ablation_a0_t0_rand60`
  - Policy: `ACT`
  - Output: `outputs/act_baseline_a1_t0_60ep`
  - Steps: 3000
  - Result: optimization healthy (loss ~13.5 -> ~0.59).
- Eval sweep:
  - Output: `outputs/eval_act_a1_t0_ckpt_sweep/{001000,002000,003000}`
  - Contract: task 0, UR5e, relative control, 256x256, fps 10, episode_length 180.
  - Metrics:
    - `001000`: success 0.0
    - `002000`: success 0.0
    - `003000`: success 0.0
- Conclusion:
  - Loss reduction alone is not enough; behavior remained 0%.

### 2026-03-06 ACT deterministic overfit probe
- Deterministic seed probe:
  - Dataset: `outputs/lerobot_datasets/act_debug_seedprobe`
  - Config: fixed task 0, `layout-rand=true`, `constant-seed-per-episode=true`, `seed=0`
  - Result: 1/1 successful collection (reachable deterministic setup found).
- Deterministic training set:
  - Dataset: `outputs/lerobot_datasets/act_debug_t0_seed0_50ep`
  - Episodes: 50, task counts `{0:50}`.
- ACT train on deterministic set:
  - Output: `outputs/act_debug_t0_seed0_50ep_train`
  - Steps: 5000
  - Result: optimization healthy (loss ~12.8 -> ~0.206).
- Eval sweep on deterministic train checkpoints:
  - Output: `outputs/eval_act_debug_t0_seed0_ckpt_sweep/{001000..005000}`
  - Metric summary:
    - `001000`: success 0.0
    - `002000`: success 0.0
    - `003000`: success 0.0
    - `004000`: success 0.0
    - `005000`: success 0.0

### Current technical interpretation
- Since ACT also fails on deterministic data where optimization is stable, this is now treated as a **pipeline contract issue**, not a SmolVLA-only capacity issue.
- Highest-probability mismatch currently under investigation:
  - Collector-generated distribution differs from plain `lerobot-eval` reset distribution (collector applies custom layout logic; eval does not run collector layout logic).
  - Contract around success semantics/release behavior (`success_without_release_budget`) and what ends up in saved episodes may diverge from eval rollout conditions.

### 2026-03-06 ACT contract-aligned no-layout probe (new)
- Collector-side fixes used for probe:
  - Disabled side-balancing filter (`--balance-source-sides false`) for fixed-task probe.
  - Increased episode horizon to avoid premature rejection (`--max-steps-per-episode 260`).
  - Dataset: `outputs/lerobot_datasets/act_debug_t0_norand260_5ep` (5 episodes, task 0).
- ACT train:
  - Output: `outputs/act_debug_t0_norand260_5ep_train`
  - Steps: 3000
- Checkpoint eval sweep (3 episodes each):
  - Output: `outputs/eval_act_debug_t0_norand260_5ep_ckpt_sweep/{001000,002000,003000}`
  - Metrics:
    - `001000`: `0/3` (0.0%)
    - `002000`: `2/3` (66.7%)
    - `003000`: `0/3` (0.0%)
- Confirmation run for the good checkpoint:
  - Output: `outputs/eval_act_debug_t0_norand260_5ep_ckpt2000_confirm20`
  - `002000` over 20 episodes: `10/20` (50.0%)
- Interpretation:
  - This is the first reproducible non-zero success in the current pipeline.
  - The “all-zero everywhere” condition is no longer true.
  - Success is checkpoint-sensitive, which suggests optimization/regression instability rather than a completely broken action interface.

### 2026-03-06 Checkpoint-3000 video identity audit (requested verification)
- Target:
  - `outputs/eval_act_debug_t0_norand260_5ep_ckpt_sweep/003000/videos/libero_ur5_cube_sorting_0/*.mp4`
- Method:
  - Wrote reproducible frame-analysis report:
    - `outputs/analysis_act_ckpt3000_task0_video_identity.csv`
  - Tracked red/green object motion and final bin occupancy in image space.
- Result (video-level heuristic evidence):
  - All 3 videos show dominant **red** object motion.
  - Red object ends inside the red-bin image bbox in all 3.
  - In the episode with two visible red candidates, moved red object aligns with the closest-to-robot candidate.
- Important caveat:
  - This is image-space verification, not simulator-object-id ground truth.
  - `lerobot-eval` reward/success remains authoritative and is still 0 for this checkpoint.

### 2026-03-06 ACT randomized contract-aligned larger one-task matrix
- Dataset collection:
  - Repo: `outputs/lerobot_datasets/ablation_a0_t0_rand80_contract_v2`
  - Setup: task 0 fixed, `layout-rand=true`, `balance-source-sides=false`, `max-steps-per-episode=260`
  - Parallel collection: 2 workers (40 + 40), merged successfully.
  - Integrity check:
    - `total_episodes=80`, `total_frames=11987`
    - Parquet: 80 unique episodes (`0..79`)
    - Task distribution: only `task_index=0`
- Train:
  - Output: `outputs/act_a0_t0_rand80_contract_v2_train`
  - Policy: ACT
  - Steps: 3000 (`save_freq=1000`)
  - Optimization looked healthy (loss ~14.45 -> ~0.98).
- Eval sweep:
  - Output: `outputs/eval_act_a0_t0_rand80_contract_v2_ckpt_sweep/{001000,002000,003000}`
  - Contract: UR5e, relative control, 256x256, fps 10, episode_length 260, 10 episodes/checkpoint.
  - Metrics:
    - `001000`: `0/10` (0.0%)
    - `002000`: `0/10` (0.0%)
    - `003000`: `0/10` (0.0%)
  - Video heuristic spot-check (`003000`):
    - `pick_red_guess=0/10`
    - `red_final_in_red_bin_bbox_guess=0/10`
- Interpretation:
  - Larger randomized one-task ACT remains at zero under this sweep.
  - The prior no-layout non-zero result did not transfer to randomized rollouts.

### Decision Gate (updated)
- Stage A now has a **partial pass** (ACT non-zero on contract-aligned one-task probe).
- Next gate before SmolVLA return:
  - Reproduce non-zero ACT on a larger one-task randomized set (`ablation_a0_t0_rand60`) using the same contract-aligned collector settings.
  - Then run four-task ACT short sweep to verify multi-task transfer.

### Decision Gate (strict, current)
- **Decision: do not continue SmolVLA generalized training yet; switch to training-regime changes first.**
- Reason:
  - SmolVLA generalized training without a stable ACT randomized baseline has repeatedly produced 0% eval.
  - Current ACT randomized matrix (`rand80`) is also 0%, so model-family switching alone is unlikely to solve this.
- Immediate switch target:
  - Regime-level fixes (data + rollout distribution + iterative policy improvement) before SmolVLA retry.

### Next matrix (regime change, not model change)
1. R1: ACT + larger randomized data scale (>=400 episodes, same contract), evaluate at 1k/2k/3k/5k.
2. R2: ACT + DAgger-style iterative relabeling to reduce covariate shift.
3. R3: If R1/R2 produce stable non-zero randomized success, retry SmolVLA on same proven dataset split.

### External references used for the decision
- LeRobot SmolVLA docs (data quality/diversity constraints):
  - https://huggingface.co/docs/lerobot/main/en/smolvla
- LeRobot LIBERO docs (evaluation/data contract):
  - https://huggingface.co/docs/lerobot/main/en/libero
- SmolVLA paper page:
  - https://huggingface.co/papers/2506.01844
- DAgger (covariate-shift mitigation for imitation learning):
  - https://arxiv.org/abs/1011.0686

### 2026-03-06 Official code-alignment audit (LeRobot + LIBERO)
- Wrote full audit report:
  - `OFFICIAL_ALIGNMENT_VERDICT.md`
- Method:
  - Diffed local code against `origin/main` in both:
    - `lerobot/`
    - `sim_libero/lerobot-libero/`
  - Added line-referenced verdicts for all modified pipeline files.
- High-signal verification tests:
  - Camera rotation equivalence test on same raw frame:
    - recorder rotation path (`lerobot_record_ur5_cube_sorting.py`) vs eval processor flip (`env_processor.py`)
    - Result: exact match (`max_abs_diff=0`).
  - State-vector equivalence test on same observation:
    - collector `_obs_state8` vs `LiberoProcessorStep` output
    - Result: exact match (`max_abs_diff=0`).
- Conclusion from audit:
  - No evidence of hard schema/rotation mismatch as primary root cause.
  - Main risk remains rollout generalization / covariate shift on randomized layouts.

### 2026-03-06 ACT Stage A1b (>=400 one-task randomized, contract-aligned)
- Dataset source:
  - Reused existing randomized dataset:
    - `outputs/lerobot_datasets/libero_ur5_cube_sorting_4task_rand_v1`
  - Selected exact task-0 subset via `--dataset.episodes` (400 episodes).
- Train run:
  - Output: `outputs/act_a0_t0_rand400_fromv1_train`
  - Steps: 5000 (`save_freq=1000`)
  - Observed: stable optimization (loss ~16.4 -> ~0.43 by 5k).
- Eval sweep:
  - Output root: `outputs/eval_act_a0_t0_rand400_fromv1_ckpt_sweep`
  - Checkpoints: `001000..005000`
  - Contract: task 0 only, UR5e, relative, `256x256`, `fps=10`, `episode_length=260`, `init_states=false`, `batch_size=2`, `n_episodes=10`.
  - Partial results (completed checkpoints):
    - `001000`: `0/10` (0.0%)
    - `002000`: `0/10` (0.0%)
    - `003000`: `0/10` (0.0%)
  - Stopped `004000/005000` early to save GPU time after first three checkpoints remained strictly zero.
  - Summary artifact:
    - `outputs/eval_act_a0_t0_rand400_fromv1_ckpt_sweep/summary_partial.csv`
- Interpretation:
  - Scaling one-task randomized ACT data to 400 episodes and training to 5k steps still produced 0% success across first three checkpoints.
  - This supports moving to regime change (DAgger-style iterative relabeling) instead of more plain BC scaling.

### 2026-03-06 ACT Stage A1b completion + resolution-contract check
- Completed remaining checkpoints in the same sweep:
  - Output root: `outputs/eval_act_a0_t0_rand400_fromv1_ckpt_sweep`
  - Added checkpoints:
    - `004000`: `0/10` (0.0%)
    - `005000`: `0/10` (0.0%)
  - Full summary:
    - `outputs/eval_act_a0_t0_rand400_fromv1_ckpt_sweep/summary_full.csv`
- Important eval-contract finding:
  - `LiberoEnv` CLI uses `--env.observation_height/--env.observation_width` (not `camera_height/camera_width`).
  - A/B smoke with `005000` at explicit `256x256`:
    - Output: `outputs/eval_act_a0_t0_rand400_fromv1_ckpt_sweep/005000_obs256_smoke2`
    - Result: `0/2` (0.0%)
- Interpretation:
  - Resolving image-size contract to `256x256` did not produce immediate non-zero success for this checkpoint.
  - Plain BC on randomized one-task remains unstable/zero; proceed to relabel/regime change.

### 2026-03-06 ACT Stage R2 pilot (compact disturbed-teacher relabel proxy)
- Dataset collection (compact pilot):
  - Repo: `outputs/lerobot_datasets/dagger_a0_t0_rand40_i1`
  - Setup: task 0 fixed, randomized layout, disturbed teacher enabled (delay/noise), merged parallel shards.
  - Integrity: `40` episodes, task distribution only `{0:40}`.
- Train:
  - Output: `outputs/act_dagger_i1_t0_rand40_train`

## 2026-04-15 Docker Guardrail: ROS Must Not Use PyPI CMake
- Symptom:
  - `colcon build` inside `lerobot-ur5sim` fails in Gazebo/JSONCPP packages with:
    - `jsoncppConfig.cmake`
    - `cmake_policy`
    - `Compatibility with CMake < 3.5 has been removed`
- Root cause:
  - `lerobot` depends on PyPI `cmake>=3.29`, so `/opt/venv/bin/cmake` exists.
  - The container `PATH` prefers `/opt/venv/bin`, so ROS/colcon pick CMake `4.x` instead of Ubuntu's `/usr/bin/cmake` `3.22`.
  - ROS Humble + Gazebo stack on Ubuntu 22.04 is not cleanly compatible with that pip CMake path.
- Diagnostics:
  - `which cmake`
  - `type -a cmake`
  - `cmake --version`
  - `python3 -m pip show cmake`
  - `/opt/venv/bin/python -m pip show cmake`
- Required invariant:
  - Keep the Python `cmake` package installed for `lerobot` dependency resolution.
  - But force the executable wrappers in `/opt/venv/bin` to point at the system binaries:
    - `/usr/bin/cmake`
    - `/usr/bin/ctest`
    - `/usr/bin/cpack`
- Fix implemented:
  - `Dockerfile` rewrites `/opt/venv/bin/{cmake,ctest,cpack}` to symlink to `/usr/bin/*` at image build time.
  - `docker/entrypoint.sh` reapplies those symlinks on every container start so a persisted `lerobot_venv` volume cannot reintroduce pip CMake.
- Operational check after container start:
  - `which cmake` should still print `/opt/venv/bin/cmake`
  - but `readlink -f "$(command -v cmake)"` must resolve to `/usr/bin/cmake`
  - and `cmake --version` must show the Ubuntu toolchain, not PyPI CMake 4.x
- Rule:
  - If ROS build errors mention `jsoncppConfig.cmake` or `cmake_policy`, first verify the CMake executable path before debugging package code.

### 2026-03-08 SmolVLA Stage-B one-task controlled-random gate
- Dataset collection completed:
  - Repo: `outputs/lerobot_datasets/stageB_t0_ctrlrand200`
  - Episodes: `200` (parallel `2 x 100`, merged successfully)
  - Integrity:
    - `info.total_episodes=200`, `info.total_frames=31138`
    - data parquet rows `31138`
    - unique episodes `200`
    - task index only `[0]`
    - single task text: `"Pick the red cube closest to the robot and place it in the red bin"`
    - action dim `7`, state dim `8`
- Bin-fixed consistency re-verified (analysis-only run):
  - `sorting_bin_green_1` span `(0.0cm, 0.0cm)`
  - `sorting_bin_red_1` span `(0.0cm, 0.0cm)`
  - cubes sweep over broad table area as expected.
- SmolVLA train run:
  - Output: `outputs/smolvla_stageB_t0_ctrlrand200_s1`
  - Config: non-PEFT, `train_expert_only=false`, batch `1`, steps `6000`, save every `2000`
  - Result: optimization healthy and stable (loss ~1.12 -> ~0.12-0.18 by end).
- Checkpoint sweep (SmolVLA evaluator, collector-layout-aligned, task0, seeds 0..4):
  - Output: `outputs/eval_stageB_t0_s1_phase1_ckpt_sweep/summary.csv`
  - `002000`: `0/5` success
  - `004000`: `1/5` success
  - `006000`: `0/5` success
- Confirmation sweep for best checkpoint `004000`:
  - Output: `outputs/eval_stageB_t0_s1_phase1_ckpt4000_confirm15/summary.csv`
  - Result: `1/15` success (`6.7%`)
- Decision:
  - Non-zero signal exists but remains weak and unstable.
  - Gate is **not passed** yet for scaling to 4-task training.
  - Next action: scale one-task controlled-random dataset size and rerun the same gate.

### 2026-03-08 SmolVLA one-task controlled-random scale-up (400 episodes)
- New dataset collection:
  - Repo: `outputs/lerobot_datasets/stageB_t0_ctrlrand400_v2`
  - Episodes: `400` (parallel `2 x 200`, merged/cleaned shards)
  - Integrity:
    - `total_episodes=400`, `total_frames=62549`
    - parquet rows match frames
    - unique episodes `400`
    - task index only `[0]`
    - single task text unchanged
- SmolVLA full fine-tune (non-PEFT, `train_expert_only=false`, batch `1`) on 400-episode set:
  - Output: `outputs/smolvla_stageB_t0_ctrlrand400_v2_s1`
  - First checkpoint eval (`004000`) over 15 seeds:
    - `outputs/eval_stageB_t0_ctrlrand400_v2_ckpt4000_confirm15/summary.csv`
    - Result: `1/15` (`6.7%`) success
    - Success seed: `3`
  - Resume to `008000` from `004000` and re-eval over same 15 seeds:
    - `outputs/eval_stageB_t0_ctrlrand400_v2_ckpt8000_confirm15/summary.csv`
    - Result: `0/15` success
- Interpretation:
  - Scaling from 200 -> 400 episodes did not improve the stable success rate under this eval contract.
  - Checkpoint behavior remains non-monotonic and weak (temporary 1/15 signal disappears at later checkpoint).
  - This remains below the gate for moving to multi-task SmolVLA.
  - Policy: ACT
  - Steps: 3000 (`save_freq=1000`)
  - Optimization healthy (loss decreased strongly).
- Eval sweep (full, contract-aligned):
  - Output root: `outputs/eval_act_dagger_i1_t0_rand40_ckpt_sweep`
  - Checkpoints: `001000`, `002000`, `003000`
  - Contract: task 0, UR5e, relative, `256x256`, `fps=10`, `episode_length=260`, `init_states=false`, `n_episodes=10`, `batch_size=2`.
  - Metrics:
    - `001000`: `0/10` (0.0%)
    - `002000`: `0/10` (0.0%)
    - `003000`: `0/10` (0.0%)
  - Summary artifact:
    - `outputs/eval_act_dagger_i1_t0_rand40_ckpt_sweep/summary_full.csv`
- Additional quick smoke sweep:
  - Output root: `outputs/eval_act_dagger_i1_t0_rand40_ckpt_sweep_smoke3`
  - `001000/002000/003000`: all `0/3` (0.0%)
- Interpretation:
  - Disturbance-only relabel proxy at small scale is insufficient.
  - Next step should be either larger-scale disturbed data (>=400) or true policy-rollout relabeling (actual DAgger loop), before returning to SmolVLA.

### 2026-03-06 ACT Stage R2b (scaled disturbed-teacher run, in progress)
- Started scaled collection to test whether disturbance/relabel proxy only failed due sample count:
  - Target dataset: `outputs/lerobot_datasets/dagger_a0_t0_rand400_i2`
  - Artifacts: `outputs/libero_collection_artifacts/dagger_a0_t0_rand400_i2_20260306_180051`
  - Command contract:
    - task 0 fixed, randomized layout, UR5e, relative control, `256x256`, `fps=10`, `episode_length=260`
    - disturbance enabled (`delay 0..4`, `noise 0.0..0.03`)
    - 2 workers x 200 episodes, shard merge enabled, no episode MP4 for speed.
- Cleanup done before launch:
  - Removed temporary smoke eval folder: `outputs/eval_act_dagger_i1_t0_rand40_ckpt_sweep_smoke3`
- Next gate after collection finishes:
  1. Train ACT for 5k steps on `dagger_a0_t0_rand400_i2`.
  2. Eval `001000..005000` under exact same contract.
  3. Continue SmolVLA only if ACT randomized becomes consistently non-zero.

### 2026-03-06 ACT Stage R2b (scaled disturbed-teacher run, completed)
- Collection completed successfully:
  - Dataset: `outputs/lerobot_datasets/dagger_a0_t0_rand400_i2`
  - Merge summary: `400` episodes, `66326` frames
  - Artifact summary: `outputs/libero_collection_artifacts/dagger_a0_t0_rand400_i2_20260306_180051/parallel_summary.json`
  - Integrity checks:
    - parquet rows: `66326`
    - unique episodes: `400` (`0..399`)
    - task distribution: only `task_index=0`
- Train:
  - Output: `outputs/act_dagger_i2_t0_rand400_train`
  - Steps: `5000` (`save_freq=1000`)
  - Optimization remained healthy (loss ~`14.08 -> 0.44` by final steps).
- Eval sweep:
  - Output root: `outputs/eval_act_dagger_i2_t0_rand400_ckpt_sweep`
  - Contract: task 0, UR5e, relative, `256x256`, `fps=10`, `episode_length=260`, `init_states=false`, `n_episodes=10`.
  - Metrics:
    - `001000`: `0/10` (0.0%)
    - `002000`: `0/10` (0.0%)
    - `003000`: `0/10` (0.0%)
    - `004000`: `0/10` (0.0%)
    - `005000`: `0/10` (0.0%)
  - Summary artifact:
    - `outputs/eval_act_dagger_i2_t0_rand400_ckpt_sweep/summary_full.csv`
- Interpretation:
  - Scaling disturbance-only demos from 40 to 400 episodes did not improve ACT randomized success.
  - This confirms disturbance injection is not a sufficient proxy for DAgger in this setup.
  - Next required step is **true policy-rollout relabeling** (DAgger loop with model states), not more plain BC/disturbed-BC scaling.

### 2026-03-06 ACT Stage R2c (long-horizon training test, in progress)
- Motivation:
  - Before implementing a true DAgger loop, rule out pure undertraining on the same `dagger_a0_t0_rand400_i2` dataset.
- Action taken:
  - Resumed ACT run from `5k` checkpoint to `30k` total steps:
    - config path: `outputs/act_dagger_i2_t0_rand400_train/checkpoints/last/pretrained_model/train_config.json`
    - `resume=true`, `steps=30000`, `save_freq=10000` (to limit checkpoint count).
- Verification:
  - Resume is valid (log continues from step `5K` onward, not reset to 0).
- Next gate:
  1. Finish `30k`.
  2. Evaluate `010000`, `020000`, `030000` under the exact same contract.
  3. If still all-zero, stop plain BC scaling and move to true DAgger relabeling implementation.

### 2026-03-06 ACT Stage R2c (long-horizon training test, completed)
- Resume run finished:
  - Train output: `outputs/act_dagger_i2_t0_rand400_train`
  - Resume log: `outputs/act_dagger_i2_t0_rand400_train_resume30k.log`
  - Final checkpoint: `030000`
- Eval sweep on resumed checkpoints:
  - Output root: `outputs/eval_act_dagger_i2_t0_rand400_ckpt_sweep_10k20k30k`
  - Contract: task 0, UR5e, relative, `256x256`, `fps=10`, `episode_length=260`, `init_states=false`, `n_episodes=10`.
  - Metrics:
    - `010000`: `0/10` (0.0%)
    - `020000`: `0/10` (0.0%)
    - `030000`: `0/10` (0.0%)
  - Summary:
    - `outputs/eval_act_dagger_i2_t0_rand400_ckpt_sweep_10k20k30k/summary.csv`
- Interpretation:
  - Additional optimization budget alone did not recover randomized-task success.
  - Plain BC scaling remains insufficient in this setup.

### 2026-03-06 ACT Stage R2d (control-head ablation: chunk size 1)
- Motivation:
  - Test whether ACT sequence chunking (`chunk_size=100`) was the blocker for one-step UR5 relative control.
- Train run:
  - Dataset: `outputs/lerobot_datasets/dagger_a0_t0_rand400_i2`
  - Output: `outputs/act_ablate_chunk1_t0_rand400_train`
  - Config change: `--policy.chunk_size=1 --policy.n_action_steps=1`
  - Steps: `3000` (`save_freq=1000`)
  - Log: `outputs/act_ablate_chunk1_t0_rand400_train.log`
  - Optimization remained healthy (loss ~`16.3 -> 0.99` by 3k).
- Eval sweep:
  - Output root: `outputs/eval_act_ablate_chunk1_t0_rand400_ckpt_sweep`
  - Checkpoints: `001000`, `002000`, `003000`
  - Contract: task 0, UR5e, relative, `256x256`, `fps=10`, `episode_length=260`, `init_states=false`, `n_episodes=10`.
  - Metrics:
    - `001000`: `0/10` (0.0%)
    - `002000`: `0/10` (0.0%)
    - `003000`: `0/10` (0.0%)
  - Summary:
    - `outputs/eval_act_ablate_chunk1_t0_rand400_ckpt_sweep/summary.csv`
- Interpretation:
  - Sequence chunking is not the primary blocker.
  - Dataset/control contract alignment is likely not sufficient for policy success; next step remains true policy-rollout relabeling (DAgger proper) or architecture/training-regime change.

### 2026-03-06 ACT Stage R2e (extended chunk-size-1 training)
- Motivation:
  - Avoid declaring failure from short budget by extending the same `chunk_size=1` run to `10k` steps without changing contract.
- Train resume:
  - Base run: `outputs/act_ablate_chunk1_t0_rand400_train` (from 3k)
  - Resume log: `outputs/act_ablate_chunk1_t0_rand400_train_resume10k.log`
  - Final checkpoint: `010000`
  - Optimization stayed stable and continued improving (loss ~`0.99 -> 0.35` from 3k to 10k).
- Eval results (same contract: task 0, UR5e, relative, `256x256`, `fps=10`, `episode_length=260`, `init_states=false`):
  - `008000`: `0/10` (0.0%)
  - `009000`: `0/10` (0.0%)
  - `010000`: `1/10` (10.0%)
  - `010000` re-check with larger sample:
    - Run: `outputs/eval_act_ablate_chunk1_t0_rand400_ckpt_sweep/010000_n20`
    - Result: `2/20` (10.0%)
- Summary artifact:
  - `outputs/eval_act_ablate_chunk1_t0_rand400_ckpt_sweep/summary_all.csv`
- Interpretation:
  - This is the first reproducible non-zero randomized success for ACT on this setup.
  - The end-to-end pipeline is capable of learning under this contract.
  - Progress is still low and non-monotonic across checkpoints; next step should be data/regime strengthening (true DAgger relabel loop) before switching back to SmolVLA.

### 2026-03-07 Init-state leak check + official reset alignment fix
- Problem investigated:
  - User-observed “same seed but slightly different objects” in eval/rollouts.
- Root cause found:
  - Local `LiberoEnv.reset()` applied `set_init_state(...)` before `env.reset()`, which diverged from official LeRobot ordering.
- Code fix:
  - File: `lerobot/src/lerobot/envs/libero.py`
  - Changes:
    - Apply `env.reset()` first, then `set_init_state(...)`.
    - Add init-state cycling with reset stride (`n_envs`) and modulo over init-state count.
    - Thread `n_envs` through env creation path.
- Verification:
  - Determinism probe after patch:
    - `init_states=false`: same seed delta `0.0`.
    - `init_states=true`: expected variation across resets due init-state cycling.
  - Multi-env stride probe:
    - env0/env1 init IDs advance by `+2` each reset when `n_envs=2`.
- Official reference used:
  - Upstream LeRobot `lerobot/src/lerobot/envs/libero.py` reset semantics (reset-first, then set-init-state):
    - https://github.com/huggingface/lerobot/blob/main/lerobot/src/lerobot/envs/libero.py

### 2026-03-07 Controlled-randomness collector mode (fixed bins + cube sweep)
- New collector mode implemented:
  - File: `lerobot/src/lerobot/scripts/lerobot_record_ur5_cube_sorting.py`
  - Added `--layout-curriculum-mode {none,cubes_sweep}`.
  - `cubes_sweep` behavior:
    - Fixed red/green bin positions.
    - Deterministic serpentine grid for cubes with small jitter.
    - Per-seed phase progression with constraint checks (spacing/reach/language).
- New CLI args:
  - `--layout-curriculum-red-bin-x/y`
  - `--layout-curriculum-green-bin-x/y`
  - `--layout-curriculum-grid-x/y`
  - `--layout-curriculum-jitter`
  - `--layout-curriculum-phase-stride`
  - `--layout-curriculum-cube-stride`
  - `--layout-curriculum-phase-tries`
- Validation run:
  - Dataset: `outputs/lerobot_datasets/tmp_curriculum_t0_smoke8`
  - Episodes: `8`, task `0` only, success while collecting: `8/8`
  - Artifact: `outputs/libero_collection_artifacts/tmp_curriculum_t0_smoke8_20260307_205357`
  - Dataset integrity: meta frames = parquet rows = `1192`
- Analysis-only verification:
  - Artifact: `outputs/libero_collection_artifacts/tmp_curriculum_analysis_20260307_205718`
  - Bins fixed exactly:
    - red bin spread `(0.0cm, 0.0cm)`
    - green bin spread `(0.0cm, 0.0cm)`
  - Cubes moved across table with controlled step sizes (non-zero avg deltas), and same-seed reproducibility passed:
    - `same_seed max_delta=0.0`, `diff_seed max_delta=0.153953`.

### 2026-03-07 SmolVLA gate on controlled dataset (one-task quick overfit)
- Train:
  - Output: `outputs/smolvla_curriculum_t0_smoke8_train`
  - Dataset: `tmp_curriculum_t0_smoke8`
  - Config: non-PEFT, `train_expert_only=false`, batch `1`, steps `1000`, checkpoints at `500` and `1000`.
  - Result: optimization healthy; loss dropped `~0.87 -> ~0.23`.
- Eval:
  - Output: `outputs/eval_smolvla_curriculum_t0_smoke8_ckpt1000_n2`
  - Contract: task0, UR5e, relative, `256x256`, `fps=10`, `episode_length=220`, `init_states=false`.
  - Metric: `0/2` success (0.0%).
- Interpretation:
  - Collector contract + init-state semantics are now in a cleaner state.
  - This short-run SmolVLA gate still does not solve the task; the likely blocker is data scale/coverage + training budget, not a single remaining schema bug.

### 2026-03-08 Stage D (clean rerun: fixed bins verification + one-task controlled-random full finetune)
- Objective:
  - Execute strict gate sequence: verify fixed-bin stability -> collect larger controlled-random one-task dataset -> full SmolVLA finetune (non-PEFT) -> checkpoint eval.

- Fixed-bin verification (re-check):
  - Command mode: `--analysis-only true --log-randomization-stats true --rand-stats-resets 20 --layout-curriculum-mode cubes_sweep`
  - Observed spread:
    - `sorting_bin_green_1`: `span_cm=(0.0, 0.0)`
    - `sorting_bin_red_1`: `span_cm=(0.0, 0.0)`
  - Seed reproducibility:
    - `same_seed max_delta=0.000000000000`
    - `diff_seed max_delta=0.153953`
  - Result: fixed bins are stable; cube motion varies as intended.

- Cleanup executed:
  - Removed stale failed overfit runs and temporary analysis datasets/artifacts.
  - Preserved known-good overfit proof:
    - `outputs/stageC_train_t0_det1ep`
    - `outputs/stageC_eval_t0_det1ep_ckpt_sweep`

- One-task controlled-random data collection:
  - Dataset: `outputs/lerobot_datasets/stageD_t0_ctrlrand240`
  - Mode: `task_id=0`, fixed bins, cube sweep, no disturbance, no domain-rand perturbations.
  - Parallel collection: `--num-collector-workers 2`
  - Final merge:
    - `episodes=240`
    - `frames=37678`
    - parquet rows = `37678`
    - task indices = `[0]`
    - task text in `meta/tasks.parquet` matched task 0 prompt.

- SmolVLA training (full finetune, non-PEFT):
  - Capacity probe:
    - `train_expert_only=false`, `batch_size=4` stable (no OOM).
  - Main run:
    - Output: `outputs/stageD_train_t0_ctrlrand240`
    - Config: non-PEFT, `train_expert_only=false`, `batch_size=4`, `steps=6000`, `save_freq=2000`
    - Checkpoints available: `002000`, `004000`, `006000`
    - Training signal: loss improved from ~`1.0` early to ~`0.07-0.09` by 6k.

- Eval gates (same contract for all):
  - Contract:
    - `--env.type=libero`
    - `--env.task=libero_ur5_cube_sorting`
    - `--env.task_ids=[0]`
    - `--env.control_mode=relative`
    - `--env.observation_height=256 --env.observation_width=256`
    - `--env.fps=10`
    - `--env.episode_length=180`
    - `--env.init_states=false`
  - Results (`n_episodes=5` each):
    - `002000`: `0/5` success (`outputs/stageD_eval_t0_ctrlrand240_ckpt2000_n5`)
    - `004000`: `0/5` success (`outputs/stageD_eval_t0_ctrlrand240_ckpt4000_n5`)
    - `006000`: `0/5` success (`outputs/stageD_eval_t0_ctrlrand240_ckpt6000_n5`)

- Gate decision:
  - One-task controlled-random SmolVLA remains at `0%`.
  - Do **not** promote to 4-task controlled-random training yet.
  - Next required action is a one-task regime pivot (not scaling task count).

- References used for protocol sizing/expectations:
  - Hugging Face LeRobot docs (SmolVLA fine-tuning starts from small episode counts, then scale):
    - https://huggingface.co/docs/lerobot/smolvla
  - LeRobot framework docs:
    - https://huggingface.co/docs/lerobot
- SmolVLA paper (model/training context):
  - https://arxiv.org/abs/2506.01844

### 2026-03-15 Stage E (strict deterministic same-layout one-task gate)
- Objective:
  - Remove layout randomness completely and test the strongest possible overfit contract:
    - one task only
    - same seed every episode
    - same object layout every episode
    - same eval seed/layout as collection
    - full SmolVLA finetuning, non-PEFT

- Deterministic collection setup:
  - Task: `task_id=0`
  - Prompt: `Pick the red cube closest to the robot and place it in the red bin`
  - Collection contract:
    - `--task-mode fixed`
    - `--fixed-task-id 0`
    - `--constant-seed-per-episode true`
    - `--seed 42`
    - `--layout-rand true`
    - `--domain-rand false`
    - `--teacher-action-disturbance false`
  - Verified from `attempts.jsonl`:
    - identical `scenario_name=middle_in_line_scatter`
    - identical `source_cube=sorting_cube_red_1`
    - identical `target_bin=sorting_bin_red_1`
    - identical source/target distances to EEF across episodes

- Datasets created:
  - Smoke set:
    - `outputs/lerobot_datasets/stageE_t0_samepos_smoke3`
    - `3` episodes, `423` frames
  - Main deterministic set:
    - `outputs/lerobot_datasets/stageE_t0_samepos40_v1`
    - `40` episodes, `5640` frames
    - `meta/tasks.parquet` contained only task `0`
    - all stored videos/artifacts matched the same fixed layout

- Smoke overfit run:
  - Output: `outputs/stageE_train_t0_samepos_smoke3_v1`
  - Config:
    - SmolVLA full finetune
    - `policy.use_peft=false`
    - `policy.train_expert_only=false`
    - `batch_size=4`
    - `steps=3000`
  - Optimization:
    - loss dropped from about `0.77` to about `0.04`
  - Exact same-layout eval checkpoints:
    - `001000`: `0.0` reward
    - `002000`: `0.0` reward
    - `003000`: `0.0` reward
  - Gate result:
    - even the 3-episode exact-layout smoke overfit did not produce a successful closed-loop rollout

- Main deterministic run:
  - Output: `outputs/stageE_train_t0_samepos40_v2`
  - Config:
    - SmolVLA full finetune
    - `policy.use_peft=false`
    - `policy.train_expert_only=false`
    - `batch_size=2`
    - planned `steps=6000`
    - checkpoints at `002000`, `004000`, `006000`
  - Training behavior:
    - resumed successfully through `002000 -> 004000 -> 006000`
    - final loss reached about `0.03-0.05`

- Exact same-layout eval contract:
  - Runner: `python3 -m lerobot.scripts.lerobot_eval_smolvla`
  - Contract:
    - suite `libero_ur5_cube_sorting`
    - task `0`
    - `seed=42`
    - `init_states=false`
    - `control_mode=relative`
    - `256x256`
    - `fps=10`
    - `episode_length=220`
    - `collector-layout-rand=true`
    - `collector-layout-curriculum-mode=none`
  - Non-interactive LIBERO config was required:
    - created `outputs/libero_config/config.yaml`
    - exported `LIBERO_CONFIG_PATH=/workspace/outputs/libero_config`

- Deterministic eval results:
  - `002000`:
    - output: `outputs/stageE_eval_t0_samepos40_ckpt002000`
    - result: `total_reward=[0.0]`
  - `004000`:
    - output: `outputs/stageE_eval_t0_samepos40_ckpt004000`
    - result: `total_reward=[0.0]`
  - `006000`:
    - output: `outputs/stageE_eval_t0_samepos40_ckpt006000`
    - result: `total_reward=[0.0]`

- Visual verification:
  - Extracted frames from `006000` rollout:
    - `outputs/stageE_eval_frames_006000/contact_sheet.png`
  - Observation:
    - this is a genuine behavioral failure, not a bad success flag
    - by the last frame the gripper is still hovering over the source red cube
    - it never performs a stable grasp or a completed place

- Operational issues encountered and handled:
  - LIBERO prompted for config on first eval import:
    - fixed by writing `outputs/libero_config/config.yaml`
  - Interrupted `lerobot-train` runs left orphaned GPU-resident processes:
    - had to explicitly kill stale trainer PIDs before later eval/resume steps
  - Resume must preserve the original total-step schedule:
    - resuming `002000 -> 004000` with `--steps=4000` rescales the LR schedule
    - correct continuation for this run was resume checkpoints with `--steps=6000`

- Verdict:
  - Under the strongest deterministic contract available here:
    - same task
    - same prompt
    - same seed
    - same layout
    - same eval contract
    - full SmolVLA finetuning
  - SmolVLA still remained `0.0` reward at `002000`, `004000`, and `006000`.
  - This is strong evidence that the current blocker is not task-randomization breadth.
  - The next step should target train-rollout mismatch or SmolVLA adaptation regime, not “collect more random one-task data of the same form”.

- Post-run diagnosis of the “close gripper then freeze” failure:
  - Root cause is in the demonstration structure around grasp, not only in the checkpoint quality.
  - In the collector revision used for Stage E, the demonstration inserted a pure closed-gripper hold before lift:
    - the grasp program ran `("hold", {"cmd": close_cmd, "n": close_steps})`
    - `--close-steps` defaulted to `24`
    - `_hold(...)` emitted zero XYZ action and only gripper/orientation commands
  - Dataset evidence from `stageE_t0_samepos40_v1`:
    - first close transition occurs at frame `42`
    - frames `42..65` have `gripper=+1.0` and exact `xyz=[0,0,0]`
    - lift only starts at frame `66`
  - Model/config evidence:
    - `outputs/stageE_train_t0_samepos40_v2/checkpoints/006000/pretrained_model/train_config.json` has:
      - `n_obs_steps=1`
      - `n_action_steps=1`
      - `chunk_size=50`
  - Why this breaks behavior:
    - during the close-hold window, consecutive observations are nearly identical
    - but the correct next action changes discontinuously from “stay closed and still” to “lift strongly upward”
    - with `n_obs_steps=1`, that mapping is not fully observable/Markov from the current frame alone
    - behavior cloning averages this ambiguity into a weak closed-gripper motion regime
  - Eval evidence:
    - in the `006000` rollout, the policy does not close at the demonstration close point (`42`); it closes very late (`118`)
    - after that close transition it mostly emits tiny Cartesian motions and hovers until episode end
    - visual check: `outputs/stageE_eval_frames_006000/contact_sheet.png`
  - Conclusion:
    - this is the same family of failure as the old scripted-collector stall, but now expressed through imitation:
      - the scripted teacher had an explicit phase counter, so it knew when to leave the close-hold and lift
      - SmolVLA does not have that phase variable in the current training contract, so it can get trapped in the close-hold regime

### 2026-03-15 Stage F deterministic recollect after grasp-phase fix

- Collector code change:
  - file: `lerobot/src/lerobot/scripts/lerobot_record_ur5_cube_sorting.py`
  - change:
    - replaced the old grasp-phase `close then hold` behavior with `close while beginning lift`
    - inserted a short intermediate target `cube_close_lift` before the normal lift target
    - added CLI arg `--pick-close-lift-z-offset` with validation against grasp/lift offsets
  - current implementation landmarks:
    - the `cube_close_lift` target and motion stage
    - the `--pick-close-lift-z-offset` CLI option
    - validation that the close-lift offset stays between the grasp and lift offsets

- Recollected deterministic one-task dataset:
  - dataset: `outputs/lerobot_datasets/stageF_t0_samepos40_v1`
  - artifacts: `outputs/libero_collection_artifacts/stageF_t0_samepos40_v1_20260315_131402`
  - contract:
    - task `0`
    - `seed=42`
    - `constant-seed-per-episode=true`
    - `layout-rand=true`
    - `layout-curriculum-mode=none`
    - `domain-rand=false`
    - `save-episode-mp4=true`
  - result:
    - `40/40` saved
    - `meta_episodes=40`
    - `meta_frames=5040`
    - all saved episodes were `steps=126`

- Dataset acceptance checks:
  - deterministic identity:
    - all `40` episodes have identical action traces and identical `observation.state` traces
    - `max_action_abs_diff_vs_ep0 = 0.0`
    - `max_state_abs_diff_vs_ep0 = 0.0`
  - grasp-phase fix present in saved parquet:
    - file: `outputs/lerobot_datasets/stageF_t0_samepos40_v1/data/chunk-000/file-000.parquet`
    - close transition still begins at frame `42`
    - first significant XYZ motion after close also occurs at frame `42`
    - delay from close to lift motion is now `0` frames
    - representative XYZ actions immediately after close:
      - `[0.033325, -0.010741, 0.157609]`
      - `[0.045129, -0.013002, 0.176597]`
      - `[0.054489, -0.014508, 0.171804]`

- SmolVLA full finetune on Stage F deterministic set:
  - output: `outputs/stageF_train_t0_samepos40_v1`
  - config:
    - `policy.use_peft=false`
    - `policy.train_expert_only=false`
    - `batch_size=2`
    - fresh run to `steps=2000`
  - training behavior:
    - loss dropped from about `0.76` at step `50` to about `0.06-0.08` near `2000`
    - checkpoint written at `002000`

- Deterministic eval at checkpoint `002000`:
  - output: `outputs/stageF_eval_t0_samepos40_ckpt002000`
  - contract:
    - same as Stage E deterministic gate
    - same task `0`
    - same `seed=42`
    - same collector layout replay (`collector-layout-rand=true`, `mode=none`)
  - operational note:
    - runner must use the container's existing LIBERO config at `/root/.libero/config.yaml`
    - exporting an empty `LIBERO_CONFIG_PATH` causes the LIBERO import prompt and breaks non-interactive eval
  - result:
    - `total_reward=[1.0]`
    - `done=[True]`
    - success reached at step `140`
    - rollout video:
      - `outputs/stageF_eval_t0_samepos40_ckpt002000/stageF_samepos40_ckpt002000_20260315_133824_1773581904511/rollout.mp4`

- Immediate verdict:
  - this collector change materially fixed the previous deterministic failure mode
  - the Stage E zero-motion grasp dwell was a real blocker
  - SmolVLA now succeeds on the exact same deterministic gate that previously stayed at `0.0` reward

### 2026-03-15 Stage G controlled-random task-0 gate

- Controlled-random dataset:
  - dataset: `outputs/lerobot_datasets/stageG_t0_ctrlrand220_v2`
  - artifacts: `outputs/libero_collection_artifacts/stageG_t0_ctrlrand220_v2_20260315_141311`
  - contract:
    - task `0` only
    - `layout-rand=true`
    - `layout-curriculum-mode=cubes_sweep`
    - `balance-source-sides=false`
    - `domain-rand=false`
    - `teacher-action-disturbance=false`
  - result:
    - `220/220` saved
    - `attempts=220`
    - `success_rate=1.000`
    - `meta_episodes=220`
    - `meta_frames=31034`

- Dataset verification:
  - `attempts.jsonl` and parquet agree:
    - `220` saved-success rows
    - parquet episode count `220`
    - task ids `[0]`
    - seeds span `43..262`
  - curriculum coverage:
    - source side counts:
      - `left=102`
      - `right=93`
      - `between=25`
  - grasp-phase fix remains present under controlled randomization:
    - close index range across episodes: `42..70`
    - median close index: `56`
    - no added close-hold delay in sampled beginning/middle/end episodes
  - action balance:
    - positive gripper fraction: `0.5083`
    - negative gripper fraction: `0.4917`

- SmolVLA full finetune on Stage G set, initial short run:
  - output: `outputs/stageG_train_t0_ctrlrand220_v2`
  - config:
    - `policy.use_peft=false`
    - `policy.train_expert_only=false`
    - `batch_size=2`
    - fresh run to `steps=4000`
  - checkpoint:
    - `004000`

- Eval at checkpoint `004000`:
  - outputs:
    - `outputs/stageG_eval_t0_ctrlrand220_ckpt004000_seed043`
    - `outputs/stageG_eval_t0_ctrlrand220_ckpt004000_seed153`
    - `outputs/stageG_eval_t0_ctrlrand220_ckpt004000_seed262`
  - result:
    - all three probe seeds failed with `total_reward=[0.0]`
  - frame reading:
    - seed `043`: coherent approach but no completed pick-place
    - seed `153`: reaches the correct red source cube but does not complete grasp/transport
    - seed `262`: reaches the correct red source cube and stays in local manipulation without success

- Continued same run to checkpoint `008000`:
  - first continuation was done by resuming to `steps=8000`
  - this produced a useful behavior checkpoint but is not the clean final regime because the scheduler was auto-rescaled to the shorter horizon
  - checkpoint:
    - `008000`

- Eval at checkpoint `008000`:
  - outputs:
    - `outputs/stageG_eval_t0_ctrlrand220_ckpt008000_seed043`
    - `outputs/stageG_eval_t0_ctrlrand220_ckpt008000_seed153`
  - result:
    - both probe seeds still fail with `total_reward=[0.0]`
  - frame reading:
    - seed `043`:
      - materially improved over `004000`
      - policy manipulates the correct red cube instead of only hovering
      - still fails to convert manipulation into a completed place
    - seed `153`:
      - remains a failure; no completed transport/place

- Continued to checkpoint `012000` on the true `30000`-step horizon:
  - resumed from `008000` with `--steps=30000`
  - this preserved the repo config's `30000`-step scheduler from that point onward
  - checkpoint:
    - `012000`
  - operational note:
    - `Ctrl-C` on the trainer session left a live `lerobot-train` process on GPU
    - that stale process caused a fake eval OOM until manually killed

- Eval at checkpoint `012000`:
  - output:
    - `outputs/stageG_eval_t0_ctrlrand220_ckpt012000_seed043`
  - result:
    - seed `043` still fails with `total_reward=[0.0]`
  - frame reading:
    - policy reaches the correct red cube
    - closes much earlier than at `008000`
    - enters grasp/lift-like motion (clear positive-Z actions appear)
    - still does not convert that into reliable transport-to-bin behavior

- Current verdict:
  - the controlled-random collector/eval contract is no longer the primary blocker
  - progress from `004000` -> `008000` -> `012000` is real at the behavior level
  - current failure is now inside the policy optimization/generalization regime for controlled-random layouts, not a gross dataset mismatch

- Additional continuation on the same run:
  - resumed from `012000` to `016000` on the same `30000`-step horizon
  - training trace became very strong by loss:
    - around `14K..16K`, loss repeatedly entered the `0.076..0.10` band
    - effective epoch coverage passed `1.0`
  - eval at `016000`:
    - output:
      - `outputs/stageG_eval_t0_ctrlrand220_ckpt016000_seed043`
    - result:
      - still `total_reward=[0.0]` on seed `043`
    - frame reading:
      - behavior regressed relative to `008000` and `012000`
      - policy no longer showed the earlier partial correct-red-cube manipulation
      - rollout remained stationary over the wrong source-cube region and never entered a valid transport phase

- Updated verdict after `016000`:
  - this particular continuation path is non-monotonic in behavior and should not be trusted as the production route
  - the next clean experiment should be a fresh long-horizon run from scratch on the same verified Stage G dataset, not further continuation of `stageG_train_t0_ctrlrand220_v2`

### 2026-03-15 Stage G fresh stable rerun for 250-step eval gate

- Goal:
  - repeat Stage G on the same verified dataset with a clean fresh run and evaluate checkpoints with a longer `250`-step horizon

- Clean run setup:
  - output:
    - `outputs/stageG_train_t0_ctrlrand220_v4_fresh30k_sf4k`
  - config:
    - fresh SmolVLA full finetune from `HuggingFaceVLA/smolvla_libero`
    - `policy.use_peft=false`
    - `policy.train_expert_only=false`
    - `batch_size=2`
    - `steps=30000`
    - `save_freq=4000`
    - `log_freq=100`
  - reason for restarting:
    - the prior `v2` continuation path became behaviorally non-monotonic by `016000`
    - a fresh stable run with earlier checkpoint cadence is the cleanest next gate

- Eval contract update for this branch:
  - future canary evals use:
    - `episode-length=250`
    - `max-steps=250`

- Eval at checkpoint `004000` with 250-step canary:
  - output:
    - `outputs/stageG_eval_t0_ctrlrand220_v4_ckpt004000_seed043_250`
  - result:
    - seed `043` still fails with `total_reward=[0.0]`
  - frame reading:
    - clear improvement over older zero-behavior regimes
    - policy manipulates the correct red source cube
    - still stalls before reliable transport/place

- Eval at checkpoint `008000` with 250-step canary:
  - output:
    - `outputs/stageG_eval_t0_ctrlrand220_v4_ckpt008000_seed043_250`
  - result:
    - seed `043` still fails with `total_reward=[0.0]`
  - frame reading:
    - stronger than `004000`
    - policy acquires and holds the correct red cube much more consistently
    - behavior now reaches closed-gripper transport-like motion
    - failure remains in completing transport-to-bin and final placement, not initial target selection

- Updated verdict after `008000`:
  - the fresh `v4` branch is materially healthier than the old `v2` continuation path
  - the next clean decision gate is `012000` on the same seed-`043`, `250`-step eval contract
  - no collector change is justified yet; continue the current clean 30K training branch first

- Eval at checkpoint `012000` with 250-step canary:
  - output:
    - `outputs/stageG_eval_t0_ctrlrand220_v4_ckpt012000_seed043_250`
  - result:
    - seed `043` still fails with `total_reward=[0.0]`
  - frame reading:
    - stronger than `008000`
    - policy transports the correct red cube substantially farther toward a place attempt
    - the failure is no longer pure hover/stall; it is a late transport/release failure
  - action-log reading:
    - first strong close starts at step `046`
    - main sustained close run is `069..156`
    - policy reopens at step `157` and remains effectively open afterward
    - this explains the near-miss: premature release before completing a valid placement

- Updated verdict after `012000`:
  - controlled-random Stage G on `v4` is now clearly in the regime of late-task failure, not target-identification failure
  - the next clean gate is `016000` on the exact same `250`-step seed-`043` canary
  - continue the current branch before touching the collector or dataset again

### 2026-03-15 Stage G corrected eval contract breakthrough

- Root-cause discovery:
  - the Stage G dataset was collected with fixed bin locations:
    - `layout_curriculum_red_bin_x = -0.2`
    - `layout_curriculum_green_bin_x = 0.0`
    - source: `outputs/libero_collection_artifacts/stageG_t0_ctrlrand220_v2_20260315_141311/run_config.json`
  - the policy-runner canary evals had been using the runner defaults instead:
    - `collector_layout_red_bin_x = 0.0`
    - `collector_layout_green_bin_x = -0.2`
  - consequence:
    - prior Stage G canaries were evaluated on a mirrored fixed-bin layout relative to training
    - the zero-reward interpretation of `004000/008000/012000/016000` under that mismatched contract was therefore invalid as a final policy verdict

- Corrected canary reruns with matched fixed-bin layout:
  - eval override:
    - `--collector-layout-red-bin-x -0.2`
    - `--collector-layout-red-bin-y -0.04`
    - `--collector-layout-green-bin-x 0.0`
    - `--collector-layout-green-bin-y -0.04`

- Permanent code fix:
  - file:
    - `lerobot/src/lerobot/scripts/lerobot_eval_smolvla.py`
  - change:
    - runner fixed-bin defaults now match collector defaults:
      - red `x=-0.2`
      - green `x=0.0`
    - runner now also seeds `random`, `numpy`, and `torch` from `--seed` and disables cuDNN benchmarking for reproducible canary evals
  - verification:
    - reran `012000`, seed `043`, with no explicit bin overrides
    - output:
      - `outputs/stageG_eval_t0_ctrlrand220_v4_ckpt012000_seed043_250_defaultfixed`
    - result:
      - success with `total_reward=[1.0]`

- Reproducibility check after seeding patch:
  - repeated `012000`, seed `043`, twice back-to-back with identical contract
  - outputs:
    - `outputs/stageG_eval_repro_a`
    - `outputs/stageG_eval_repro_b`
  - result:
    - both runs succeeded in `137` steps
  - conclusion:
    - the runner now gives stable canary outcomes for repeated same-seed evals

- Stable seeded baseline for checkpoint `012000`:
  - output root:
    - `outputs/stageG_eval_seeded5`
  - seeds `43..47`:
    - `43`: success
    - `44`: fail
    - `45`: fail
    - `46`: fail
    - `47`: fail
  - summary:
    - `1/5` success on the stable seeded baseline
  - interpretation:
    - Stage G task-0 controlled-random is now genuinely functional but not robust yet
    - scaling data on the same healthy contract remains the correct next move

- Corrected result at checkpoint `012000`, seed `043`:
  - output:
    - `outputs/stageG_eval_t0_ctrlrand220_v4_ckpt012000_seed043_250_binsfixed`
  - result:
    - success with `total_reward=[1.0]`
    - episode finished in `106` steps

- Corrected result at checkpoint `016000`, seed `043`:
  - output:
    - `outputs/stageG_eval_t0_ctrlrand220_v4_ckpt016000_seed043_250_binsfixed`
  - result:
    - success with `total_reward=[1.0]`
    - episode finished in `132` steps

- Corrected seed sweep for checkpoint `012000`:
  - output root:
    - `outputs/stageG_eval_t0_ctrlrand220_v4_ckpt012000_binsfixed_sweep`
  - seeds `43..47`:
    - `43`: success
    - `44`: fail
    - `45`: success
    - `46`: fail
    - `47`: fail
  - summary:
    - `2/5` success on the first corrected probe sweep

- Corrected seed sweep for checkpoint `016000`:
  - output root:
    - `outputs/stageG_eval_t0_ctrlrand220_v4_ckpt016000_binsfixed_sweep`
  - seeds `43..47`:
    - `43`: success
    - `44`: fail
    - `45`: fail
    - `46`: fail
    - `47`: fail
  - summary:
    - `1/5` success on the same corrected probe sweep

- Updated verdict after corrected sweeps:
  - Stage G controlled-random task-0 now genuinely works under the matched train/eval contract
  - best checkpoint among the tested corrected probes is `012000`, not `016000`
  - the next improvement step is not collector surgery; it is scaling the same healthy contract to a larger dataset and retraining

### 2026-03-15 Stage H larger dataset scaling run

- Goal:
  - keep the now-verified healthy Stage G contract
  - scale one-task controlled-random data volume from `220` to `440` episodes
  - retrain on the larger dataset and repeat corrected bin-matched sweeps

- Collection run started:
  - repo:
    - `stageH_t0_ctrlrand440_v1`
  - artifact root:
    - `outputs/libero_collection_artifacts/stageH_t0_ctrlrand440_v1_*`
  - contract:
    - task `0` only
    - `layout-curriculum-mode=cubes_sweep`
    - fixed bins:
      - red `(-0.2, -0.04)`
      - green `(0.0, -0.04)`
    - `domain-rand=false`
    - `teacher-action-disturbance=false`
    - `save-episode-mp4=false`
  - purpose:
    - improve success rate on the same healthy train/eval contract rather than debugging new collector logic
  - progress snapshot during this turn:
    - collection advanced past `140` episodes and `19872` frames while remaining healthy

### 2026-03-15 Collector source repair during Stage H

- While Stage H `v1` was already running successfully, the on-disk source for
  `lerobot/src/lerobot/scripts/lerobot_record_ur5_cube_sorting.py` was found to be
  syntactically broken from a partial timeout-patch application.
- Impact:
  - the active collector process was unaffected because it had already imported
    the module before the bad edit
  - future restarts would have failed immediately on parse
- Fix applied:
  - rebuilt `_run_attempt(...)` with correct control flow
  - preserved the working `close-while-beginning-lift` grasp logic
  - kept bounded wall-clock timeout checks in `_move_to(...)` / `_hold(...)`
  - added CLI arg `--attempt-timeout-s` with validation
  - verified with `python3 -m py_compile`
- Operational verdict:
  - keep Stage H `v1` running
  - use the repaired source for any future Stage H restart or subsequent
    controlled-random collections

### 2026-03-15 Stage G resume-to-20k verdict

- Resume run:
  - source train:
    - `outputs/stageG_train_t0_ctrlrand220_v4_fresh30k_sf4k`
  - resumed from:
    - checkpoint `016000`
  - resumed horizon:
    - `30000`
  - actual decision checkpoint written:
    - `020000`

- Canary eval at `020000`:
  - output:
    - `outputs/stageG_eval_t0_ctrlrand220_v4_ckpt020000_seed043_250_defaultfixed`
  - contract:
    - same corrected runner defaults
    - `collector-layout-rand=true`
    - `collector-layout-curriculum-mode=cubes_sweep`
    - fixed bins:
      - red `(-0.2, -0.04)`
      - green `(0.0, -0.04)`
    - `seed=43`
    - `episode_length=250`
    - `max_steps=250`
  - result:
    - failure
    - `total_reward=[0.0]`
    - maxed out at `250` steps
  - behavioral reading:
    - same late-step hover/hesitation failure mode reappeared
    - this checkpoint is worse than the earlier `012000` canary on the same corrected contract

- Decision:
  - do not continue the Stage G `020000+` branch as the primary path
  - keep `012000` as the best known checkpoint on the `220`-episode dataset
  - move the next real attempt to the larger Stage H dataset
  - for Stage H, save checkpoints densely in the early regime instead of waiting for late checkpoints:
    - target `save_freq=2000`
    - evaluate from `006000` onward in `2000`-step increments

### 2026-03-15 Stage H 440-episode task-0 controlled-random verdict

- Dataset:
  - `outputs/lerobot_datasets/stageH_t0_ctrlrand440_v1`
  - finalized at:
    - `440` episodes
    - `62119` frames
  - contract:
    - task `0` only
    - `layout-curriculum-mode=cubes_sweep`
    - fixed bins:
      - red `(-0.2, -0.04)`
      - green `(0.0, -0.04)`
    - `domain-rand=false`
    - `teacher-action-disturbance=false`

- Train run:
  - output:
    - `outputs/stageH_train_t0_ctrlrand440_v1_fresh30k_sf2k`
  - policy:
    - SmolVLA full finetune
    - `train_expert_only=false`
  - schedule:
    - original `30000`-step horizon
    - dense checkpointing at `2000`-step intervals

- Checkpoint `004000`:
  - canary eval:
    - `outputs/stageH_eval_t0_ctrlrand440_v1_ckpt004000_seed043_250_defaultfixed`
  - result:
    - success
    - `total_reward=[1.0]`
    - success at step `103`
  - visual verification:
    - `outputs/stageH_eval_frames_004000/contact_sheet.png`
    - `outputs/stageH_eval_frames_004000/late_strip.png`
    - frame reading confirmed a real success:
      - the policy grasped the correct source red cube
      - transported that same cube into the red-bin region before reward fired
  - seeded sweep on `43..47`:
    - root:
      - `outputs/stageH_eval_seeded5_ckpt004000`
    - result:
      - `1/5`
      - success: `43`
      - fail: `44,45,46,47`

- Checkpoint `006000`:
  - canary eval:
    - `outputs/stageH_eval_t0_ctrlrand440_v1_ckpt006000_seed043_250_defaultfixed`
  - result:
    - failure
    - `total_reward=[0.0]`
    - maxed out at `250` steps
  - behavioral reading:
    - transport-phase oscillation / non-committal placement
    - clearly worse than `004000` on the same seed and contract

- Resume control:
  - a first resume attempt using `--steps=6000` was aborted because it compressed the scheduler horizon and changed the optimization regime
  - the valid comparison run was restarted with `--steps=30000` and stopped after the real `006000` checkpoint was written

- Decision:
  - keep `004000` as the best Stage H checkpoint
  - do not continue pushing later checkpoints on this `440`-episode run
  - move next to data scaling on the same healthy contract rather than more training depth on the same dataset

### 2026-03-16 Stage I start: same contract, broader coverage

- Reason:
  - Stage H `004000` achieved a real canary success on seed `43`, but the seeded sweep stayed at `1/5`
  - Stage H `006000` regressed on the same canary
  - the healthy interpretation is:
    - contract is now correct
    - more data helps
    - later checkpoints on the same `440`-episode run do not solve the remaining coverage gap

- New collection run started:
  - repo:
    - `stageI_t0_ctrlrand880_v1`
  - artifact root:
    - `outputs/libero_collection_artifacts/stageI_t0_ctrlrand880_v1_*`
  - contract:
    - task `0` only
    - `layout-curriculum-mode=cubes_sweep`
    - fixed bins:
      - red `(-0.2, -0.04)`
      - green `(0.0, -0.04)`
    - `domain-rand=false`
    - `teacher-action-disturbance=false`
    - `save-episode-mp4=false`
    - `fps=10`
    - `max_steps_per_episode=180`
    - `observation=256x256`
  - coverage change:
    - `440` episodes -> `880` episodes

- Expected next gate after collection:
  - fresh full SmolVLA finetune on `stageI_t0_ctrlrand880_v1`
  - early checkpoint sweep
  - compare `seed 43` canary first, then the `43..47` sweep against the current Stage H baseline of `1/5`

### 2026-03-16 Phase 1 implementation start: layout-identity split support

- Goal:
  - begin the first real held-out generalization path without stopping the ongoing `stageI` same-distribution run
  - split by curriculum layout identity, not raw seed

- Collector implementation:
  - file:
    - `lerobot/src/lerobot/scripts/lerobot_record_ur5_cube_sorting.py`
  - added curriculum layout identity metadata for `cubes_sweep`:
    - `curriculum_anchor_indices`
    - `curriculum_anchor_points`
    - `curriculum_cell_signature`
  - added split hashing:
    - stable hash of `curriculum_cell_signature`
    - bucketed by `--curriculum-split-modulus`
  - added CLI:
    - `--curriculum-split {all,train,val,test}`
    - `--curriculum-split-modulus`
    - `--curriculum-split-train-buckets`
    - `--curriculum-split-val-buckets`
    - `--curriculum-split-test-buckets`

- Important fix:
  - first implementation filtered the split after a full rollout
  - this was wrong for Phase 1 because val/test collection burned entire successful demos just to discard them
  - fixed by moving split rejection into `_run_attempt()` immediately after reset + layout sampling and before the teacher rollout starts
  - the post-rollout filter remains as a safety backstop

- Audit collections kept separate from `stageI`:
  - train:
    - dataset:
      - `outputs/lerobot_datasets/phase1_train_audit_v1`
    - artifacts:
      - `outputs/libero_collection_artifacts/phase1_train_audit_v1_20260316_055225`
    - saved:
      - seed `43`
      - split `train`
      - signature:
        - `sorting_cube_green_1:43|sorting_cube_green_2:13|sorting_cube_red_1:32|sorting_cube_red_2:2`
    - video:
      - `outputs/libero_collection_artifacts/phase1_train_audit_v1_20260316_055225/videos/episode_00001_task000_seed43_success.mp4`
  - val:
    - dataset:
      - `outputs/lerobot_datasets/phase1_val_audit_v1`
    - artifacts:
      - `outputs/libero_collection_artifacts/phase1_val_audit_v1_20260316_055225`
    - saved:
      - seed `77`
      - split `val`
      - signature:
        - `sorting_cube_green_1:28|sorting_cube_green_2:47|sorting_cube_red_1:17|sorting_cube_red_2:36`
    - attempts:
      - `35`
    - split-filter drops:
      - `34`
    - video:
      - `outputs/libero_collection_artifacts/phase1_val_audit_v1_20260316_055225/videos/episode_00001_task000_seed77_success.mp4`
  - test:
    - dataset:
      - `outputs/lerobot_datasets/phase1_test_audit_v1`
    - artifacts:
      - `outputs/libero_collection_artifacts/phase1_test_audit_v1_20260316_055225`
    - saved:
      - seed `49`
      - split `test`
      - signature:
        - `sorting_cube_green_1:0|sorting_cube_green_2:19|sorting_cube_red_1:38|sorting_cube_red_2:12`
    - attempts:
      - `7`
    - split-filter drops:
      - `6`
    - video:
      - `outputs/libero_collection_artifacts/phase1_test_audit_v1_20260316_055225/videos/episode_00001_task000_seed49_success.mp4`

- Verification:
  - saved train/val/test signatures are pairwise disjoint
  - `stageI` remained running during the Phase 1 implementation audit

- Current limitation:
  - the split logic is correct, but split density is uneven under the current sequential seed walk:
    - train was immediate
    - test needed `7` attempts
    - val needed `35` attempts
  - this is acceptable for the audit, but before large-scale Phase 1 collection we likely need one more layer:
    - either a seed-prescan helper
    - or per-signature balancing / quotas
  - otherwise the full train/val/test collections will be correct but inefficient and still biased toward frequently repeated curriculum signatures

### 2026-03-16 Phase 1 full collection start: balanced seed-list path

- Reason:
  - split filtering is now correct
  - but naive sequential seed walking is too inefficient for real val/test collection
  - v1 full Phase 1 therefore uses:
    - a seed catalog over the exact same healthy contract
    - balanced seed selection by `curriculum_cell_signature`
    - explicit `--seed-list-file` collection

- Collector change:
  - added `--seed-list-file` to:
    - `lerobot/src/lerobot/scripts/lerobot_record_ur5_cube_sorting.py`
  - when set:
    - collection consumes explicit seeds in order
    - does not use `seed + total_attempts`
  - this is the path the full Phase 1 collections will use

- Catalog builder:
  - added:
    - `scripts/build_phase1_seed_catalog.py`
  - behavior:
    - scans seeds under the exact current contract
    - computes split + `curriculum_cell_signature`
    - writes:
      - `train_seeds.txt`
      - `val_seeds.txt`
      - `test_seeds.txt`
      - `catalog_rows.jsonl`
      - `summary.json`
    - selection is round-robin across signatures with per-signature quotas
    - supports extra seed buffers so collectors have slack for rollout failures

- Probe verification:
  - seed-list path verified with:
    - dataset:
      - `outputs/lerobot_datasets/tmp_phase1_seedlist_verify`
    - artifact:
      - `outputs/libero_collection_artifacts/tmp_phase1_seedlist_verify_20260316_061354`
    - first selected train seed:
      - `59`
    - result:
      - `1/1` successful save

- Phase 1 v1 targets:
  - train:
    - `160` episodes
  - val:
    - `32` episodes
  - test:
    - `32` episodes
  - seed buffers:
    - train `+32`
    - val `+16`
    - test `+16`
  - per-signature caps:
    - train `8`
    - val `2`
    - test `2`

- Running now:
  - ongoing same-distribution collection kept alive:
    - `stageI_t0_ctrlrand880_v1`
  - full Phase 1 catalog build running:
    - output dir:
      - `outputs/phase1_seed_catalog_t0_v2`
    - scan:
      - seeds `43..900`
  - automatic launcher armed:
    - waits for the three seed-list files
    - then starts:
      - `phase1_t0_train_v1`
      - `phase1_t0_val_v1`
      - `phase1_t0_test_v1`
    - with:
      - `--save-episode-mp4 true`
      - `--episode-video-view side_by_side`
      - exact split-correct seed lists

- Launch logs:
  - host-side watcher:
    - `outputs/phase1_launch_logs_v1/`

### 2026-03-16 Phase 1 full split collection finalized

- Verified finalized split datasets:
  - train:
    - dataset: `outputs/lerobot_datasets/phase1_t0_train_v1`
    - artifacts: `outputs/libero_collection_artifacts/phase1_t0_train_v1_20260316_065724`
    - episodes: `160`
    - frames: `21016`
  - val:
    - dataset: `outputs/lerobot_datasets/phase1_t0_val_v1`
    - artifacts: `outputs/libero_collection_artifacts/phase1_t0_val_v1_20260316_065724`
    - episodes: `32`
    - frames: `4339`
  - test:
    - dataset: `outputs/lerobot_datasets/phase1_t0_test_v1`
    - artifacts: `outputs/libero_collection_artifacts/phase1_t0_test_v1_20260316_065724`
    - episodes: `32`
    - frames: `4428`
- Split integrity:
  - train unique signatures: `21`
  - val unique signatures: `4`
  - test unique signatures: `6`
  - signature overlap:
    - train/val: `0`
    - train/test: `0`
    - val/test: `0`
  - seed overlap:
    - train/val: `0`
    - train/test: `0`
    - val/test: `0`
- Saved side-by-side MP4 counts:
  - train: `160`
  - val: `32`
  - test: `32`
- Example videos:
  - train:
    - `outputs/libero_collection_artifacts/phase1_t0_train_v1_20260316_065724/videos/episode_00160_task000_seed472_success.mp4`
  - val:
    - `outputs/libero_collection_artifacts/phase1_t0_val_v1_20260316_065724/videos/episode_00032_task000_seed567_success.mp4`
  - test:
    - `outputs/libero_collection_artifacts/phase1_t0_test_v1_20260316_065724/videos/episode_00032_task000_seed343_success.mp4`

### 2026-03-16 Phase 1 SmolVLA train start

- Started full SmolVLA finetune on train split only:
  - output: `outputs/phase1_train_smolvla_t0_v1`
  - dataset: `outputs/lerobot_datasets/phase1_t0_train_v1`
  - model: `HuggingFaceVLA/smolvla_libero`
  - mode:
    - `use_peft=false`
    - `train_expert_only=false`
  - batch size: `2`
  - steps: `30000`
  - save freq: `2000`
  - eval freq: `0`
- Startup verification:
  - train split loaded correctly
  - full finetune flags applied correctly
  - run started inside Docker with CUDA target

### 2026-03-16 Phase 1 train stop at 8000 + held-out sweep start

- User-requested stop point:
  - allowed train to write checkpoint `008000`
  - then stopped the run
- Saved checkpoints available:
  - `outputs/phase1_train_smolvla_t0_v1/checkpoints/002000`
  - `outputs/phase1_train_smolvla_t0_v1/checkpoints/004000`
  - `outputs/phase1_train_smolvla_t0_v1/checkpoints/006000`
  - `outputs/phase1_train_smolvla_t0_v1/checkpoints/008000`
- Added eval driver:
  - `scripts/run_phase1_eval_sweep.py`
  - purpose:
    - evaluate `002000/004000/006000/008000`
    - on held-out val seeds and held-out test seeds
    - write per-seed `result.json`
    - write per-split `summary.json`
    - write aggregate `summary.csv` and `final_summary.json`
- Sweep root:
  - `outputs/phase1_eval_sweep_ckpt_2k_8k`
- Operational issue encountered:
  - the trainer PTY exited on `Ctrl-C`, but container-side `lerobot-train` kept running and held ~`5.1 GiB` of GPU memory
  - had to kill the residual trainer process inside Docker before eval could start
- Current sweep state:
  - running checkpoint `002000`
  - split `val`
  - seed `84` in progress
  - completed:
    - seed `77` => failure
      - `outputs/phase1_eval_sweep_ckpt_2k_8k/002000/val/seed_77/result.json`

### 2026-04-02 Gazebo Runner Realignment (`lerobot_eval_smolvla_gazebo.py`)
- Objective:
  - Make Gazebo UR5 replay the exact SmolVLA LIBERO 7D action trajectory under the current UR5 cube-sorting contract.
  - Keep all smoke outputs under `outputs/gazebo` and overwrite a single latest action trace for later real-UR5 transmission.
- File updated:
  - `lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py`
- Core fixes:
  - Removed reliance on implicit start-pose rotation compensation by adding explicit startup-alignment verification against the processed LIBERO `observation.state` pose.
  - Kept replay contract strict and project-correct:
    - action layout: `[dx, dy, dz, droll, dpitch, dyaw, gripper]`
    - `pos_scale=0.016`
    - `rot_scale=0.2`
    - `delta_reference=commanded`
    - `frame_align_rotation_mode=identity`
  - Added `pose_from_joint_values(...)` to compute nominal Gazebo startup pose directly from the URDF for verification.
  - Added first-class startup-alignment reporting to `run_meta.json` / summary output.
  - Corrected the default Gazebo startup preset. The previous preset was no longer aligned with the current UR5-with-cameras URDF. The corrected preset is:
    - `[0.420388076582699, -3.539260814713091, 1.9501302305413324, 0.05894603886087942, -1.551162746322047, -1.1014009159833484]`
  - Corrected stale workspace defaults. The old defaults clipped valid LIBERO targets (`x_min=0.2`), which broke trajectory fidelity immediately. New defaults:
    - `x=[-0.65, 0.35]`
    - `y=[-0.55, 0.55]`
    - `z=[0.75, 1.35]`
  - Kept action trace overwrite behavior at:
    - `outputs/gazebo/latest_policy_actions.jsonl`
  - Added explicit video frame counters/warnings so future runs report when Gazebo image topics are not delivering frames.
- Important debugging findings:
  - The first attempted startup preset solve was wrong because it matched raw `robot_state.eef` orientation instead of the processed `observation.state` convention actually used by SmolVLA.
  - Once matched against `observation.state`, startup alignment became effectively exact.
- Verified smoke run:
  - Checkpoint:
    - `outputs/train_laptop_task0/checkpoints/016000/pretrained_model`
  - Run dir:
    - `outputs/gazebo/smoke_task0_ckpt016000_20260402_003136_1775089896381`
  - Strict startup alignment passed:
    - `actual_vs_libero_pos_err_m = 3.2621704756223787e-06`
    - `actual_vs_libero_rot_err_rad = 1.1197012977473467e-05`
  - 40-step trajectory replay summary:
    - `absolute_pos_err_mean_m = 0.041869339966139`
    - `absolute_pos_err_max_m = 0.06643560590557866`
    - `absolute_rot_err_mean_rad = 0.11052418030007276`
    - `absolute_rot_err_max_rad = 0.18945462494445384`
    - `delta_pos_err_mean_m = 0.0036150018016985154`
    - `delta_pos_err_max_m = 0.008456347780397925`
    - `delta_rot_err_mean_rad = 0.011221576260476984`
    - `delta_rot_err_max_rad = 0.023757027222245295`
  - Action trace output:
    - `outputs/gazebo/latest_policy_actions.jsonl`
    - `outputs/gazebo/latest_policy_actions.meta.json`
- Short QoS verification run:
  - Run dir:
    - `outputs/gazebo/smoke_task0_ckpt016000_qos_20260402_003326_1775090006172`
  - Added `qos_profile_sensor_data` for Gazebo image subscriptions.
  - 10-step replay remained clean:
    - `absolute_pos_err_mean_m = 0.016696205109938588`
    - `delta_pos_err_mean_m = 0.003955963763461641`
    - `delta_rot_err_mean_rad = 0.010173410886379974`
  - Gazebo image topics still did not yield frames in this launch path, so only `libero_rollout.mp4` was created. The runner now warns explicitly when that happens.
- Gazebo camera status:
  - URDF camera topic names are correct:
    - `/agentview_image/image_raw`
    - `/robot0_eye_in_hand_image/image_raw`
  - The current headless launch/controller path successfully executes trajectory goals, but rendered ROS image frames are still absent in the smoke runs. This is now surfaced as a launch/plugin issue, not hidden as a runner issue.


### 2026-04-02 Gazebo Runner Follow-up (camera publication isolation)
- Probed Gazebo camera topics directly inside `lerobot-ur5sim` after launch.
- Result:
  - controller topics and joint-state topics exist and are healthy
  - image topics never appear:
    - `/agentview_image/image_raw`
    - `/robot0_eye_in_hand_image/image_raw`
- Evidence:
  - `outputs/gazebo/container_topic_probe_20260402_054018/probe.txt`
  - `outputs/gazebo/container_topic_probe_20260402_054018/launch.log`
- Interpretation:
  - the SmolVLA -> Gazebo action replay path is not the blocker anymore
  - the remaining missing comparison video is caused by Gazebo camera plugin/sensor instantiation, not by policy replay or startup alignment
- Tried a ROS 2-style camera xacro migration in `cam_on_base.xacro` and `cam_on_hand.xacro`.
- Result:
  - `gzserver` died during spawn under that variant
  - reverted the xacro changes and rebuilt the ROS workspace to keep the simulation usable
- Revert/build verification:
  - `docker exec lerobot-ur5sim bash -lc "cd /workspace/ros2_ws && colcon build --packages-select ros2srrc_ur5_gazebo lerobot_ur5_sim --merge-install"`
- Current runner verdict:
  - startup pose alignment is effectively exact
  - trajectory tracking is materially aligned and logged per step
  - action trace overwrite file is generated at `outputs/gazebo/latest_policy_actions.jsonl`
  - Gazebo image capture remains a separate simulation-stack issue

### 2026-04-02 Gazebo Runner Follow-up (GUI/client recovery + task-frame comparison render)
- Focus:
  - restore Gazebo GUI launch
  - verify the `train_laptop_task0` checkpoint `016000` on a known-good seed from `outputs/eval_laptop_task0`
  - replace the misleading blank/flat Gazebo camera video with a truthful motion-comparison fallback when RGB topics are dead
- Reference seed/checkpoint used throughout:
  - checkpoint: `outputs/train_laptop_task0/checkpoints/016000/pretrained_model`
  - seed: `327`
  - matching LIBERO success artifact:
    - `outputs/eval_laptop_task0/016000/seed_327_20260401_202920_1775075360956/episode_seed327_task0.jsonl`
- Root cause of the GUI regression:
  - the runner-side Gazebo launch path had been forcing software/headless GL environment variables even when GUI mode was requested
  - the built-in `gzclient` spawned by `gazebo.launch.py` also crashes in this container on the `iris`/`dri3` path
- Fix applied in `lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py`:
  - stopped treating GUI mode like headless mode
  - switched back to server-first launch (`gui:=false` in the ROS launch path when GUI is requested), then explicitly launch a standalone `gzclient`
  - made standalone `gzclient` use software rendering (`LIBGL_ALWAYS_SOFTWARE=1`, `MESA_LOADER_DRIVER_OVERRIDE=llvmpipe`, `LIBGL_DRI3_DISABLE=1`) after scrubbing conflicting Qt/Python env vars
- Verification of GUI path:
  - keep-alive probe run:
    - `outputs/gazebo/task0_ckpt016000_seed327_v19guikeep_20260402_111141_1775128301844`
  - after the runner exited with `--keep-launched-gazebo`, both processes were still alive:
    - `gzserver /workspace/outputs/gazebo/task0_ckpt016000_seed327_v19guikeep_20260402_111141_1775128301844/generated_ur5_tabletop.world ...`
    - `gzclient --verbose`
  - launch log no longer contained any `gzclient` crash entry for that run; only `gzserver` GL warnings remained
- RGB camera status:
  - raw Gazebo overhead topic is still publishing blank/flat image frames in this container
  - the runner now detects that and transparently switches the saved Gazebo video to a state-based comparison render instead of writing a fake frozen-gray MP4
- Comparison-render fix:
  - earlier fallback render mixed the robot in Pinocchio/task coordinates with objects in spawned Gazebo world coordinates, which made the start frame look wrong even though the trajectory tracking was numerically correct
  - the comparison renderer now draws robot + bins + cubes in the same task frame used by LIBERO actions/states
- Verified short camera/render probes:
  - `outputs/gazebo/task0_ckpt016000_seed327_v15camalign_20260402_105826_1775127506557`
  - `outputs/gazebo/task0_ckpt016000_seed327_v16taskframerender_20260402_110232_1775127752096`
  - `outputs/gazebo/task0_ckpt016000_seed327_v17rendergui_20260402_110638_1775127998343`
- Best current longer validation run:
  - `outputs/gazebo/task0_ckpt016000_seed327_v18long_20260402_110823_1775128103566`
  - startup alignment remained effectively exact:
    - `actual_vs_libero_pos_err_m = 3.6535285240339046e-06`
    - `actual_vs_libero_rot_err_rad = 1.0475630541910476e-05`
  - 25-step tracking stayed tight:
    - `absolute_pos_err_mean_m = 0.005905991017603255`
    - `absolute_pos_err_max_m = 0.007972453624630707`
    - `delta_pos_err_mean_m = 0.0007733327847594964`
    - `delta_pos_err_max_m = 0.0022270767226362682`
    - `absolute_rot_err_mean_rad = 0.0013788007336554867`
    - `delta_rot_err_mean_rad = 0.0011409699080247853`
  - saved comparison artifacts:
    - `outputs/gazebo/task0_ckpt016000_seed327_v18long_20260402_110823_1775128103566/start_pair.png`
    - `outputs/gazebo/task0_ckpt016000_seed327_v18long_20260402_110823_1775128103566/end_pair.png`
    - `outputs/gazebo/task0_ckpt016000_seed327_v18long_20260402_110823_1775128103566/comparison_contact_sheet.png`
    - `outputs/gazebo/task0_ckpt016000_seed327_v18long_20260402_110823_1775128103566/comparison_rollout.mp4`
- Practical verdict after this pass:
  - the Gazebo robot is not stuck; trajectory goals are being executed and tracked closely
  - the previous “stuck robot” video symptom came from a dead Gazebo RGB path, not from the action bridge
  - the reset/start pose between LIBERO and Gazebo is now numerically exact to within micrometers / ~1e-5 rad
  - GUI recovery in this container depends on the standalone `gzclient` path, not the `gazebo.launch.py` built-in client path
  - the remaining gap is visual camera fidelity of the comparison render, not the actual control trajectory
### 2026-04-02 Gazebo Runner Rework (joint replay + official LIBERO camera pose)
- Orientation check on the saved LIBERO bridge video:
  - Compared `outputs/eval_laptop_task0/016000/seed_327_20260401_202920_1775075360956/rollout.mp4` vs `outputs/gazebo/task0_ckpt016000_seed327_v18long_20260402_110823_1775128103566/libero_rollout.mp4`.
  - Best frame transform was `identity` (MAE `0.3314`).
  - `rot180` was much worse (MAE `61.0478`).
  - Verdict: the saved LIBERO bridge MP4 was not the root cause of the Gazebo mismatch.
- Verified raw LIBERO reset observation exposes the exact 6-joint UR5e vector under `obs["robot_state"]["joints"]["pos"]`:
  - reset q = `[-0.4700021, -1.7349845, 2.4799549, -2.2749512, -1.5899999, -1.9910003]`
  - this matches the official robosuite UR5e init-qpos contract used by LIBERO.
- Reworked `lerobot_eval_smolvla_gazebo.py` to stop defaulting to the old pose-matched Gazebo branch:
  - startup joints now default to `startup_joints_mode=libero_obs`
  - `command_source` now defaults to `libero_next_joints`
  - Gazebo replays the next LIBERO joint vector directly instead of reconstructing the motion through IK by default
  - startup logs now include joint-level error, not just pose error
  - action trace now includes `target_joint_values`
- Added joint-convergence wait for joint-replay mode:
  - `--command-joint-tol-rad` default `0.01`
  - runner now waits for UR5 joints to get close to the commanded LIBERO joint target before advancing to the next step
- Updated the Gazebo base camera Xacro to use the official LIBERO `agentview` camera pose from `libero_tabletop_manipulation.py` instead of the earlier hand-tuned guess:
  - world x updated to `1.3186131746834771`
  - z updated to `1.6103500240372423`
  - RPY updated from the direct conversion of the LIBERO quaternion
- Rebuilt ROS packages:
  - `ros2srrc_ur5_gazebo`
  - `lerobot_ur5_sim`
- Verification run after the joint-replay change:
  - run: `outputs/gazebo/task0_ckpt016000_seed327_jointreplay_v2_20260402_172344_1775150624459`
  - startup joint error:
    - `startup_joint_l2_err_rad = 3.12110362004993e-06`
    - `startup_joint_linf_err_rad = 3.0306201808105726e-06`
  - 10-step trajectory tracking:
    - `absolute_pos_err_mean_m = 0.0036626824165035413`
    - `absolute_pos_err_max_m = 0.005399369551315701`
    - `absolute_rot_err_mean_rad = 0.0015158532228246049`
    - `absolute_rot_err_max_rad = 0.00437049033601904`
    - `delta_pos_err_mean_m = 0.0009035248053614917`
    - `delta_pos_err_max_m = 0.0027456840276001387`
    - `delta_rot_err_mean_rad = 0.0013737924976800942`
    - `delta_rot_err_max_rad = 0.0034816158148338492`
  - This is materially better than the previous pose-replay run on the same seed.
- Remaining limitation:
  - The actual Gazebo RGB topic `/agentview_image/image_raw` still comes through as blank/flat in headless mode in this container, so the comparison MP4 still falls back to the live state-render path.
  - The motion bridge itself is now driven from the same LIBERO reset joints and next-step joint trajectory; the remaining gap is the Gazebo camera/render path, not the joint trajectory source.


### 2026-04-02 Gazebo Runner Fixes (GUI + cube-sorting camera + handedness)
- Root causes verified:
  - `gzclient` launch was failing because Gazebo was resolving Qt plugins through the Python / OpenCV plugin path instead of the system Qt plugin path.
  - The previous Gazebo camera xacro was matched against the generic tabletop LIBERO camera, not the cube-sorting suite override.
  - The previous side-by-side fallback render mixed Gazebo-world robot coordinates with LIBERO-frame object coordinates, which made the start pose look wrong even when joints matched.
  - Raw Gazebo frames were horizontally mirrored relative to the saved LIBERO rollout because Gazebo's default camera frame and the MuJoCo/OpenGL-style saved LIBERO view do not share the same handedness.
- Code changes:
  - `lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py`
    - switched GUI launch to explicit system Qt plugin paths (`/usr/lib/x86_64-linux-gnu/qt5/plugins` and `/usr/lib/x86_64-linux-gnu/qt5/plugins/platforms`)
    - added render-frame mapping for robot links in `GazeboStateRenderer`
    - changed aligned-start logging to report both raw and aligned pose errors
    - added `--gazebo-video-flip` and defaulted the saved Gazebo video path to horizontal flip for raw camera frames
    - kept direct `libero_next_joints` replay as the default command source
  - `ros2_ws/src/ros2srrc_ur5_gazebo/urdf/cam_on_base_params.xacro`
    - updated to the official cube-sorting `agentview` pose from `libero_cube_sorting_manipulation.py`
    - camera position now matches cube-sorting override (`x=1.36, y=0.0, z=1.70` in Gazebo world)
  - `ros2_ws/src/ros2srrc_ur5_gazebo/urdf/cam_on_base.xacro`
  - `ros2_ws/src/ros2srrc_ur5_gazebo/urdf/cam_on_hand.xacro`
    - camera images changed to `256x256` for parity with LIBERO debug output
- Verified runs:
  - Raw camera probe with corrected cube-sorting camera pose:
    - `outputs/gazebo/task0_ckpt016000_seed327_fixprobe_raw2_20260402_174401_1775151841393`
    - `gazebo_render_mode_counts = {'raw': 3, 'state_render': 0, 'missing': 0}`
  - GUI keepalive verification:
    - `outputs/gazebo/task0_ckpt016000_seed327_fixprobe_gui_20260402_174539_1775151939277`
    - `pgrep` confirmed both `gzserver` and `gzclient` remained alive after the run with `--keep-launched-gazebo`
  - Final 10-step comparison with corrected raw Gazebo camera path and horizontal frame fix:
    - `outputs/gazebo/task0_ckpt016000_seed327_fixfinal10_20260402_175018_1775152218296`
- Final 10-step metrics (`seed=327`, checkpoint `016000`):
  - startup joint error:
    - `l2 = 3.121130680833587e-06 rad`
    - `linf = 3.0306449059214202e-06 rad`
  - aligned startup pose error:
    - `actual_vs_libero_aligned pos = 0.000000 m`
    - `actual_vs_libero_aligned rot = 0.000003 rad`
  - trajectory tracking:
    - `absolute_pos_err_mean_m = 0.003953264634712994`
    - `absolute_pos_err_max_m = 0.005448065333047165`
    - `absolute_rot_err_mean_rad = 0.0015800449957155723`
    - `absolute_rot_err_max_rad = 0.004719800188736559`
    - `delta_pos_err_mean_m = 0.0010000972408636508`
    - `delta_pos_err_max_m = 0.002449741075174469`
    - `delta_rot_err_mean_rad = 0.0013973591501119024`
    - `delta_rot_err_max_rad = 0.0029663443116673557`
  - videos/frames:
    - `start_pair.png`
    - `end_pair.png`
    - `comparison_contact_sheet.png`
    - `comparison_rollout.mp4`
- Current verdict:
  - Gazebo GUI launch is fixed.
  - Gazebo raw RGB is live again and no longer blank.
  - The bridge now starts from the exact LIBERO reset joints and replays the next LIBERO joint targets directly.
  - The saved Gazebo MP4 now uses the correct cube-sorting camera pose and correct left-right handedness for comparison.
  - Remaining visual differences are now due to renderer / mesh / world appearance differences, not startup-joint mismatch or a dead camera path.

### 2026-04-02 Gazebo Runner Follow-up (spawn-time UR5 init + startup capture tightening)
- Root causes verified after frame/log review:
  - Gazebo was still spawning the UR5 arm from the legacy ros2_control initial joint values, not the LIBERO UR5e reset joints.
  - The bridge then tried to correct this with an immediate startup trajectory command, but the old startup capture path let the arm drift before the comparison frame was recorded.
  - The saved comparison videos were already using the correct left-right frame handedness; the remaining startup mismatch was not a simple flip / rotate bug.
- Code / sim updates:
  - `ros2_ws/src/ros2srrc_robots/ur5/urdf/ur5_ros2control.xacro`
    - replaced the six UR5 ros2_control `initial_value` joint defaults with the LIBERO / robosuite UR5e reset joints:
      - `[-0.4700021001619806, -1.7349845357489257, 2.4799548970458103, -2.2749511724596903, -1.5899999489138474, -1.991000280951012]`
  - `ros2_ws/src/ros2srrc_endeffectors/robotiq_2f85/urdf/robotiq_2f85_macro.urdf.xacro`
    - restored the original `robotiq_coupler_joint` yaw (`rpy="0 0 ${-pi/2.0}"`); the temporary zero-yaw patch was not the right fix.
  - `lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py`
    - removed the unconditional post-startup sleep when the arm has already reached the requested startup joints
    - startup capture is now tighter when the arm reaches the target promptly
- Best current one-step parity run:
  - checkpoint:
    - `outputs/train_laptop_task0/checkpoints/016000/pretrained_model`
  - seed:
    - `327`
  - run:
    - `outputs/gazebo/task0_ckpt016000_seed327_spawnfix4_20260402_185754_1775156274155`
- Command characteristics for the best current run:
  - joint replay mode:
    - `--command-source libero_next_joints`
  - slower startup / trajectory goal:
    - `--trajectory-time-sec 2.0`
  - slightly looser startup-joint convergence gate:
    - `--command-joint-tol-rad 0.02`
  - comparison handedness:
    - `--gazebo-video-flip horizontal`
- Best current startup / first-step metrics from `spawnfix4`:
  - startup actual-vs-nominal Gazebo raw pose:
    - `pos = 0.0017388590957861194 m`
    - `rot = 0.026015125832199715 rad`
  - startup joint error vs LIBERO reset:
    - `l2 = 0.026069421618557985 rad`
    - `linf = 0.01814281776077431 rad`
  - first-step tracking:
    - `absolute_pos_err_m = 0.002625370298054727`
    - `absolute_rot_err_rad = 0.05766730542036015`
    - `delta_pos_err_m = 0.0026253702980546913`
    - `delta_rot_err_rad = 0.07916134046366227`
- Artifacts to inspect:
  - `outputs/gazebo/task0_ckpt016000_seed327_spawnfix4_20260402_185754_1775156274155/start_pair.png`
  - `outputs/gazebo/task0_ckpt016000_seed327_spawnfix4_20260402_185754_1775156274155/end_pair.png`
  - `outputs/gazebo/task0_ckpt016000_seed327_spawnfix4_20260402_185754_1775156274155/comparison_rollout.mp4`
  - `outputs/gazebo/task0_ckpt016000_seed327_spawnfix4_20260402_185754_1775156274155/runner.log`
- Current verdict:
  - Spawn-time UR5 initialization now matches the LIBERO reset contract materially better than the legacy ros2_control defaults.
  - The best current bridge command is the `spawnfix4` command documented in `LIBERO_UR5_CUBE_SORTING_ENV.md`.
  - Remaining visual mismatch is now mostly camera/render appearance and residual startup orientation error, not a dead Gazebo camera or a stale legacy startup pose.

### 2026-04-03 Gazebo Runner Recovery (gripper sign fix + 90deg gripper mount restore)
- Root causes verified from the failing `seed=327` / `seed=80085` Gazebo runs:
  - `lerobot_eval_smolvla_gazebo.py` had the gripper action convention inverted.
    - SmolVLA / collector contract for this project is:
      - `-1` = close
      - `+1` = open
    - The Gazebo bridge was interpreting negative actions as open and was also using swapped joint targets:
      - old defaults were `open=0.80285`, `closed=-0.05`
  - `ros2_ws/src/ros2srrc_endeffectors/robotiq_2f85/urdf/robotiq_2f85_macro.urdf.xacro`
    - the temporary `rpy="${pi} 0 0"` coupler mount was wrong for this bridge path
    - restored the project-local 90deg gripper-only mount:
      - `rpy="0 ${pi/2.0} ${-pi/2.0}"`
- Code fixes:
  - `lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py`
    - fixed `send_gripper(...)` mode transitions
    - corrected defaults:
      - `--gripper-open=-0.05`
      - `--gripper-closed=0.80285`
  - `ros2_ws/src/ros2srrc_endeffectors/robotiq_2f85/urdf/robotiq_2f85_macro.urdf.xacro`
    - restored the 90deg coupler mount variant
- Rebuilt:
  - `ros2srrc_endeffectors`
  - `ros2srrc_ur5_gazebo`
- Short probe after patch:
  - run:
    - `outputs/gazebo/task0_ckpt016000_seed327_afterpatch_probe_20260402_211827_1775164707714`
  - result:
    - startup joints exact within tolerance
    - first 3 arm steps tracked within millimeters
    - gripper command log now reports the correct convention:
      - `open=-0.05000 closed=0.80285`
- Full seeded replay verification:
  - seed `327`
    - source LIBERO success:
      - `outputs/eval_laptop_task0/016000/seed_327_20260401_202920_1775075360956/episode_seed327_task0.jsonl`
    - Gazebo run:
      - `outputs/gazebo/task0_ckpt016000_seed327_afterpatch_full_20260402_211954_1775164794560`
    - result:
      - `total_reward=[1.0]`
      - `done=[True]`
      - success at step `100`
    - tracking summary:
      - `absolute_pos_err_mean_m = 0.005438419612889543`
      - `absolute_pos_err_max_m = 0.012330265274376986`
      - `absolute_rot_err_mean_rad = 0.002412207200112561`
      - `delta_pos_err_mean_m = 0.0011258152491832646`
  - seed `80085`
    - source LIBERO success:
      - `outputs/eval_laptop_task0/016000/seed_80085_20260401_213019_1775079019016/episode_seed80085_task0.jsonl`
    - Gazebo run:
      - `outputs/gazebo/task0_ckpt016000_seed80085_afterpatch_full_20260402_212338_1775165018912`
    - result:
      - `total_reward=[1.0]`
      - `done=[True]`
      - success at step `172`
    - tracking summary:
      - `absolute_pos_err_mean_m = 0.006950666544336213`
      - `absolute_pos_err_max_m = 0.013421019552525728`
      - `absolute_rot_err_mean_rad = 0.002700556975968335`
      - `delta_pos_err_mean_m = 0.0009993785382496313`
- Video artifacts to inspect:
  - `outputs/gazebo/task0_ckpt016000_seed327_afterpatch_full_20260402_211954_1775164794560/start_pair.png`
  - `outputs/gazebo/task0_ckpt016000_seed327_afterpatch_full_20260402_211954_1775164794560/comparison_rollout.mp4`
  - `outputs/gazebo/task0_ckpt016000_seed80085_afterpatch_full_20260402_212338_1775165018912/start_pair.png`
  - `outputs/gazebo/task0_ckpt016000_seed80085_afterpatch_full_20260402_212338_1775165018912/comparison_rollout.mp4`
- Current verdict:
  - the immediate Gazebo startup wobble is gone
  - the arm no longer goes unstable at the grasp / place transition
  - both known-good LIBERO seeds now complete successfully in Gazebo with the same checkpoint and the same `libero_next_joints` replay path

### 2026-04-03 Gazebo Front-Face Gripper Alignment (tool-down, camera-facing, no table change)
- User requirement:
  - keep the tool pointing downward
  - rotate the end effector about its local tool axis so the gripper front face points toward the camera
  - both fingers should be visible left/right in the saved comparison view, not as a side profile
- Verified camera assumptions before changing geometry:
  - Gazebo base camera is already matched to the official LIBERO cube-sorting `agentview`
    - same pose from `libero_cube_sorting_manipulation.py`
    - square `256x256` render
    - `45deg` FOV
  - so the remaining mismatch was mount geometry, not camera intrinsics / FOV
- Geometry fix applied:
  - `ros2_ws/src/ros2srrc_endeffectors/robotiq_2f85/urdf/robotiq_2f85_macro.urdf.xacro`
    - updated `robotiq_coupler_joint` to:
      - `rpy="${-pi} 0 ${-pi}"`
- Numerical verification of the new mount:
  - projected finger-tip locations in the LIBERO `agentview` image are now horizontally separated
    - left tip around `uv=[113.94, 250.32]`
    - right tip around `uv=[102.80, 249.80]`
  - this is the correct qualitative effect for the requested front-facing view
- Table / clearance verification:
  - no table-height patch was required
  - current Gazebo table still matches LIBERO tabletop at `z=0.90`
  - lowest finger-related URDF frames at startup remained well above the table plane:
    - lowest z values observed: about `1.032m` to `1.043m`
  - so the startup “touching table” issue was not caused by gross table-height mismatch after this mount fix
- Full seeded replay verification with the new front-facing mount:
  - seed `327`
    - run:
      - `outputs/gazebo/task0_ckpt016000_seed327_frontface_full_20260402_225408_1775170448468`
    - result:
      - `total_reward=[1.0]`
      - `done=[True]`
      - success at step `100`
    - startup alignment:
      - `startup_joint_l2_err_rad = 3.0757772186265405e-06`
      - `actual_vs_libero_aligned pos = 0.000000m`
      - `actual_vs_libero_aligned rot = 0.000003rad`
  - seed `80085`
    - run:
      - `outputs/gazebo/task0_ckpt016000_seed80085_frontface_full_20260402_225918_1775170758231`
    - result:
      - `total_reward=[1.0]`
      - `done=[True]`
      - success at step `172`
    - startup alignment:
      - `startup_joint_l2_err_rad = 6.119803213863849e-06`
      - `actual_vs_libero_aligned pos = 0.000000m`
      - `actual_vs_libero_aligned rot = 0.000005rad`
- Artifacts to inspect:
  - `outputs/gazebo/task0_ckpt016000_seed327_frontface_full_20260402_225408_1775170448468/start_pair.png`
  - `outputs/gazebo/task0_ckpt016000_seed327_frontface_full_20260402_225408_1775170448468/comparison_rollout.mp4`
  - `outputs/gazebo/task0_ckpt016000_seed80085_frontface_full_20260402_225918_1775170758231/start_pair.png`
  - `outputs/gazebo/task0_ckpt016000_seed80085_frontface_full_20260402_225918_1775170758231/comparison_rollout.mp4`
- Current verdict:
  - the gripper now satisfies the requested front-facing camera view while keeping the tool pointed downward
  - both previously known-good task-0 seeds still succeed end-to-end in Gazebo
  - table height remains unchanged because the verified startup clearance is already sufficient

### 2026-04-03 Gazebo Final Gripper Mount Correction (tool-down fix after frame review)
- Follow-up issue from frame review:
  - the intermediate `frontface_full` mount kept the gripper face visible, but it still oriented the fingers upward relative to the gripper base
  - that did not satisfy the user-facing requirement even though the run remained successful
- Root cause:
  - `${-pi} 0 ${-pi}` was the wrong global rotation family
  - it preserved left-right fingertip visibility in the camera, but it did not preserve the correct downward tool direction
- Mount search:
  - evaluated a small candidate set against the actual expanded URDF using Pinocchio
  - scored candidates by:
    - fingertip height relative to `robotiq_85_base_link`
    - fingertip left-right separation in projected LIBERO `agentview`
  - winning candidate:
    - `rpy="0 ${pi/2.0} 0"`
  - why:
    - fingertips project left-right in the image
    - fingertip z becomes lower than the base-link z, so the gripper points downward toward the table instead of upward into the wrist
- Geometry numbers for the winning mount:
  - `base_z ≈ 0.9775`
  - `left_tip_z ≈ 0.9747`
  - `right_tip_z ≈ 0.9748`
  - projected fingertip separation in LIBERO `agentview`:
    - `uv_dx ≈ 11.22 px`
    - `uv_dy ≈ 0.58 px`
  - so the fingers are horizontally separated while still hanging below the base
- Updated file:
  - `ros2_ws/src/ros2srrc_endeffectors/robotiq_2f85/urdf/robotiq_2f85_macro.urdf.xacro`
    - `robotiq_coupler_joint` now uses:
      - `rpy="0 ${pi/2.0} 0"`
- Visual verification:
  - short probe:
    - `outputs/gazebo/task0_ckpt016000_seed327_tooldownprobe3_20260402_231053_1775171453492/start_pair.png`
  - result:
    - tool points downward toward the table
    - both fingers remain visible from the front in the Gazebo half of the comparison image
- Full seeded replay verification with the final mount:
  - seed `327`
    - run:
      - `outputs/gazebo/task0_ckpt016000_seed327_tooldown_full_20260402_231203_1775171523658`
    - result:
      - `total_reward=[1.0]`
      - `done=[True]`
      - success at step `100`
  - seed `80085`
    - run:
      - `outputs/gazebo/task0_ckpt016000_seed80085_tooldown_full_20260402_231727_1775171847677`
    - result:
      - `total_reward=[1.0]`
      - `done=[True]`
      - success at step `172`
- Current verdict:
  - final corrected Gazebo gripper mount is `rpy="0 ${pi/2.0} 0"`
  - this is the first mount in this sequence that is both:
    - visually correct in the saved comparison frame
    - and still successful end-to-end on both known-good task-0 seeds
## 2026-04-03 8mm Gazebo Table Drop Probe

- Lowered the entire Gazebo tabletop scene by `8 mm` without changing robot/base alignment:
  - `ros2_ws/src/lerobot_ur5_sim/models/target_table/model.sdf`
    - tabletop collision/visual center `z: 0.875 -> 0.867`
  - `ros2_ws/src/lerobot_ur5_sim/worlds/ur5_tabletop.world`
    - red/green bin pose `z: 0.901 -> 0.893`
    - red/green cube pose `z: 0.9295 -> 0.9215`
- Rationale:
  - LIBERO and Gazebo nominal table heights were already matched at `table_top_z = 0.90`.
  - Remaining table contact is from the rotated Gazebo gripper collision envelope, not a nominal table/base mismatch.
  - Lowering the full tabletop scene preserves robot replay alignment while adding fingertip clearance.
- Probe run:
  - `outputs/gazebo/task0_ckpt016000_seed327_tabledrop8mm_probe_20260403_001012_1775175012282`
  - checkpoint:
    - `outputs/train_laptop_task0/checkpoints/016000/pretrained_model`
  - seed:
    - `327`
  - limits:
    - `episode-length=85`
    - `max-steps=85`
- Probe result:
  - no startup table-hit failure
  - stable replay through approach, grasp-close, and lift window
  - after the gripper closes at about step `60`, the tracked Gazebo TCP rises by step `70-80`, consistent with successful lift rather than startup collision
  - short-run reward remains `0.0` only because the probe was intentionally cut before placement
- Useful artifacts:
  - `outputs/gazebo/task0_ckpt016000_seed327_tabledrop8mm_probe_20260403_001012_1775175012282/runner.log`
  - `outputs/gazebo/task0_ckpt016000_seed327_tabledrop8mm_probe_20260403_001012_1775175012282/gazebo_rollout.mp4`
  - `outputs/gazebo/task0_ckpt016000_seed327_tabledrop8mm_probe_20260403_001012_1775175012282/grasp_lift_strip.png`
  - `outputs/gazebo/task0_ckpt016000_seed327_tabledrop8mm_probe_20260403_001012_1775175012282/lift_check_strip.png`

## 2026-04-03 20mm Gazebo Table Drop Update

- Per request, changed the Gazebo tabletop scene from a total `8 mm` drop to a total `20 mm` drop from the original baseline.
- Updated:
  - `ros2_ws/src/lerobot_ur5_sim/models/target_table/model.sdf`
    - tabletop center `z: 0.867 -> 0.855`
  - `ros2_ws/src/lerobot_ur5_sim/worlds/ur5_tabletop.world`
    - red/green bin pose `z: 0.893 -> 0.881`
    - red/green cube pose `z: 0.9215 -> 0.9095`
- No verification run performed in this step.
- Requested follow-up action performed:
  - `colcon build`

## 2026-04-03 30cm Gazebo Scene Drop

- Per request, changed the Gazebo tabletop scene to a literal `30 cm` drop from the original baseline.
- Updated:
  - `ros2_ws/src/lerobot_ur5_sim/models/target_table/model.sdf`
    - tabletop center `z: 0.855 -> 0.575`
  - `ros2_ws/src/lerobot_ur5_sim/worlds/ur5_tabletop.world`
    - red/green bin pose `z: 0.881 -> 0.601`
    - red/green cube pose `z: 0.9095 -> 0.6295`
- No verification run performed in this step.

## 2026-04-03 10cm Gazebo Scene Drop

- Replaced the temporary `30 cm` scene drop with a total `10 cm` drop from the original baseline.
- Updated the full table geometry, including legs, so the tabletop is lower without leaving the legs floating or underground:
  - `ros2_ws/src/lerobot_ur5_sim/models/target_table/model.sdf`
    - tabletop center `z -> 0.775`
    - leg centers `z -> 0.375`
    - leg heights `0.85 -> 0.75`
- Updated all tabletop objects so they remain placed on the lowered table instead of floating:
  - `ros2_ws/src/lerobot_ur5_sim/worlds/ur5_tabletop.world`
    - bin poses `z -> 0.801`
    - cube poses `z -> 0.8295`
- No verification run performed in this step.
- Requested follow-up action performed:
  - `colcon build`

## 2026-04-03 11cm Gazebo Scene Drop

- Adjusted the temporary `10 cm` scene drop to a total `11 cm` drop from the original baseline.
- Recomputed object z-values from the lowered tabletop height so bins and cubes remain placed on the tabletop rather than appearing detached:
  - `ros2_ws/src/lerobot_ur5_sim/models/target_table/model.sdf`
    - tabletop center `z -> 0.765`
    - leg centers `z -> 0.370`
    - leg heights `0.75 -> 0.74`
  - `ros2_ws/src/lerobot_ur5_sim/worlds/ur5_tabletop.world`
    - bin poses `z -> 0.791`
    - cube poses `z -> 0.8195`
- No verification run performed in this step.
- Requested follow-up action performed:
  - `colcon build`

## 2026-04-03 13cm Gazebo Scene Drop Recomputed

- Recomputed the full scene from geometry for a total `13 cm` drop from the original baseline instead of incrementally shifting values.
- Correct formulas used:
  - original table top = `0.90`
  - new table top = `0.90 - 0.13 = 0.77`
  - table thickness = `0.05`
  - table center = `0.77 - 0.025 = 0.745`
  - table bottom = `0.745 - 0.025 = 0.72`
  - leg height = `0.72`
  - leg center = `0.36`
  - bin base thickness = `0.004`, so bin pose z = `0.77 + 0.002 = 0.772`
  - cube size = `0.057`, so cube pose z = `0.77 + 0.0285 = 0.7985`
- Updated:
  - `ros2_ws/src/lerobot_ur5_sim/models/target_table/model.sdf`
    - tabletop center `z -> 0.745`
    - leg centers `z -> 0.360`
    - leg heights `-> 0.72`
  - `ros2_ws/src/lerobot_ur5_sim/worlds/ur5_tabletop.world`
    - bin poses `z -> 0.772`
    - cube poses `z -> 0.7985`

- 2026-04-07 Gazebo bridge gripper/cube fix: resolved two coupled issues in .
  - Dynamic world cubes were spawned as <static>1 visual-only models, so Gazebo could never physically pick them up.
  - Gripper action sign was inverted relative to successful LIBERO task-0 rollouts. Negative actions should keep the gripper open; positive actions should close it for grasp.
  - Patched  to match the physics-enabled cube from  and patched  semantics.
  - Verification run:
  - Verified from : step 0 negative gripper action now maps to open target , while steps 48-75 positive grasp-phase actions map to closed target .
- 2026-04-07 Gazebo bridge gripper/cube fix: resolved two coupled issues in lerobot_eval_smolvla_gazebo.py.
  - Dynamic world cubes were spawned as static visual-only models, so Gazebo could never physically pick them up.
  - Gripper action sign was inverted relative to successful LIBERO task-0 rollouts. Negative actions should keep the gripper open; positive actions should close it for grasp.
  - Patched _render_cube_model to match the physics-enabled cube from ur5_tabletop.world and patched send_gripper semantics.
  - Verification run: outputs/gazebo/task0_ckpt016000_seed327_gripperfix_probe_20260407_025925_1775530765569
  - Verified from outputs/gazebo/latest_policy_actions.jsonl: step 0 negative gripper action now maps to open target -0.05, while steps 48-75 positive grasp-phase actions map to closed target 0.80285.

- 2026-04-07 Raised Gazebo tabletop scene by 0.05 m from the current baseline. Updated tabletop center to 0.795, leg centers to 0.385, leg heights to 0.77, bins to 0.822, and cubes to 0.8485 in the static world/table model.
- 2026-04-07 Lowered Gazebo tabletop scene by 0.025 m from the previous raised state. Updated tabletop center to 0.770, leg centers to 0.3725, leg heights to 0.745, bins to 0.797, and cubes to 0.8235 in the static world/table model.
- 2026-04-08 Gazebo gripper behavior fix in `lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py`.
  - Stopped reconstructing Gazebo gripper motion from the raw SmolVLA action alone.
  - Added `_extract_libero_gripper_qpos_from_state_vec(...)` and qpos-to-command mapping using the executed LIBERO `observation.state[6:8]` gripper qpos.
  - The bridge now maps LIBERO open/closed qpos anchors to the Gazebo Robotiq command range and still applies per-step slew limiting.
  - Added `libero_next_gripper_qpos` to the episode/action traces so replay mode can use the same improved signal.
  - Verified in raw Gazebo, not fallback render:
    - run: `outputs/gazebo/task0_try_qpos_raw_20260408_102810_1775644090739`
    - seed: `80085`
    - `gazebo_render_mode_counts = {'raw': 121, 'state_render': 0, 'missing': 0}`
    - attach event logged at step 55
    - success at step 120
  - Frame inspection of `gazebo_rollout.mp4` shows the red cube staying with the gripper through the grasp/lift phase and ending in the red bin, instead of being flicked sideways as in the previous `task0_try_smooth_raw` run.

## 2026-04-08 Gazebo grasp physics fix
- Root cause in `lerobot_eval_smolvla_gazebo.py` was not the SmolVLA action itself. The bridge was attaching the cube relative to the moving fingertip midpoint and replay mode was re-solving IK instead of replaying the recorded LIBERO joint trajectory.
- Fixes applied:
  - grasp assist now stores cube offset rigidly in the `tool0` frame instead of the fingertip midpoint
  - attach condition tightened to require adequate closure and XY/Z geometry
  - replay mode now loads `layout_snapshot`, builds the correct randomized world, runs grasp assist, and replays recorded joint targets directly
- Verified raw Gazebo attach/carry run:
  - `outputs/gazebo/replay_seed80085_jointreplay_layout_raw_20260408_104814_1775645294994`
  - attach at step `56` in `runner.log`
  - raw Gazebo frames extracted in `/tmp/gz_jointreplay_layout_sheet.png`
- 2026-04-08 Gazebo bridge post-success tail + attach diagnosis:
  - The bridge still does not use a real Gazebo rigid grasp constraint. `UR5GazeboActionBridge` uses `/set_entity_state` to carry the cube after `update_grasp_assist(...)` marks it attached.
  - Code path:
    - `lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py`
    - `self.set_entity_state_client = self.create_client(SetEntityState, "/set_entity_state")`
    - `_set_entity_world_pose(...)`
    - `update_grasp_assist(...)`
  - `ros2_ws/src/lerobot_ur5_sim/worlds/ur5_tabletop.world` only loads `libgazebo_ros_state.so`; the real link-attacher plugin is not present in the active tabletop world/runtime.
  - Added post-success tail and home return support:
    - `_record_gazebo_frame(...)`
    - `_run_post_success_tail(...)`
    - CLI args:
      - `--post-success-open-frames`
      - `--post-success-home-frames`
      - `--post-success-step-sec`
      - `--post-success-return-home`
  - Verified on replay trace with raw Gazebo command path:
    - `outputs/gazebo/replay_seed80085_jointreplay_layout_tail_raw_20260408_161909_1775665149889`
    - log shows:
      - `Running post-success tail: open_frames=12 home_frames=20 step_sec=0.100 return_home=True`
      - `Gazebo grasp assist released sorting_cube_red_1`

- 2026-04-08 IFRA LinkAttacher integration:
  - Copied source packages from `/home/ahad/itr_project/IndustrialRobots/IFRA_LinkAttacher/` into `ros2_ws/src/`:
    - `linkattacher_msgs`
    - `ros2_LinkAttacher`
  - Built `linkattacher_msgs` and `ros2_linkattacher` in the workspace.
  - Built plugin binary now present at:
    - `/workspace/ros2_ws/install/lib/libgazebo_link_attacher.so`
  - Active tabletop worlds now load the plugin:
    - `ros2_ws/src/lerobot_ur5_sim/worlds/ur5_tabletop.world`
    - generated world path in `lerobot_eval_smolvla_gazebo.py`
  - Bridge no longer uses `/set_entity_state` carry for grasp transport. It now calls:
    - `/ATTACHLINK`
    - `/DETACHLINK`
    against robot model `ur5`, link `tool0`, and cube model `<cube_name>`, link `link`.
  - Service-level verification:
    - `ros2 service list` in the active tabletop world shows `/ATTACHLINK` and `/DETACHLINK`.
## 2026-04-08: IFRA link-attacher live validation on seed 80085

- Fixed `ros2_ws/src/lerobot_ur5_sim/launch/ur5_tabletop.launch.py` to include `/workspace/ros2_ws/install/lib` and `/workspace/install/lib` in `GAZEBO_PLUGIN_PATH`. Without that, the active tabletop launch could not reliably load `libgazebo_link_attacher.so`.
- Verified the real cause of `attach_service_failed`:
  - the bridge was calling `/ATTACHLINK` with `robot_link="tool0"`
  - direct service check showed: `Failed to find link with name: tool0`
  - direct service checks showed `EE_robotiq_2f85` is the correct Gazebo end-effector link and accepts attach/detach
- Patched `lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py`:
  - added `GAZEBO_ATTACH_LINK = "EE_robotiq_2f85"`
  - switched attach/detach calls from `tool0` to `EE_robotiq_2f85`
  - added explicit warning logs for failed/timed-out attach/detach service calls
- Live verification run:
  - `outputs/gazebo/seed80085_linkattach_live_fix_20260408_181826_1775672306103`
  - raw Gazebo frames only: `gazebo_render_mode_counts = {'raw': 146, 'state_render': 0, 'missing': 0}`
  - attach log present:
    - `Gazebo link attach attached sorting_cube_red_1`
  - release log present:
    - `Gazebo link attach released sorting_cube_red_1`
  - task succeeded:
    - `total_reward=[1.0]`
    - `done=[True]`
- Frame checks from raw Gazebo video:
  - `frame_056.png`: grasp/attach phase
  - `frame_080.png`: cube visibly carried with gripper through transport
  - `frame_100.png`: cube over red bin
  - `frame_120.png`: release phase in bin region
  - `frame_145.png`: post-success tail with gripper open and robot moved away from the bin
- Conclusion:
  - object placement XY was not the main issue
  - table/base mismatch was not the primary blocker for this failure mode
  - the dominant failure was the wrong Gazebo robot link name used by the attach plugin path
### 2026-04-08 Gazebo grasp visual fix (`lerobot_eval_smolvla_gazebo.py`)

- The remaining "funny" grasp was not a table-height problem. The actual mismatch was:
  - after the real link-attach happened, Gazebo kept following later close-further gripper targets
  - because the cube was link-attached instead of physically resisting the fingers, the fingers visually collapsed through the cube
  - the bridge was also biasing the snap pose 10 mm toward the palm, which made the attached cube look welded near the hand instead of centered between the fingers
- Fix applied in `lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py`:
  - `GAZEBO_ATTACH_SNAP_PALM_OFFSET_M` set to `0.0`
  - introduced `_attached_gripper_hold_target`
  - once the cube is link-attached, the bridge now holds the grasp width reached at attach-time and refuses to close further until an explicit open command releases the cube
- Verified with live Gazebo run on seed `80085`:
  - `outputs/gazebo/task0_try_hold_20260408_185053_1775674253169`
  - attach log:
    - `Gazebo link attach attached sorting_cube_red_1 ... hold_target=0.48180`
  - release log:
    - `Gazebo link attach released sorting_cube_red_1`
  - successful episode:
    - `reward=1.0`
    - `done=True`
- The saved headless Gazebo video for this run used the state renderer because `/agentview_image/image_raw` was flat in this run.
- Inspect frames showing the corrected grasp geometry:
  - `outputs/gazebo/task0_try_hold_20260408_185053_1775674253169/inspect_frames/frame_056.png`
  - `outputs/gazebo/task0_try_hold_20260408_185053_1775674253169/inspect_frames/frame_065.png`
  - `outputs/gazebo/task0_try_hold_20260408_185053_1775674253169/inspect_frames/frame_080.png`

### 2026-04-09 Gazebo raw-camera clearance + attach-frame correction

- The previous raw-camera run still showed two real problems:
  - startup clearance above the tabletop was too small
  - the cube was snapping beside the gripper because the bridge used the midpoint of the finger-tip link origins instead of the Robotiq plugin grasp frame
- Measured from the attach log on seed `80085`:
  - `attach_origin.z = 0.82607`
  - `fingertip_midpoint.z = 0.84960`
  - the fingertip-origin heuristic was about `23.5 mm` above the actual plugin grasp frame
- Fixes applied:
  - `lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py`
    - grasp snapping / attach-distance reference now uses `EE_robotiq_2f85`
    - the old fingertip-midpoint is kept only for logging/debug
  - `ros2_ws/src/lerobot_ur5_sim/models/target_table/model.sdf`
  - `ros2_ws/src/lerobot_ur5_sim/worlds/ur5_tabletop.world`
    - lowered the whole tabletop scene by another `10 mm`
    - new tabletop top is `0.787`
    - bins `0.789`
    - cubes `0.8155`
- Verified in true raw Gazebo camera mode, not fallback render:
  - run:
    - `outputs/gazebo/task0_try_fixattach_clearance_20260408_195747_1775678267366`
  - video summary:
    - `gazebo_render_mode_counts = {'raw': 146, 'state_render': 0, 'missing': 0}`
  - attach log:
    - `Gazebo link attach attached sorting_cube_red_1 ...`
  - release log:
    - `Gazebo link attach released sorting_cube_red_1`
- Raw Gazebo frame inspection from this run:
  - `frame_000.png`: startup clearance improved relative to the previous raw run
  - `frame_056.png`: cube enters the grasp pocket instead of snapping beside the hand
  - `frame_060.png` and `frame_065.png`: cube stays centered between the fingers through lift
