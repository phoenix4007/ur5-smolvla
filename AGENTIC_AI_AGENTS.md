# Agentic AI Exhibit Layer

This module adds the exhibit-facing multi-agent layer for the UR5 cube-sorting capstone.

It is intentionally built as a controlled state machine, not as free-form robot control. The LLM is used only for visitor conversation and task grounding. Scene validation, policy execution, and guarded real-robot handoff are deterministic Python/ROS tools.

## Agents

### 1. Exhibit Host & Task Grounding Agent

File:

- `multi_agent_ai/agents.py`

Responsibilities:

- answer visitor questions from the retained project docs
- avoid unnecessary API calls by using local retrieval and answer caching first
- classify visitor input as `question`, `robot_task`, or `unsupported`
- map messy visitor language only to supported demo task ids `0` and `2`
- select the canonical VLA prompt and checkpoint path

Supported demo tasks are defined in:

- `multi_agent_ai/task_registry.yaml`

Current task registry:

- task `0`: `Pick the red cube closest to the robot and place it in the red bin`
- checkpoint: `outputs/train_kaggle_task0/checkpoints/014000/pretrained_model`
- task `2`: `Pick the green cube closest to the robot and place it in the green bin`
- checkpoint: `outputs/train_kaggle_task2/checkpoints/008000/pretrained_model`

The agent can justify why only two cube tasks are public right now: these are the closest-cube demo skills selected for exhibit reliability; the far-cube task variants remain outside the public demo until their checkpoints and real-table execution gates are validated at the same level.

### 2. Digital Twin Scene Validation Agent

File:

- `multi_agent_ai/digital_twin_validator.py`

This agent runs before policy execution. It wraps the existing ArUco/tabletop code:

- `lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py`

Checks:

- all workspace ArUco markers `0,1,2,3` are visible
- bin markers `10,11` are visible
- both bins are detected
- all red/green cubes are detected
- selected source cube is detectable
- object centers are inside configured workspace bounds
- object positions are stable across several frames
- cubes are not too close to each other
- cubes are not dangerously close to bins
- closest-cube task semantics are respected for task `0` and task `2`

It writes:

- latest overlay: `outputs/agentic_exhibit/latest_scene_overlay.jpg`
- latest snapshot: `outputs/agentic_exhibit/latest_layout_snapshot.json`

The Streamlit UI displays this overlay and blocks policy execution if validation fails.

### 3. Guarded Grasp & Real Execution Agent

Files:

- `multi_agent_ai/guarded_grasp.py`
- `multi_agent_ai/robot_execution_tool.py`

This agent runs after a successful LIBERO/Gazebo rollout and exported `.prog`.

It does not execute the physical robot. It writes fixed, overwritten handoff
programs into `ros2_ws/src/ur5_curobo_control/programs/` so the operator can
start `launch_all.sh` and select the guarded program manually.

Generated files:

- `latest_policy_actions_guarded.prog`
- `latest_policy_actions_preguard.prog`
- `latest_policy_actions_guarded_attempt.prog`
- `latest_policy_actions_retry_reset.prog`
- `latest_policy_actions_rejoin.prog`
- `latest_policy_actions_post_rejoin.prog`

The guarded grasp now takes over before the close-gripper contact point, not exactly at `closegripper`.
For the manual handoff workflow, it stops a configurable number of joint-delta steps before the first
`closegripper`, inserts the guarded Cartesian correction/descent, closes the gripper, lifts, rejoins an
absolute joint-space pose from the action trace, then continues the post-grasp policy segment.

The guarded grasp segment supports autonomous bounded XY correction from `5 mm` up to `40 mm` when
board-to-base calibration is configured:

- `board_origin_base_xy_m`
- `board_x_axis_base_xy`
- `board_y_axis_base_xy`
- `tcp_to_grasp_center_base_xy_m`

The real camera/digital-twin detector supplies the cube board position, TF supplies the current TCP
position, and the agent rewrites the guarded attempt before each retry. If this calibration is missing,
the UI exposes an expert fallback table-frame offset instead.

Correction frame:

- `+x`: robot-right on the table
- `+y`: away from the robot

Manual fallback correction is mapped to the UR base frame before writing `moverelative(...)`.

The guarded segment descends, closes the gripper, and performs a small lift. The retry/reset file is still
written for inspection and future service-controlled execution, but the generated manual master program
does not call ROS services or perform autonomous retries.

After a successful or accepted grasp, the agent moves to an absolute joint-space rejoin pose from the
policy trace before continuing the post-grasp program. This avoids continuing accumulated joint deltas from
a mismatched robot state.

Real UR5 execution is manual. The agentic UI never starts `launch_all.sh` and never calls the ROS executor.
After a successful rollout, manually run the real-robot stack and select `latest_policy_actions_guarded.prog`.

## Persistent Checkpoint Pool

For exhibit use, the UI can keep both public checkpoints loaded at the same time:

- task `0`: checkpoint `014000`
- task `2`: checkpoint `008000`

Use the sidebar option:

- `Keep task 0 and task 2 checkpoints loaded`

or press:

- `Preload Both`

This starts two long-running SmolVLA evaluator processes. Each process loads the simulation and its SmolVLA checkpoint onto the selected device, then waits before episode 1. When a visitor requests a task, the UI sends Enter only to the matching process. The checkpoint stays resident after the episode and returns to a ready state for the next request.

The persistent pool is enabled for:

- `Real UR5 + Digital Twin`
- `LIBERO Sim + Digital Twin`
- `LIBERO Sim + Seed`

It is intentionally not used for Gazebo profiles because each Gazebo runner owns ROS/Gazebo launch state.

## One-Command UI And Runners

From the repo root:

```bash
chmod +x scripts/run_agentic_exhibit.sh
./scripts/run_agentic_exhibit.sh
```

The launcher auto-selects the next free port if `8502` is already in use, so a stale Streamlit process will not block startup. It also tries to open the browser automatically when a browser/display is available.

Real-table UI:

```bash
./scripts/run_agentic_exhibit.sh --real
```

Gazebo UI:

```bash
./scripts/run_agentic_exhibit.sh --gazebo
```

Gazebo run that only saves video plus the exported `.prog`:

```bash
./scripts/run_agentic_exhibit.sh --gazebo --seed 2586 --mp4-only --task-id 0
```

Gazebo run using the real camera/digital twin for object placement:

```bash
./scripts/run_agentic_exhibit.sh --gazebo --digital-twin --task-id 0 --run-policy
```

LIBERO-only simulation using the real camera/digital twin, with no Gazebo launch:

```bash
./scripts/run_agentic_exhibit.sh --sim --digital-twin --task-id 0 --run-policy
```

LIBERO-only simulation with seeded placement:

```bash
./scripts/run_agentic_exhibit.sh --sim --seed 2586 --mp4-only --task-id 2
```

Real-table policy run:

```bash
./scripts/run_agentic_exhibit.sh --real --task-id 0 --run-policy
```

Inside Docker, the same command works from `/workspace` if Streamlit is installed in the active Python environment.

Mode semantics:

- `--real`: SmolVLA evaluator, `--collector-layout-source real`, real ArUco camera validation, `.mp4` recording, and `.prog` export.
- `--gazebo --digital-twin`: Gazebo runner, real camera/digital-twin placement, `ROS_DOMAIN_ID=11`, `.mp4` recording, and `.prog` export.
- `--sim --digital-twin`: SmolVLA evaluator, real camera/digital-twin placement, no Gazebo launch.
- `--gazebo --seed N` or `--sim --seed N`: seeded placement only, no digital-twin camera dependency.

Digital-twin placement defaults to persistent `--episode-count 0 --episode-trigger enter`. Seeded placement defaults to one episode. Override with `--episode-count` and `--episode-trigger` when needed.

## CLI Smoke Commands

Classify and answer a project question:

```bash
PYTHONPATH=$PWD:$PWD/lerobot/src:$PWD/sim_libero/lerobot-libero \
python3 -m multi_agent_ai --text "Why can the robot only pick two cubes right now?"
```

Classify a robot task without running the policy:

```bash
PYTHONPATH=$PWD:$PWD/lerobot/src:$PWD/sim_libero/lerobot-libero \
python3 -m multi_agent_ai --text "Can you pick the green cube?"
```

Validate the current tabletop scene only:

```bash
PYTHONPATH=$PWD:$PWD/lerobot/src:$PWD/sim_libero/lerobot-libero \
python3 -m multi_agent_ai --validate-scene-only
```

Run the full safe flow but do not execute the policy command:

```bash
PYTHONPATH=$PWD:$PWD/lerobot/src:$PWD/sim_libero/lerobot-libero \
python3 -m multi_agent_ai \
  --text "Pick the red cube" \
  --run-policy \
  --dry-run
```

Dry-run the Gazebo command without requiring the real camera:

```bash
PYTHONPATH=$PWD:$PWD/lerobot/src:$PWD/sim_libero/lerobot-libero \
python3 -m multi_agent_ai \
  --gazebo \
  --seed 2586 \
  --task-id 2 \
  --run-policy \
  --dry-run
```

Dry-run the Gazebo command with the real camera/digital twin:

```bash
PYTHONPATH=$PWD:$PWD/lerobot/src:$PWD/sim_libero/lerobot-libero \
python3 -m multi_agent_ai \
  --gazebo \
  --digital-twin \
  --task-id 0 \
  --run-policy \
  --dry-run
```

Dry-run LIBERO-only simulation with the real camera/digital twin:

```bash
PYTHONPATH=$PWD:$PWD/lerobot/src:$PWD/sim_libero/lerobot-libero \
python3 -m multi_agent_ai \
  --sim \
  --digital-twin \
  --task-id 0 \
  --run-policy \
  --dry-run
```

Run the selected policy after scene validation:

```bash
PYTHONPATH=$PWD:$PWD/lerobot/src:$PWD/sim_libero/lerobot-libero \
python3 -m multi_agent_ai \
  --real \
  --text "Pick the red cube" \
  --run-policy \
  --device cuda
```

Run a Gazebo video/export pass without real-table validation:

```bash
PYTHONPATH=$PWD:$PWD/lerobot/src:$PWD/sim_libero/lerobot-libero \
python3 -m multi_agent_ai \
  --gazebo \
  --seed 2586 \
  --task-id 0 \
  --mp4-only \
  --device cuda
```

Generate the guarded handoff program after scene validation and policy rollout:

```bash
PYTHONPATH=$PWD:$PWD/lerobot/src:$PWD/sim_libero/lerobot-libero \
python3 -m multi_agent_ai \
  --text "Pick the red cube" \
  --run-policy \
  --correction-x-mm 0 \
  --correction-y-mm 0
```

## Required Runtime Setup For Real UR5

Start the existing real-UR5 stack manually, then select the guarded program in the Program Selector:

```bash
./launch_all.sh --real
```

The expected replay domain remains:

```bash
ROS_DOMAIN_ID=77
```

The policy runner still generates the `.prog` through the existing export path:

```text
ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog
```

The guarded grasp agent generates segmented programs under:

```text
outputs/agentic_exhibit/guarded_programs/
```

## Optional OpenAI Usage

The exhibit host works without an API key by using local project-document retrieval.

To enable LLM-refined answers and ambiguous task classification:

```bash
export OPENAI_API_KEY=...
export OPENAI_MODEL=...
./scripts/run_agentic_exhibit.sh
```

API usage is minimized by:

- deterministic task matching for red/green demo requests
- local retrieval over project `.md` files
- answer caching under `outputs/agentic_exhibit/cache/qa_cache.json`
- sending only a few short retrieved snippets when an LLM is available

## Safety Notes

- The LLM never directly controls joint motion.
- Unsupported requests are rejected instead of being forced into task `0` or `2`.
- Scene validation must pass before policy execution.
- Simulation success produces a candidate `.prog`; it does not automatically prove the real table is safe.
- Real UR5 execution is disabled by default in the UI.
- Guarded grasp XY corrections are clamped to `40 mm`.
- Live TF guarded descent is bounded by `min_guarded_descent_m` and `max_guarded_descent_m`.
- The guarded real execution path refuses post-grasp continuation unless an absolute rejoin target was found.
