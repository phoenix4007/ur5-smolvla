# Docker Usage: Gazebo, URSim, and Real UR5

This is the verified single-container workflow for this repository.

The important distinction is:

- one container is fine
- one image is fine
- one ROS graph for both Gazebo and URSim is not fine

Use separate `ROS_DOMAIN_ID` values:

- Gazebo / LIBERO / policy runner: `11`
- URSim / replay / real-robot driver: `77`

## 1. Build the image

From `/home/ahad/lerobot_ur5`:

```bash
docker rm -f lerobot-ur5sim 2>/dev/null || true
docker volume rm lerobot_venv 2>/dev/null || true

docker pull osrf/ros:humble-desktop
docker build -t lerobot-ur5-sim .
```

If `docker pull` or `docker build` fails before Docker even reads the
`Dockerfile`, and the error mentions missing paths under `/var/lib/containerd`
such as:

- `io.containerd.content.v1.content/ingest/...: no such file or directory`
- `io.containerd.snapshotter.v1.overlayfs/snapshots: no such file or directory`

then the problem is host Docker/containerd state corruption, not this repo.
Recover the host first:

```bash
sudo systemctl restart containerd
sudo systemctl restart docker

docker info
docker pull osrf/ros:humble-desktop
```

If that still fails, recreate containerd state on the host:

```bash
sudo systemctl stop docker
sudo systemctl stop containerd
sudo mv /var/lib/containerd /var/lib/containerd.broken.$(date +%Y%m%d_%H%M%S)
sudo mkdir -p /var/lib/containerd
sudo systemctl start containerd
sudo systemctl start docker

docker info
docker pull osrf/ros:humble-desktop
docker build -t lerobot-ur5-sim .
```

Do not debug project files until `docker pull osrf/ros:humble-desktop` works
again. That is the real gate.

This image now includes the CUDA toolkit and a pinned cuRobo source tree in-image.
The image build no longer compiles cuRobo itself. That compile is deferred to the
first GPU-backed runtime use of cuRobo planning features, which avoids brittle
`docker build` failures when no visible GPU exists during image build.

## 2. Start the container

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

For extra shells, use:

```bash
docker exec -it lerobot-ur5sim bash
```

Do not use:

```bash
docker exec -it lerobot-ur5sim /entrypoint.sh bash
```

That reruns the repair logic and can mutate `/opt/venv` again.

## 3. Build the ROS workspace

Inside `lerobot-ur5sim`:

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
colcon build --merge-install --symlink-install
source /workspace/ros2_ws/install/setup.bash
```

If `colcon` fails in Gazebo or `jsoncppConfig.cmake`, verify the container is using the system CMake toolchain:

```bash
which cmake
readlink -f "$(command -v cmake)"
cmake --version
```

Expected:
- `which cmake` -> `/opt/venv/bin/cmake`
- resolved path -> `/usr/bin/cmake`
- version -> Ubuntu/ROS Humble system CMake, not PyPI CMake 4.x

## 4. Gazebo / LIBERO shell

Open a shell dedicated to Gazebo and LIBERO:

```bash
docker exec -it lerobot-ur5sim bash

export ROS_DOMAIN_ID=11
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
```

If you want the real tabletop to drive the initial LIBERO cube/bin layout instead
of the seeded collector layout, use the in-code ArUCo twin documented in
`DIGITAL_TWIN_SETUP.md`. The source of truth is the `TWIN_CONFIG` block in:

- `lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py`

There is no separate digital-twin JSON config anymore.

For the current phone setup:

- camera is opposite the robot
- live image is mirrored left-right relative to the robot-centric table frame
- the current phone stream is used without software rotation: `camera.rotate = 0`
- the current metric board-to-LIBERO layout rotation is `board_to_libero_rotation_deg = 270`
- the default workspace marker layout in `TWIN_CONFIG` is:
  - `0=(0.000, 0.000)` near-left
  - `1=(0.540, 0.000)` near-right
  - `2=(0.540, 0.500)` far-right
  - `3=(0.000, 0.500)` far-left
- the current physical source center bounds are:
  - cubes: `54.0 cm x 50.0 cm`
  - bins: `54.0 cm x 50.0 cm`
- scene validation writes `outputs/agentic_exhibit/latest_layout_snapshot.json`,
  and the policy runner consumes that exact validated snapshot instead of
  capturing a second independent camera layout.

Useful digital-twin commands inside the container:

```bash
PYTHONPATH=/workspace/lerobot/src python3 /workspace/lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py print-setup
PYTHONPATH=/workspace/lerobot/src python3 /workspace/lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py preview
PYTHONPATH=/workspace/lerobot/src python3 /workspace/lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py snapshot --preview false
PYTHONPATH=/workspace/lerobot/src python3 /workspace/lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py calibrate-insets --step-mm 2.0
PYTHONPATH=/workspace/lerobot/src python3 /workspace/lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py sync --hz 10
```

## 5. URSim / replay shell

Open a separate shell dedicated to URSim and replay:

```bash
docker exec -it lerobot-ur5sim bash

export ROS_DOMAIN_ID=77
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
```

## 6. Verified Gazebo runner command

Run the Gazebo runner from `/workspace`, not `/workspace/ros2_ws`. The ROS
workspace still needs to be sourced, but the runner’s paths and outputs are
rooted at `/workspace`.

This command now pins the runner and any auto-launched Gazebo subprocess to
`ROS_DOMAIN_ID=11` even if the parent shell had a different domain set.

```bash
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
  --action-trace-path /workspace/outputs/gazebo/latest_policy_actions.jsonl
```

To inject the live tabletop layout instead of the seeded layout, add:

```bash
  --collector-layout-source real
```

Before using `--collector-layout-source real`, validate the twin with:

```bash
PYTHONPATH=/workspace/lerobot/src python3 /workspace/lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py preview
```

Then inspect:

- `outputs/libero_tabletop_sync/layout_snapshot.json`

To keep the legacy seeded layout path, use:

```bash
  --collector-layout-source seed
```

For persistent multi-episode Gazebo runs without reloading the policy or
relaunching Gazebo, add:

```bash
  --episode-count 5 \
  --episode-trigger enter \
  --keep-launched-gazebo \
  --no-restart-gazebo
```

For fast simulation-only batch evaluation with one checkpoint load, use the
SmolVLA evaluator:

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
  --outdir /workspace/outputs/eval_kaggle_task2/010000 \
  --run-name broad_seed_eval \
  --print-every 25 \
  --collector-layout-source seed \
  --seed-list "0,20,45,73"
```

Swap only these flags for real-table batch eval:

```bash
  --record-video \
  --video-camera agentview_image \
  --video-fps 10 \
  --video-rotate 180 \
  --collector-layout-source real \
  --episode-count 5 \
  --episode-trigger enter
```

For a persistent real-table session with one model load until interrupted:

```bash
  --record-video \
  --video-camera agentview_image \
  --video-fps 10 \
  --video-rotate 180 \
  --collector-layout-source real \
  --episode-count 0 \
  --episode-trigger enter
```

Each episode writes:

- `episode_XXX_seed_YYY/rollout.mp4`

## 7. Isolation verification

When Gazebo is running on `11`:

```bash
export ROS_DOMAIN_ID=11
ros2 control list_hardware_components
```

Expected:

- `GazeboSystem`

When URSim driver is running on `77`:

```bash
export ROS_DOMAIN_ID=77
ros2 control list_hardware_components
```

Expected:

- `ur5`
- `ur_robot_driver/URPositionHardwareInterface`

If the URSim shell shows `GazeboSystem`, you are on the wrong graph.

## 8. Wrong-domain replay guardrail

The replay tool now fails early if it sees Gazebo hardware while you are trying to use the UR controller.

Example failure:

```text
RuntimeError: Visible /controller_manager is exposing Gazebo hardware ...
Gazebo and URSim are sharing the same ROS graph.
Run Gazebo and URSim on different ROS_DOMAIN_ID values before replaying.
```

This replaces the previous late failure mode where replay timed out waiting for `scaled_joint_trajectory_controller`.

## 9. Controller checks before replay

In the URSim shell:

```bash
export ROS_DOMAIN_ID=77
ros2 control list_controllers -v
ros2 action list | grep follow_joint_trajectory
ros2 topic echo /joint_states --once
```

Required controllers:

- `joint_state_broadcaster` -> `active`
- `scaled_joint_trajectory_controller` -> `active`

Required action:

- `/scaled_joint_trajectory_controller/follow_joint_trajectory`

If those are not present, do not run replay.

## 10. Verified URSim replay command

In the URSim shell:

```bash
export ROS_DOMAIN_ID=77
cd /workspace

ros2 run lerobot_smolvla_bridge replay_policy_actions \
  --actions-jsonl /workspace/outputs/gazebo/latest_policy_actions.jsonl \
  --limit-steps 5 \
  --trajectory-window-size 4 \
  --controller-name scaled_joint_trajectory_controller \
  --expected-controller-manager-hardware ur \
  --no-send-gripper \
  --outdir /workspace/outputs/ur5_replay_verify \
  --trajectory-time-sec 2.0 \
  --action-timeout-sec 25 \
  --wait-after-goal-sec 0.1 \
  --command-joint-tol-rad 0.10 \
  --dashboard-play-if-available
```

Verified result:

- `outputs/ur5_replay_verify/20260411_100243/summary.json`
- `steps_requested = 5`
- `steps_successful = 5`
- `trajectory_window_size = 4`
- `trajectory-window-size 1` preserves the legacy one-goal-per-step replay path

## 11. URSim non-headless requirement

If you launch URSim with:

```bash
ros2 launch lerobot_smolvla_bridge ur_ursim.launch.py \
  headless_mode:=false \
  launch_dashboard_client:=true
```

then controller health alone is not sufficient.

The pendant must have an `External Control` program loaded and running.

Verified checks from ROS:

```bash
export ROS_DOMAIN_ID=77
ros2 service call /dashboard_client/program_running ur_dashboard_msgs/srv/IsProgramRunning "{}"
ros2 service call /dashboard_client/get_loaded_program ur_dashboard_msgs/srv/GetLoadedProgram "{}"
ros2 service call /dashboard_client/play std_srvs/srv/Trigger "{}"
```

Observed without a loaded program:

- `program_running = false`
- `get_loaded_program.success = false`
- `play.success = false`

So for `headless_mode:=false`, you must:

1. open `http://192.168.56.101:6080/vnc.html`
2. load or create a program containing an `External Control` node
3. set the node host to the ROS driver machine
4. use port `50002`
5. press `Play`

Only then should replay be attempted in non-headless mode.

## 12. Real UR5 execution now uses `ur5_curobo_control`

The real robot path is no longer the in-container `replay_policy_actions` tool.

Use this split instead:

1. generate `outputs/gazebo/latest_policy_actions.jsonl` inside `lerobot-ur5sim`
2. export that JSONL to a `.prog` file
3. run the real robot driver inside `lerobot-ur5sim` at `ROS_DOMAIN_ID=77`
4. run `ur5_program_executor` inside `lerobot-ur5sim`
5. optionally run the Streamlit UI

### 12.1 Export the `.prog` file

Inside `lerobot-ur5sim`:

```bash
docker exec -it lerobot-ur5sim bash

source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
cd /workspace

ros2 run lerobot_smolvla_bridge export_policy_program \
  --actions-jsonl /workspace/outputs/gazebo/latest_policy_actions.jsonl \
  --output-program /workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog \
  --step-time 0.1
```

The exported policy program now matches the reference `ur5-robotiq-ros2-control`
method:

- `movetonamed(lerobot_start)` for a safe known start pose
- `movetonamed(lerobot_start)` only, without an extra trace-step-0 `movetojoint([...])`
- `set_step_time(0.1)` for 10 Hz replay
- `jointdelta([...])` for dense smooth multi-waypoint batches
- binary `opengripper` / `closegripper` only when the trace shows a real state transition

### 12.2 Build the ROS workspace inside `lerobot-ur5sim`

Inside `lerobot-ur5sim`:

```bash
docker exec -it lerobot-ur5sim bash

source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws

colcon build --merge-install --symlink-install \
  --build-base /workspace/ros2_ws/build_robot_exec \
  --packages-select robotiq_2f_urcap_adapter ur5_teleop_msgs ur5_curobo_control lerobot_smolvla_bridge
```

Use the dedicated in-container build base above. This avoids stale symlink-install artifacts from older `/workspace/ros2_ws/build` trees while still writing the active install tree to `/workspace/ros2_ws/install`.
If the build fails in Gazebo or `jsoncppConfig.cmake`, run the CMake check from section `3` before debugging package code.

### 12.3 Start the full real-robot stack

Use the same tmux procedure as the lab `ur5-robotiq-ros2-control` repo.

Host terminal:

```bash
tmux kill-session -t ur5 2>/dev/null || true
./launch_all.sh --real
```

This launcher mirrors the lab workflow and creates tmux session `ur5` with
separate windows for:

- `UR5-Driver`
- `Gripper`
- `Executor`
- `UI`

The actual ROS processes still run inside the already-running
`lerobot-ur5sim` container via `docker exec`, so you no longer need to open
multiple container terminals manually.

Launcher defaults:

- real robot IP: `192.168.0.105`
- ROS domain: `77`
- default program:
  `/workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog`

Useful variants:

```bash
./launch_all.sh --real --no-ui
./launch_all.sh --real --program ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog
./launch_all.sh --real --program ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions_guarded.prog
```

For policy-generated programs, execution speed is controlled by the exported
`set_step_time(...)` and batched `jointdelta(...)` instructions, not by
`--speed` or `--min-duration`.

The Docker image now includes the cuRobo source tree and CUDA toolkit, so the
same executor supports:

- policy replay programs (`jointdelta` batches)
- Cartesian pose planning
- teleop planning
- pose-based UI / recording features

The first use of a cuRobo planning feature may spend time compiling CUDA
extensions into the runtime cache. Run the container with `--gpus all` and
expect the first planner invocation to be slower than subsequent ones.

### 12.4 Manual equivalent

If you need to debug one component at a time, the manual commands are:

Container terminal 1:

```bash
docker exec -it lerobot-ur5sim bash

export ROS_DOMAIN_ID=77
cd /workspace
./scripts/run_ur5_driver.sh --real --robot-ip 192.168.0.105
```

Container terminal 2:

```bash
docker exec -it lerobot-ur5sim bash

export ROS_DOMAIN_ID=77
cd /workspace
./scripts/run_gripper.sh 192.168.0.105
```

Container terminal 3:

```bash
docker exec -it lerobot-ur5sim bash

export ROS_DOMAIN_ID=77
cd /workspace
./scripts/run_program_executor.sh \
  --real \
  /workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog
```

Host note:

- `./scripts/run_program_executor.sh` and `./scripts/run_program_ui.sh` now
  auto-delegate into `lerobot-ur5sim` when the host ROS workspace is missing
  or incomplete
- override with:
  - `LEROBOT_PROGRAM_RUN_TARGET=container ...`
  - `LEROBOT_PROGRAM_RUN_TARGET=local ...`
