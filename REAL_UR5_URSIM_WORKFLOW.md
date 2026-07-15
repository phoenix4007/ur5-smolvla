# Real UR5 / URSim Workflow

This is the verified operator workflow for:

- Gazebo trace generation
- URSim replay
- real UR5 execution via `ur5_curobo_control`
- non-headless URSim pendant checks

The critical rule is not container count. It is ROS graph isolation.

Use:

- Gazebo / LIBERO / trace generation: `ROS_DOMAIN_ID=11`
- URSim / real UR5 / replay: `ROS_DOMAIN_ID=77`

Do not run Gazebo and URSim on the same ROS graph.

## 1. Generate the action trace in Gazebo

Inside `lerobot-ur5sim`:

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
  --action-trace-path /workspace/outputs/gazebo/latest_policy_actions.jsonl
```

The runner now pins itself and its Gazebo subprocess to domain `11` explicitly.

At the end of each episode the runner also auto-exports the JSONL action
trace to the `ur5_curobo_control` `.prog` format and overwrites the single
target file in place (no manual `export_policy_program` invocation is
required anymore):

- default output: `/workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog`
- default step time: `0.1 s` (10 Hz replay)

Disable or retarget the auto-export with:

- `--no-export-prog` to skip the export entirely
- `--export-prog-path /abs/path/to/file.prog`
- `--export-prog-step-time 0.1`

If you need the real tabletop to drive the initial LIBERO cube/bin placement
before the rollout starts, use:

```bash
  --collector-layout-source real
```

That path uses the in-code ArUCo twin settings from:

- `lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py`

Physical setup, phone stream, marker placement, and validation commands are in:

- `DIGITAL_TWIN_SETUP.md`

For the current validated camera geometry:

- camera is opposite the robot
- the phone stream is used without software rotation: `camera.rotate = 0`
- the board frame maps into the simulation with `board_to_libero_rotation_deg = 270`
- workspace marker centers are:
  - `0=(0.000, 0.000)` near-left
  - `1=(0.540, 0.000)` near-right
  - `2=(0.540, 0.500)` far-right
  - `3=(0.000, 0.500)` far-left
- the live preview overlay uses the robot-centric table frame, not raw image left/right

Before trusting the real-table layout injection, run:

```bash
PYTHONPATH=/workspace/lerobot/src python3 /workspace/lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py preview
```

Then inspect:

- `outputs/libero_tabletop_sync/layout_snapshot.json`

If the mapping still needs tightening, use:

```bash
PYTHONPATH=/workspace/lerobot/src python3 /workspace/lerobot/src/lerobot/scripts/lerobot_sync_tabletop_digital_twin.py calibrate-insets --step-mm 2.0
```

For persistent Gazebo episode batches without reloading the policy or
relaunching Gazebo, add:

```bash
  --episode-count 5 \
  --episode-trigger enter \
  --keep-launched-gazebo \
  --no-restart-gazebo
```

Run the Gazebo runner from `/workspace` in a shell where these are already sourced:

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
cd /workspace
```

If you want a persistent session until you stop it manually:

```bash
  --episode-count 0 \
  --episode-trigger enter \
  --keep-launched-gazebo \
  --no-restart-gazebo
```

## 2. Start URSim

On the host:

```bash
docker rm -f ursim 2>/dev/null || true
source /opt/ros/humble/setup.bash
ros2 run ur_client_library start_ursim.sh -m ur5
```

URSim VNC:

- `http://192.168.56.101:6080/vnc.html`

## 3. Start the UR driver on the replay domain

Inside `lerobot-ur5sim`:

```bash
docker exec -it lerobot-ur5sim bash

export ROS_DOMAIN_ID=77
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

ros2 launch lerobot_smolvla_bridge ur_ursim.launch.py \
  headless_mode:=true \
  launch_dashboard_client:=true
```

Verified healthy launch indicators:

- hardware component name: `ur5`
- plugin: `ur_robot_driver/URPositionHardwareInterface`
- `joint_state_broadcaster` -> `active`
- `scaled_joint_trajectory_controller` -> `active`

## 4. Verify graph isolation before replay

Gazebo shell:

```bash
export ROS_DOMAIN_ID=11
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 control list_hardware_components
```

Expected:

- `GazeboSystem`

URSim shell:

```bash
export ROS_DOMAIN_ID=77
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 control list_hardware_components
ros2 control list_controllers -v
ros2 action list | grep follow_joint_trajectory
```

Expected:

- hardware: `ur5`
- plugin: `ur_robot_driver/URPositionHardwareInterface`
- active controllers:
  - `joint_state_broadcaster`
  - `scaled_joint_trajectory_controller`
- action server:
  - `/scaled_joint_trajectory_controller/follow_joint_trajectory`

If the URSim shell shows `GazeboSystem`, you are on the wrong graph.

## 5. Replay to URSim

In the URSim shell:

```bash
export ROS_DOMAIN_ID=77
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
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

## 6. Wrong-domain protection

If you accidentally run replay on Gazebo's domain while asking for the UR controller:

```bash
export ROS_DOMAIN_ID=11
ros2 run lerobot_smolvla_bridge replay_policy_actions \
  --actions-jsonl /workspace/outputs/gazebo/latest_policy_actions.jsonl \
  --controller-name scaled_joint_trajectory_controller \
  --expected-controller-manager-hardware ur \
  --no-send-gripper
```

The tool now fails immediately with an explicit graph-isolation error instead of timing out later.

Expected failure pattern:

```text
Visible /controller_manager is exposing Gazebo hardware ...
Gazebo and URSim are sharing the same ROS graph.
Run Gazebo and URSim on different ROS_DOMAIN_ID values before replaying.
```

## 7. Non-headless URSim: required pendant state

If you use:

```bash
export ROS_DOMAIN_ID=77
ros2 launch lerobot_smolvla_bridge ur_ursim.launch.py \
  headless_mode:=false \
  launch_dashboard_client:=true
```

then you must also satisfy the pendant-side requirement.

Verified ROS-side checks:

```bash
export ROS_DOMAIN_ID=77
ros2 service call /dashboard_client/program_running ur_dashboard_msgs/srv/IsProgramRunning "{}"
ros2 service call /dashboard_client/get_loaded_program ur_dashboard_msgs/srv/GetLoadedProgram "{}"
ros2 service call /dashboard_client/play std_srvs/srv/Trigger "{}"
```

Observed without loading a pendant program:

- `program_running = false`
- `get_loaded_program.success = false`
- `play.success = false`

That means non-headless mode is not ready yet.

To make non-headless replay work:

1. open `http://192.168.56.101:6080/vnc.html`
2. create or load a program containing an `External Control` node
3. set the node host to the ROS driver machine
4. use port `50002`
5. press `Play`
6. re-run:

```bash
ros2 service call /dashboard_client/program_running ur_dashboard_msgs/srv/IsProgramRunning "{}"
```

Expected after pressing Play:

- `program_running = true`

## 8. Why the VNC page may not show motion in headless mode

In `headless_mode:=true`, the replay path is verified through ROS:

- `/joint_states`
- `ros2 control list_controllers -v`
- replay summary JSON

The VNC page is not the primary success signal in headless mode.

## 9. Why only N replay steps happened

Replay executes however many rows exist in the action trace file, unless you pass `--limit-steps`.

Check the file length with:

```bash
wc -l /workspace/outputs/gazebo/latest_policy_actions.jsonl
```

If the file has `5` rows, replay will run `5` steps.

## 10. Real UR5 execution

Real robot execution no longer uses `replay_policy_actions` directly.

The new path is:

1. generate `latest_policy_actions.jsonl` in the container
2. export that JSONL to a `ur5_curobo_control` `.prog` file
3. run the real robot driver inside `lerobot-ur5sim` with `ROS_DOMAIN_ID=77`
4. run `ur5_program_executor` inside `lerobot-ur5sim`
5. optionally control and monitor execution through the Streamlit UI

### 10.1 Export the policy trace to a `.prog` file

The Gazebo policy runner now auto-exports to
`/workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog`
at the end of every episode, overwriting the file in place. You no longer
need to run `export_policy_program` by hand before each real-robot attempt.

Only run the manual export below if you disabled auto-export
(`--no-export-prog`) or you are exporting an older JSONL trace that was
not produced by the runner:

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

The exported policy program uses the same structure as the reference
`ur5-robotiq-ros2-control` path:

- `movetonamed(lerobot_start)` to get to the startup pose
- `movetonamed(lerobot_start)` only at the start, without an extra trace-step-0 `movetojoint([...])`
- `set_step_time(0.1)` for 10 Hz replay
- `jointdelta([...])` for smooth batched UR trajectory playback
- binary `opengripper` / `closegripper` transitions only when the trace actually changes state

### 10.2 Build the ROS workspace inside `lerobot-ur5sim`

Inside `lerobot-ur5sim`:

```bash
docker exec -it lerobot-ur5sim bash

source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws

colcon build --merge-install --symlink-install \
  --build-base /workspace/ros2_ws/build_robot_exec \
  --packages-select robotiq_2f_urcap_adapter ur5_teleop_msgs ur5_curobo_control lerobot_smolvla_bridge

source /workspace/ros2_ws/install/setup.bash
```

Use the dedicated in-container build base above. This avoids stale symlink-install artifacts from older `/workspace/ros2_ws/build` trees while still writing the usable install tree to `/workspace/ros2_ws/install`.
If `colcon` fails in Gazebo or `jsoncppConfig.cmake`, verify:

```bash
which cmake
readlink -f "$(command -v cmake)"
cmake --version
```

Expected:
- `which cmake` -> `/opt/venv/bin/cmake`
- resolved path -> `/usr/bin/cmake`
- version -> system CMake from Ubuntu/ROS Humble, not PyPI CMake 4.x

### 10.3 Start the full real-robot stack

One command, from either side. `launch_all.sh` auto-detects whether it is
running on the host or inside `lerobot-ur5sim` and launches the correct
mode:

From the host:

```bash
./launch_all.sh --real
```

Or, equivalently, from inside the container:

```bash
docker exec -it lerobot-ur5sim bash
/workspace/launch_all.sh --real
```

You do not need to run both. Pick one side.

If you launch from the host, this one command also starts the program
executor inside `lerobot-ur5sim` in the `Executor` tmux window. You do
not need a second manual `docker exec ... ./scripts/run_program_executor.sh`
terminal anymore.

On the host the launcher spawns a `gnome-terminal` attached to the tmux
session and opens the Streamlit UI. When Chrome or Chromium is available
it uses a dedicated app-style browser window that can be cleaned up by
the stop script; otherwise it falls back to `xdg-open`. Inside the
container it just prints `tmux attach -t ur5` and expects you to attach
manually.

This creates tmux session `ur5` with separate windows for:

- `UR5-Driver`
- `Gripper` (only with `--real`)
- `cuRobo` (host only)
- `Executor`
- `API` (host only)
- `UI`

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

### 10.3.1 Stop the full stack

A plain `tmux kill-session -t ur5` used to leave the Streamlit UI, rviz,
the gnome-terminal window, and container-side ROS processes alive. It is
now wired to trigger full cleanup automatically. `launch_all.sh` still
registers a tmux `session-closed` hook, and it also starts a small host
watchdog process that notices when the tmux session disappears and then
runs `stop_all.sh`. Either of the following works and does the full
teardown:

```bash
./stop_all.sh
./launch_all.sh --stop
tmux kill-session -t ur5   # also triggers the cleanup hook
```

`stop_all.sh` kills:

- the tmux session
- the host-side session watchdog started by `launch_all.sh`
- the gnome-terminal window spawned by `launch_all.sh`
- the dedicated Chrome/Chromium app window when launched that way, or the
  background `xdg-open` helper on fallback
- container-side `rviz2`, `ros2 launch`, `program_executor_node`,
  `program_selector_ui` / `streamlit run`, `gesture_safety_monitor`,
  `robotiq_2f_adapter_node`, `dashboard_client`,
  `ur_ros2_control_node`, `controller_manager`, `robot_state_publisher`

Required preconditions:

- Gazebo remains isolated on `ROS_DOMAIN_ID=11`
- the real robot graph uses `ROS_DOMAIN_ID=77`
- `scaled_joint_trajectory_controller` must be active
- `External Control` must be loaded and running on the robot

Notes:

- policy-generated `.prog` files now execute as batched `jointdelta` trajectories; their frequency is controlled by `set_step_time(...)` in the program file
- the Docker image now includes the cuRobo source tree and CUDA toolkit, so the same executor also supports pose planning, teleop planning, and pose-based UI actions in-container
- the first cuRobo planning call may JIT-compile CUDA extensions at runtime; run the container with `--gpus all` and expect that first call to be slower

### 10.4 Manual equivalent

`launch_all.sh` is already the one-shot entry point for both sides.
The manual per-component invocations below are only useful if you are
debugging a single service in isolation. In the normal workflow you do
not need to run `run_program_executor.sh --real` by hand; the launcher
does it for you in its `Executor` tmux window.

If you need to debug the components individually:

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

- if you run `./scripts/run_program_executor.sh` or `./scripts/run_program_ui.sh`
  from the host repo checkout and the host ROS workspace is missing or stale,
  the scripts now auto-delegate into the running `lerobot-ur5sim` container
  by default
- force container explicitly with:
  - `LEROBOT_PROGRAM_RUN_TARGET=container ./scripts/run_program_executor.sh ...`
  - `LEROBOT_PROGRAM_RUN_TARGET=container ./scripts/run_program_ui.sh`
- force local host execution with:
  - `LEROBOT_PROGRAM_RUN_TARGET=local ./scripts/run_program_executor.sh ...`

Container terminal 4:

```bash
docker exec -it lerobot-ur5sim bash

export ROS_DOMAIN_ID=77
cd /workspace
./scripts/run_program_ui.sh
```

The UI is:

- `scripts/program_selector_ui.py`
- backed by `/ur5_program_executor/*` services
- safe to use with the same `scaled_joint_trajectory_controller` stack as the driver

### 10.6 Real robot checks

From any container terminal on domain `77`:

```bash
ros2 control list_controllers -v
ros2 topic echo /joint_states --once
```

Expected:

- `joint_state_broadcaster` -> `active`
- `scaled_joint_trajectory_controller` -> `active`
- live `/joint_states`
