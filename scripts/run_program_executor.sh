#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ROS_WS_ROOT="$REPO_ROOT/ros2_ws"
ROS_WS_INSTALL_SETUP="$ROS_WS_ROOT/install/setup.bash"
DEFAULT_PROGRAM="$ROS_WS_ROOT/src/ur5_curobo_control/programs/latest_policy_actions.prog"
CONTAINER_NAME="${LEROBOT_CONTAINER_NAME:-lerobot-ur5sim}"
RUN_TARGET="${LEROBOT_PROGRAM_RUN_TARGET:-auto}"

PROGRAM_FILE=""
AUTO_EXECUTE=false
USE_FAKE_HARDWARE=true
PRESENTER_CONTROL=false
DEFAULT_SPEED=0.3
MIN_JOINT_MOVE_DURATION=1.0
TRAJECTORY_DT=0.05

while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute|-e)
      AUTO_EXECUTE=true
      shift
      ;;
    --presenter|-p)
      PRESENTER_CONTROL=true
      shift
      ;;
    --no-presenter)
      PRESENTER_CONTROL=false
      shift
      ;;
    --real|-r)
      USE_FAKE_HARDWARE=false
      shift
      ;;
    --fake|-f)
      USE_FAKE_HARDWARE=true
      shift
      ;;
    --speed)
      DEFAULT_SPEED="$2"
      shift 2
      ;;
    --min-duration)
      MIN_JOINT_MOVE_DURATION="$2"
      shift 2
      ;;
    --trajectory-dt)
      TRAJECTORY_DT="$2"
      shift 2
      ;;
    --help|-h)
      cat <<USAGE
Usage: $0 [OPTIONS] [PROGRAM_FILE]

Options:
  --container           Force execution inside the lerobot-ur5sim container
  --local               Force local host execution
  --execute, -e         Auto-execute the program after loading
  --real, -r            Use real hardware / gripper action server
  --fake, -f            Use fake hardware (default)
  --presenter, -p       Enable presenter control
  --no-presenter        Disable presenter control
  --speed <0..1>        Default speed factor for movetojoint/movetopose (default: 0.3)
  --min-duration <sec>  Minimum duration per movetojoint step (default: 1.0)
  --trajectory-dt <sec> cuRobo interpolation dt (default: 0.05)

If PROGRAM_FILE is omitted and $DEFAULT_PROGRAM exists, it is used automatically.
Policy programs exported from JSONL use jointdelta + set_step_time(...); for
those programs the replay frequency comes from the .prog file, not --speed.
USAGE
      exit 0
      ;;
    --container)
      RUN_TARGET="container"
      shift
      ;;
    --local)
      RUN_TARGET="local"
      shift
      ;;
    *)
      PROGRAM_FILE="$1"
      shift
      ;;
  esac
done

inside_container() {
  [[ -f /.dockerenv ]] || [[ "$REPO_ROOT" == /workspace* ]]
}

container_ready() {
  docker inspect "$CONTAINER_NAME" >/dev/null 2>&1 \
    && [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == "true" ]] \
    && docker exec "$CONTAINER_NAME" test -f /workspace/ros2_ws/install/setup.bash >/dev/null 2>&1
}

local_workspace_ready() {
  [[ -f "$ROS_WS_INSTALL_SETUP" ]] \
    && [[ -f "$ROS_WS_ROOT/install/share/ur5_curobo_control/package.bash" ]]
}

resolve_program_path_for_container() {
  local input_path="$1"
  local repo_root_abs
  repo_root_abs="$(readlink -f "$REPO_ROOT")"

  if [[ -z "$input_path" ]]; then
    printf '%s\n' "/workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog"
    return
  fi
  if [[ "$input_path" == /workspace/* ]]; then
    printf '%s\n' "$input_path"
    return
  fi

  local host_path="$input_path"
  if [[ ! -e "$host_path" && -e "$REPO_ROOT/$host_path" ]]; then
    host_path="$REPO_ROOT/$host_path"
  fi
  local abs_path
  abs_path="$(readlink -f "$host_path")"
  if [[ ! -e "$abs_path" ]]; then
    echo "Program file not found: $input_path" >&2
    exit 1
  fi
  if [[ "$abs_path" != "$repo_root_abs"* ]]; then
    echo "Program file must be inside $repo_root_abs or already use a /workspace path." >&2
    exit 1
  fi
  printf '/workspace%s\n' "${abs_path#$repo_root_abs}"
}

delegate_to_container() {
  local container_program=""
  local ros_domain="${ROS_DOMAIN_ID:-77}"
  local -a cmd=(/workspace/scripts/run_program_executor.sh)
  [[ "$AUTO_EXECUTE" == true ]] && cmd+=(--execute)
  if [[ "$USE_FAKE_HARDWARE" == true ]]; then
    cmd+=(--fake)
  else
    cmd+=(--real)
  fi
  if [[ "$PRESENTER_CONTROL" == true ]]; then
    cmd+=(--presenter)
  else
    cmd+=(--no-presenter)
  fi
  cmd+=(--speed "$DEFAULT_SPEED" --min-duration "$MIN_JOINT_MOVE_DURATION" --trajectory-dt "$TRAJECTORY_DT")
  container_program="$(resolve_program_path_for_container "$PROGRAM_FILE")"
  [[ -n "$container_program" ]] && cmd+=("$container_program")

  printf '%s\n' "Host ROS workspace is unavailable or bypassed. Delegating program executor to container '$CONTAINER_NAME'." >&2

  local -a docker_flags=(-i)
  if [[ -t 0 && -t 1 ]]; then
    docker_flags=(-it)
  fi
  local container_cmd
  printf -v container_cmd '%q ' "${cmd[@]}"
  exec docker exec "${docker_flags[@]}" "$CONTAINER_NAME" bash -lc "cd /workspace && export ROS_DOMAIN_ID=${ros_domain} && ${container_cmd% }"
}

if ! inside_container; then
  case "$RUN_TARGET" in
    container)
      if ! container_ready; then
        echo "Requested --container but '$CONTAINER_NAME' is not running with a built ROS workspace." >&2
        exit 1
      fi
      delegate_to_container
      ;;
    auto)
      if ! local_workspace_ready && container_ready; then
        delegate_to_container
      fi
      ;;
    local)
      ;;
    *)
      echo "Unsupported LEROBOT_PROGRAM_RUN_TARGET: $RUN_TARGET" >&2
      exit 1
      ;;
  esac
fi

if [[ -z "$PROGRAM_FILE" && -f "$DEFAULT_PROGRAM" ]]; then
  PROGRAM_FILE="$DEFAULT_PROGRAM"
fi

if [[ ! -f "$ROS_WS_INSTALL_SETUP" ]]; then
  echo "Missing workspace install: $ROS_WS_INSTALL_SETUP" >&2
  echo "Build the ROS workspace inside lerobot-ur5sim first:" >&2
  echo "  cd $ROS_WS_ROOT && colcon build --merge-install --symlink-install --build-base $ROS_WS_ROOT/build_robot_exec --packages-select robotiq_2f_urcap_adapter ur5_teleop_msgs ur5_curobo_control lerobot_smolvla_bridge" >&2
  exit 1
fi

if [[ -n "${CUROBO_CONDA_ENV:-}" ]]; then
  CONDA_ENV_NAME="$CUROBO_CONDA_ENV"
else
  CONDA_ENV_NAME="ur5_python"
fi

if [[ -d /opt/curobo-src/src && -z "${CUROBO_SRC_PATH:-}" ]]; then
  export CUROBO_SRC_PATH=/opt/curobo-src/src
fi

if [[ -d /usr/local/cuda/bin ]]; then
  export CUDA_HOME=/usr/local/cuda
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi

if [[ -n "${CUROBO_SRC_PATH:-}" && -d "${CUROBO_SRC_PATH}" ]]; then
  export PYTHONPATH="${CUROBO_SRC_PATH}:${PYTHONPATH:-}"
fi

prepend_pythonpath_dir() {
  local dir="$1"
  [[ -d "$dir" ]] || return 0
  if [[ -n "${PYTHONPATH:-}" ]]; then
    export PYTHONPATH="${dir}:${PYTHONPATH}"
  else
    export PYTHONPATH="${dir}"
  fi
}

for venv_site in /opt/venv/lib/python3*/site-packages /opt/venv/lib/python3*/dist-packages; do
  [[ -d "$venv_site" ]] || continue
  prepend_pythonpath_dir "$venv_site"
done

if ! /opt/venv/bin/python -c "import curobo" >/dev/null 2>&1; then
  if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV_NAME" || true
  elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV_NAME" || true
  fi
fi

export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export PYTHONPATH="/opt/ros/humble/local/lib/python3.10/dist-packages:/opt/ros/humble/lib/python3.10/site-packages:${PYTHONPATH:-}"
set +u
source /opt/ros/humble/setup.bash
source "$ROS_WS_INSTALL_SETUP"
set -u

if ! ros2 pkg prefix ur5_curobo_control >/dev/null 2>&1; then
  if ! inside_container && [[ "$RUN_TARGET" == "auto" ]] && container_ready; then
    delegate_to_container
  fi
  echo "Package 'ur5_curobo_control' not found after sourcing $ROS_WS_INSTALL_SETUP" >&2
  exit 1
fi

ARGS=(
  "default_speed:=$DEFAULT_SPEED"
  "trajectory_dt:=$TRAJECTORY_DT"
  "min_joint_move_duration:=$MIN_JOINT_MOVE_DURATION"
  "auto_execute:=$AUTO_EXECUTE"
  "use_fake_hardware:=$USE_FAKE_HARDWARE"
  "presenter_control:=$PRESENTER_CONTROL"
)

if [[ -n "$PROGRAM_FILE" ]]; then
  ARGS+=("program_file:=$PROGRAM_FILE")
fi

echo "============================================"
echo "UR5 Program Executor (lerobot_ur5)"
echo "============================================"
echo "Program file: ${PROGRAM_FILE:-<none>}"
echo "Auto-execute: $AUTO_EXECUTE"
echo "Fake hardware: $USE_FAKE_HARDWARE"
echo "Presenter control: $PRESENTER_CONTROL"
echo "Default speed: $DEFAULT_SPEED"
echo "Minimum joint move duration: $MIN_JOINT_MOVE_DURATION"
echo "Trajectory dt: $TRAJECTORY_DT"
echo "CUROBO_SRC_PATH: ${CUROBO_SRC_PATH:-<installed package>}"
echo "============================================"

exec ros2 launch ur5_curobo_control program_executor.launch.py "${ARGS[@]}"
