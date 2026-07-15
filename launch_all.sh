#!/usr/bin/env bash
# ============================================
# Launch All UR5 Services
# ============================================
# Unified launcher for the real / sim UR5 stack.
#
# Works from BOTH sides:
#   - On the host (Linux with docker): runs each ROS process inside the
#     `lerobot-ur5sim` container via `docker exec`, and opens a gnome-terminal
#     that attaches to the tmux session.
#   - Inside the `lerobot-ur5sim` container: runs the same scripts natively
#     in tmux windows. No docker calls, no gnome-terminal, no browser spawn.
#
# Usage:
#   ./launch_all.sh              # All services (fake hardware)
#   ./launch_all.sh --real       # Real robot + gripper adapter
#   ./launch_all.sh --no-ui      # Skip the Streamlit UI
#   ./launch_all.sh --real --program ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog
#   ./launch_all.sh --stop       # Kill the session and clean up GUI + container processes
#
# To stop everything (UI, rviz, gnome-terminal, container ROS processes):
#   ./stop_all.sh
#   # or: ./launch_all.sh --stop
# `tmux kill-session -t ur5` now also triggers the same cleanup automatically
# via a session-closed hook registered at launch time.
# ============================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"
SESSION="${LEROBOT_TMUX_SESSION:-ur5}"
CONTAINER_NAME="${LEROBOT_CONTAINER_NAME:-lerobot-ur5sim}"
REAL_ROBOT_IP="${LEROBOT_REAL_UR5_IP:-192.168.0.105}"
PID_FILE="${LEROBOT_STOP_PID_FILE:-/tmp/ur5_launch.${SESSION}.pids}"
DEFAULT_PROGRAM_IN_CONTAINER="/workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog"

USE_FAKE="true"
LAUNCH_UI=true
PROGRAM_FILE_ARG=""
DO_STOP=false

inside_container() {
  [[ -f /.dockerenv ]] || [[ "$SCRIPT_DIR" == /workspace* ]]
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --real|-r)
      USE_FAKE="false"
      shift
      ;;
    --fake|-f)
      USE_FAKE="true"
      shift
      ;;
    --no-ui)
      LAUNCH_UI=false
      shift
      ;;
    --stop|-s)
      DO_STOP=true
      shift
      ;;
    --help|-h)
      cat <<USAGE
Usage: $0 [--real] [--fake] [--no-ui] [--stop] [--program <path>] [PROGRAM_FILE]

Options:
  --real, -r          Use the real robot and Robotiq adapter
  --fake, -f          Use fake hardware (default)
  --no-ui             Skip launching the Streamlit UI
  --stop, -s          Kill the session and clean up GUI + container processes
  --program <path>    Program file path inside this repo or /workspace
  --help, -h          Show this help

The script auto-detects host vs container context:
  - on host: runs the ROS stack inside '${CONTAINER_NAME}' via docker exec
  - in container: runs scripts natively (no docker, no gnome-terminal)

Examples:
  ./launch_all.sh --real
  ./launch_all.sh --real --program ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog
  ./launch_all.sh --stop
USAGE
      exit 0
      ;;
    --program)
      shift
      PROGRAM_FILE_ARG="${1:-}"
      if [[ -z "$PROGRAM_FILE_ARG" ]]; then
        echo "--program requires a path argument" >&2
        exit 1
      fi
      shift
      ;;
    *)
      if [[ "$1" == --* ]]; then
        echo "Unknown option: $1" >&2
        exit 1
      fi
      PROGRAM_FILE_ARG="$1"
      shift
      ;;
  esac
done

if [[ "$DO_STOP" == true ]]; then
  exec "$SCRIPT_DIR/stop_all.sh"
fi

resolve_program_path() {
  local input_path="$1"
  local repo_root_abs
  repo_root_abs="$(readlink -f "$REPO_ROOT")"

  if [[ -z "$input_path" ]]; then
    if inside_container; then
      printf '%s\n' "$DEFAULT_PROGRAM_IN_CONTAINER"
    else
      printf '%s\n' "$DEFAULT_PROGRAM_IN_CONTAINER"
    fi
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

  if inside_container; then
    printf '%s\n' "$abs_path"
  else
    if [[ "$abs_path" != "$repo_root_abs"* ]]; then
      echo "Program file must be inside $repo_root_abs or already use a /workspace path." >&2
      exit 1
    fi
    printf '/workspace%s\n' "${abs_path#$repo_root_abs}"
  fi
}

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing required command: $1" >&2
    exit 1
  fi
}

require_command tmux

if inside_container; then
  # Inside the container we run scripts directly.
  ROS_WS_INSTALL_SETUP="/workspace/ros2_ws/install/setup.bash"
  if [[ ! -f "$ROS_WS_INSTALL_SETUP" ]]; then
    echo "Missing $ROS_WS_INSTALL_SETUP." >&2
    echo "Build the ROS workspace before launching the stack." >&2
    exit 1
  fi
  PROGRAM_FILE_RESOLVED="$(resolve_program_path "$PROGRAM_FILE_ARG")"
  if [[ ! -f "$PROGRAM_FILE_RESOLVED" ]]; then
    echo "Program file not found: $PROGRAM_FILE_RESOLVED" >&2
    exit 1
  fi
else
  require_command docker

  if ! docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
    echo "Container '$CONTAINER_NAME' does not exist." >&2
    echo "Start lerobot-ur5sim first." >&2
    exit 1
  fi

  if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME")" != "true" ]]; then
    echo "Container '$CONTAINER_NAME' is not running." >&2
    echo "Start lerobot-ur5sim first." >&2
    exit 1
  fi

  if ! docker exec "$CONTAINER_NAME" test -f /workspace/ros2_ws/install/setup.bash; then
    echo "Missing /workspace/ros2_ws/install/setup.bash inside $CONTAINER_NAME." >&2
    echo "Build the ROS workspace in the container before launching the real-robot stack." >&2
    exit 1
  fi

  PROGRAM_FILE_RESOLVED="$(resolve_program_path "$PROGRAM_FILE_ARG")"
  PROGRAM_FILE_Q="$(printf '%q' "$PROGRAM_FILE_RESOLVED")"

  if ! docker exec "$CONTAINER_NAME" test -f "$PROGRAM_FILE_RESOLVED"; then
    echo "Program file not found in container: $PROGRAM_FILE_RESOLVED" >&2
    exit 1
  fi
fi

echo "Launching UR5 services (fake=$USE_FAKE, ui=$LAUNCH_UI, inside_container=$(inside_container && echo yes || echo no))"
echo "Robot IP: $REAL_ROBOT_IP"
echo "Program:  $PROGRAM_FILE_RESOLVED"

# Clean up any prior session and tracked PIDs before we start a fresh one.
"$SCRIPT_DIR/stop_all.sh" >/dev/null 2>&1 || true

DRIVER_MODE_FLAG="--fake"
EXECUTOR_MODE_FLAG="--fake"
if [[ "$USE_FAKE" == "false" ]]; then
  DRIVER_MODE_FLAG="--real"
  EXECUTOR_MODE_FLAG="--real"
fi

# Build the "run this inside a tmux pane" command wrappers. On the host these
# wrap `docker exec -it <container> bash -lc '...'`. Inside the container they
# run the script directly.
if inside_container; then
  wrap() {
    local cmd="$1"
    printf 'export ROS_DOMAIN_ID=77 && cd /workspace && %s' "$cmd"
  }
else
  wrap() {
    local cmd="$1"
    printf 'docker exec -it %q bash -lc %q' "$CONTAINER_NAME" "export ROS_DOMAIN_ID=77 && cd /workspace && $cmd"
  }
fi

DRIVER_CMD="$(wrap "/workspace/scripts/run_ur5_driver.sh $DRIVER_MODE_FLAG --robot-ip $REAL_ROBOT_IP")"
GRIPPER_CMD="$(wrap "/workspace/scripts/run_gripper.sh $REAL_ROBOT_IP")"
PROGRAM_FILE_Q_INNER="$(printf '%q' "$PROGRAM_FILE_RESOLVED")"
EXECUTOR_CMD="$(wrap "/workspace/scripts/run_program_executor.sh $EXECUTOR_MODE_FLAG $PROGRAM_FILE_Q_INNER")"
UI_CMD="$(wrap "/workspace/scripts/run_program_ui.sh")"

tmux new-session -d -s "$SESSION" -n "UR5-Driver" \
  "echo '[UR5 Driver] Starting...'; $DRIVER_CMD; exec bash"

if [[ "$USE_FAKE" == "false" ]]; then
  tmux new-window -t "$SESSION" -n "Gripper" \
    "echo '[Gripper] Waiting 8s for UR5 driver...'; sleep 8; echo '[Gripper] Starting Robotiq adapter...'; $GRIPPER_CMD; exec bash"
fi

# Window: cuRobo motion planner (host script; not run inside the container)
if ! inside_container; then
  tmux new-window -t "$SESSION" -n "cuRobo" \
    "echo '[cuRobo] Waiting 2s...'; sleep 2; echo '[cuRobo] Starting cuRobo control node...'; \"$SCRIPT_DIR/run_curobo.sh\"; exec bash"
fi

tmux new-window -t "$SESSION" -n "Executor" \
  "echo '[Executor] Waiting 4s...'; sleep 4; echo '[Executor] Starting program executor...'; $EXECUTOR_CMD; exec bash"

if ! inside_container; then
  tmux new-window -t "$SESSION" -n "API" \
    "echo '[API] Waiting 6s...'; sleep 6; echo '[API] Starting External Control API...'; \"$SCRIPT_DIR/run_external_api.sh\"; exec bash"
fi

if [[ "$LAUNCH_UI" == true ]]; then
  tmux new-window -t "$SESSION" -n "UI" \
    "echo '[UI] Waiting 6s...'; sleep 6; echo '[UI] Starting Streamlit UI...'; $UI_CMD; exec bash"
fi

tmux select-window -t "$SESSION:0"

# Register a cleanup hook so `tmux kill-session -t <session>` also kills the
# GUI processes and any lingering container-side ROS processes.
STOP_SCRIPT_Q="$(printf '%q' "$SCRIPT_DIR/stop_all.sh")"
tmux set-hook -t "$SESSION" session-closed "run-shell 'LEROBOT_TMUX_SESSION=${SESSION} LEROBOT_CONTAINER_NAME=${CONTAINER_NAME} LEROBOT_STOP_PID_FILE=${PID_FILE} ${STOP_SCRIPT_Q} >/tmp/ur5_stop.log 2>&1 &'" || true

# Track GUI PIDs (so `./stop_all.sh` can kill them even if the user closes the
# terminal / browser out-of-band).
: > "$PID_FILE"
printf 'session=%s\n' "$SESSION" >> "$PID_FILE"

(
  while tmux has-session -t "$SESSION" >/dev/null 2>&1; do
    sleep 1
  done
  LEROBOT_TMUX_SESSION="$SESSION" \
  LEROBOT_CONTAINER_NAME="$CONTAINER_NAME" \
  LEROBOT_STOP_PID_FILE="$PID_FILE" \
  "$SCRIPT_DIR/stop_all.sh" >/tmp/ur5_stop.log 2>&1 || true
) &
WATCHDOG_PID=$!
printf 'watchdog_pid=%s\n' "$WATCHDOG_PID" >> "$PID_FILE"

if ! inside_container && command -v gnome-terminal >/dev/null 2>&1 && [[ -n "${DISPLAY:-}" ]]; then
  env -u GIO_MODULE_DIR -u GDK_PIXBUF_MODULE_FILE -u GDK_PIXBUF_MODULEDIR \
      -u GTK_PATH -u GTK_EXE_PREFIX -u GTK_IM_MODULE_FILE \
      -u LOCPATH -u SNAP_LIBRARY_PATH -u GSETTINGS_SCHEMA_DIR \
      gnome-terminal --title="UR5 Control" -- tmux attach-session -t "$SESSION" >/dev/null 2>&1 &
  GT_PID=$!
  printf 'gnome_terminal_pid=%s\n' "$GT_PID" >> "$PID_FILE"
else
  # No display or inside container: let the caller attach explicitly.
  echo "Attach to the tmux session with: tmux attach -t $SESSION"
fi

if ! inside_container && [[ "$LAUNCH_UI" == true ]] && [[ -n "${DISPLAY:-}" ]]; then
  BROWSER_URL="http://localhost:8501"
  if command -v google-chrome >/dev/null 2>&1; then
    bash -lc "sleep 10; exec google-chrome --new-window --app=$(printf '%q' "$BROWSER_URL") >/dev/null 2>&1" &
    BR_PID=$!
    printf 'browser_pid=%s\n' "$BR_PID" >> "$PID_FILE"
  elif command -v chromium-browser >/dev/null 2>&1; then
    bash -lc "sleep 10; exec chromium-browser --new-window --app=$(printf '%q' "$BROWSER_URL") >/dev/null 2>&1" &
    BR_PID=$!
    printf 'browser_pid=%s\n' "$BR_PID" >> "$PID_FILE"
  elif command -v chromium >/dev/null 2>&1; then
    bash -lc "sleep 10; exec chromium --new-window --app=$(printf '%q' "$BROWSER_URL") >/dev/null 2>&1" &
    BR_PID=$!
    printf 'browser_pid=%s\n' "$BR_PID" >> "$PID_FILE"
  elif command -v xdg-open >/dev/null 2>&1; then
    (
      sleep 10
      xdg-open "$BROWSER_URL" >/dev/null 2>&1 || true
    ) &
    BR_PID=$!
    printf 'browser_pid=%s\n' "$BR_PID" >> "$PID_FILE"
  fi
fi

echo ""
echo "tmux session '$SESSION' running."
echo "Switch windows: Ctrl-b + [0-3] or Ctrl-b + n/p"
echo "Detach:         Ctrl-b + d"
echo "Re-attach:      tmux attach -t $SESSION"
echo "Stop all:       $SCRIPT_DIR/stop_all.sh   (or: $0 --stop)"
