#!/usr/bin/env bash
# ============================================
# Stop All UR5 Services
# ============================================
# Companion to launch_all.sh. Kills the tmux session when present, tracked
# background/UI processes, and any lingering ROS processes inside the
# lerobot-ur5sim container.
#
# Safe to run multiple times.
# ============================================

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="${LEROBOT_TMUX_SESSION:-ur5}"
CONTAINER_NAME="${LEROBOT_CONTAINER_NAME:-lerobot-ur5sim}"
PID_FILE="${LEROBOT_STOP_PID_FILE:-/tmp/ur5_launch.${SESSION}.pids}"

inside_container() {
  [[ -f /.dockerenv ]] || [[ "$SCRIPT_DIR" == /workspace* ]]
}

log() {
  printf '[stop_all] %s\n' "$*"
}

kill_pid_quiet() {
  local pid="$1"
  [[ -z "$pid" ]] && return 0
  if kill -0 "$pid" >/dev/null 2>&1; then
    kill -TERM "$pid" >/dev/null 2>&1 || true
    for _ in 1 2 3 4 5; do
      kill -0 "$pid" >/dev/null 2>&1 || return 0
      sleep 0.2
    done
    kill -KILL "$pid" >/dev/null 2>&1 || true
  fi
}

# 1. Kill the tmux session if it exists.
if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$SESSION" >/dev/null 2>&1; then
  log "Killing tmux session '$SESSION'"
  tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
fi

# 2. Kill tracked background and GUI PIDs.
if [[ -f "$PID_FILE" ]]; then
  while IFS='=' read -r key val; do
    [[ -z "${key:-}" || -z "${val:-}" ]] && continue
    case "$key" in
      gnome_terminal_pid|browser_pid|attach_pid|watchdog_pid|driver_pid|gripper_pid|executor_pid|ui_pid|curobo_pid|api_pid)
        log "Killing $key=$val"
        kill_pid_quiet "$val"
        ;;
    esac
  done < "$PID_FILE"
  rm -f "$PID_FILE"
fi

# 3. Kill lingering processes inside the container (rviz, streamlit, executor,
#    drivers, dashboard, gripper adapter). This is what the plain
#    `tmux kill-session` previously missed, because the tmux pane dying left
#    the docker-exec child's container-side processes still alive.
if ! inside_container && command -v docker >/dev/null 2>&1; then
  if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1 \
     && [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == "true" ]]; then
    log "Cleaning up container '$CONTAINER_NAME'"
    docker exec "$CONTAINER_NAME" bash -lc '
      for pat in \
        "streamlit run" \
        "program_selector_ui" \
        "program_executor_node" \
        "gesture_safety_monitor" \
        "robotiq_2f_adapter_node" \
        "dashboard_client" \
        "ur_ros2_control_node" \
        "controller_manager" \
        "robot_state_publisher" \
        "rviz2" \
        "ros2 launch"; do
        pkill -TERM -f "$pat" >/dev/null 2>&1 || true
      done
      sleep 0.3
      for pat in \
        "streamlit run" \
        "program_selector_ui" \
        "program_executor_node" \
        "gesture_safety_monitor" \
        "robotiq_2f_adapter_node" \
        "dashboard_client" \
        "ur_ros2_control_node" \
        "controller_manager" \
        "robot_state_publisher" \
        "rviz2" \
        "ros2 launch"; do
        pkill -KILL -f "$pat" >/dev/null 2>&1 || true
      done
      true
    ' >/dev/null 2>&1 || true
  fi
elif inside_container; then
  log "Cleaning up local ROS processes"
  for pat in \
    "streamlit run" \
    "program_selector_ui" \
    "program_executor_node" \
    "gesture_safety_monitor" \
    "robotiq_2f_adapter_node" \
    "dashboard_client" \
    "ur_ros2_control_node" \
    "controller_manager" \
    "robot_state_publisher" \
    "rviz2" \
    "ros2 launch"; do
    pkill -TERM -f "$pat" >/dev/null 2>&1 || true
  done
  sleep 0.3
  for pat in \
    "streamlit run" \
    "program_selector_ui" \
    "program_executor_node" \
    "gesture_safety_monitor" \
    "robotiq_2f_adapter_node" \
    "dashboard_client" \
    "ur_ros2_control_node" \
    "controller_manager" \
    "robot_state_publisher" \
    "rviz2" \
    "ros2 launch"; do
    pkill -KILL -f "$pat" >/dev/null 2>&1 || true
  done
fi

log "Done."
