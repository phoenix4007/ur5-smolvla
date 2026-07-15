#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -f /opt/ros/humble/setup.bash ]; then
  # shellcheck disable=SC1091
  set +u
  source /opt/ros/humble/setup.bash >/dev/null 2>&1 || true
  set -u
fi
if [ -f /workspace/ros2_ws/install/setup.bash ]; then
  # shellcheck disable=SC1091
  set +u
  source /workspace/ros2_ws/install/setup.bash >/dev/null 2>&1 || true
  set -u
elif [ -f "${ROOT_DIR}/ros2_ws/install/setup.bash" ]; then
  # shellcheck disable=SC1091
  set +u
  source "${ROOT_DIR}/ros2_ws/install/setup.bash" >/dev/null 2>&1 || true
  set -u
fi

export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
ASSIST_ROS_DOMAIN_ID="${AUTONOMOUS_ASSIST_ROS_DOMAIN_ID:-77}"
export ROS_DOMAIN_ID="$ASSIST_ROS_DOMAIN_ID"

python3 -m multi_agent_ai.vision_servo_grasp \
  --program "${AUTONOMOUS_ASSIST_PROGRAM:-/workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog}" \
  --actions-jsonl "${AUTONOMOUS_ASSIST_ACTIONS:-/workspace/outputs/latest_policy_actions.jsonl}" \
  --ros-domain-id "$ASSIST_ROS_DOMAIN_ID" \
  "$@"
