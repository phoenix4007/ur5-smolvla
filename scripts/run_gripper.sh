#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ROS_WS_INSTALL_SETUP="$REPO_ROOT/ros2_ws/install/setup.bash"
ROBOT_IP="${1:-${LEROBOT_REAL_UR5_IP:-192.168.0.105}}"

if [[ ! -f "$ROS_WS_INSTALL_SETUP" ]]; then
  echo "Missing workspace install: $ROS_WS_INSTALL_SETUP" >&2
  echo "Build the ROS workspace inside lerobot-ur5sim first." >&2
  exit 1
fi

export PYTHONPATH="/opt/ros/humble/local/lib/python3.10/dist-packages:/opt/ros/humble/lib/python3.10/site-packages:${PYTHONPATH:-}"
set +u
source /opt/ros/humble/setup.bash
source "$ROS_WS_INSTALL_SETUP"
set -u

exec ros2 run robotiq_2f_urcap_adapter robotiq_2f_adapter_node.py --ros-args -p robot_ip:="$ROBOT_IP"
