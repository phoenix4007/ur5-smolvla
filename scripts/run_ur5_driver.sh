#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ROS_WS_INSTALL_SETUP="$REPO_ROOT/ros2_ws/install/setup.bash"

ROBOT_IP="${LEROBOT_REAL_UR5_IP:-192.168.0.105}"
USE_FAKE_HARDWARE=true
HEADLESS_MODE=true
LAUNCH_DASHBOARD_CLIENT=false
LAUNCH_RVIZ=true
UR_TYPE="ur5"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --real|-r)
      USE_FAKE_HARDWARE=false
      HEADLESS_MODE=false
      LAUNCH_DASHBOARD_CLIENT=true
      shift
      ;;
    --fake|-f)
      USE_FAKE_HARDWARE=true
      HEADLESS_MODE=true
      LAUNCH_DASHBOARD_CLIENT=false
      shift
      ;;
    --no-rviz)
      LAUNCH_RVIZ=false
      shift
      ;;
    --rviz)
      LAUNCH_RVIZ=true
      shift
      ;;
    --robot-ip)
      ROBOT_IP="$2"
      shift 2
      ;;
    --ur-type)
      UR_TYPE="$2"
      shift 2
      ;;
    --help|-h)
      cat <<USAGE
Usage: $0 [--real|--fake] [--robot-ip <ip>] [--ur-type <ur5|ur5e|...>] [--rviz|--no-rviz]

Defaults:
  mode: fake hardware
  robot ip: ${ROBOT_IP}
  ur type: ${UR_TYPE}
  rviz: ${LAUNCH_RVIZ}
USAGE
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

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

exec ros2 launch lerobot_smolvla_bridge ur_driver.launch.py \
  robot_ip:="$ROBOT_IP" \
  ur_type:="$UR_TYPE" \
  use_fake_hardware:="$USE_FAKE_HARDWARE" \
  headless_mode:="$HEADLESS_MODE" \
  launch_rviz:="$LAUNCH_RVIZ" \
  launch_dashboard_client:="$LAUNCH_DASHBOARD_CLIENT" \
  launch_gripper_adapter:=false
