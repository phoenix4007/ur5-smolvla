#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ROS_WS_INSTALL_SETUP="$REPO_ROOT/ros2_ws/install/setup.bash"
UI_SCRIPT="$SCRIPT_DIR/program_selector_ui.py"
PYTHON_BIN="${PROGRAM_UI_PYTHON:-python3}"
CONTAINER_NAME="${LEROBOT_CONTAINER_NAME:-lerobot-ur5sim}"
RUN_TARGET="${LEROBOT_PROGRAM_RUN_TARGET:-auto}"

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
    && [[ -f "$REPO_ROOT/ros2_ws/install/share/ur5_curobo_control/package.bash" ]]
}

delegate_to_container() {
  local ros_domain="${ROS_DOMAIN_ID:-77}"
  printf '%s\n' "Host ROS workspace is unavailable or bypassed. Delegating program UI to container '$CONTAINER_NAME'." >&2
  local -a docker_flags=(-i)
  if [[ -t 0 && -t 1 ]]; then
    docker_flags=(-it)
  fi
  exec docker exec "${docker_flags[@]}" "$CONTAINER_NAME" bash -lc "cd /workspace && export ROS_DOMAIN_ID=${ros_domain} && /workspace/scripts/run_program_ui.sh"
}

if ! inside_container; then
  case "$RUN_TARGET" in
    container)
      if ! container_ready; then
        echo "Requested container UI but '$CONTAINER_NAME' is not running with a built ROS workspace." >&2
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

if [[ ! -f "$ROS_WS_INSTALL_SETUP" ]]; then
  echo "Missing workspace install: $ROS_WS_INSTALL_SETUP" >&2
  echo "Build the ROS workspace inside lerobot-ur5sim first." >&2
  exit 1
fi

export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export PYTHONPATH="/opt/ros/humble/local/lib/python3.10/dist-packages:/opt/ros/humble/lib/python3.10/site-packages:${PYTHONPATH:-}"
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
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

if ! "$PYTHON_BIN" -m streamlit version >/dev/null 2>&1; then
  echo "Installing Streamlit for $PYTHON_BIN..."
  "$PYTHON_BIN" -m pip install --user streamlit
fi

exec "$PYTHON_BIN" -m streamlit run "$UI_SCRIPT" \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  --server.headless true
