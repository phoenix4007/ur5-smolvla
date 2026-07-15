#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONPATH="${PWD}:${PWD}/lerobot/src:${PWD}/sim_libero/lerobot-libero:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="${PWD}/sim_libero/lerobot-libero/.libero"
export PYTHONUNBUFFERED=1
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
export STREAMLIT_SERVER_HEADLESS=true

PYTHON_BIN="${PYTHON_BIN:-python3}"
PORT="${AGENTIC_EXHIBIT_PORT:-8502}"
OPEN_BROWSER="${AGENTIC_OPEN_BROWSER:-true}"
RUNTIME_MODE="${AGENTIC_RUNTIME_MODE:-real}"
ENTRYPOINT="ui"
CLI_ARGS=()

usage() {
  cat <<USAGE
Usage:
  ./scripts/run_agentic_exhibit.sh
  ./scripts/run_agentic_exhibit.sh --real
  ./scripts/run_agentic_exhibit.sh --gazebo
  ./scripts/run_agentic_exhibit.sh --sim --digital-twin
  ./scripts/run_agentic_exhibit.sh --gazebo --digital-twin --mp4-only --task-id 0
  ./scripts/run_agentic_exhibit.sh --gazebo --seed 2586 --mp4-only --task-id 0
  ./scripts/run_agentic_exhibit.sh --real --text "Pick the red cube" --run-policy

Modes:
  --ui                 Launch the Streamlit exhibit UI (default)
  --real               Real-table mode; scene validation is required before policy execution
  --gazebo             Gazebo mode; auto-launches Gazebo through the Gazebo policy runner
  --sim                LIBERO simulation only; no Gazebo launch
  --digital-twin       Use real camera/digital-twin object placement
  --real-camera        Alias for --digital-twin
  --seed N             Use seeded object placement instead of the digital twin
  --mp4-only           CLI run that saves video and .prog, skipping guarded real execution

Common CLI options passed through:
  --text TEXT          Visitor utterance
  --task-id 0|2        Run a supported task directly
  --run-policy         Run the selected policy
  --dry-run            Build the command without running the policy
  --device DEVICE      cuda, cuda:0, or cpu

UI options:
  --port PORT          Preferred Streamlit port (default: 8502; auto-increments if busy)
  --open-browser       Best-effort browser open
  --no-open-browser    Do not try to open a browser
USAGE
}

need_value() {
  local flag="$1"
  local value="${2:-}"
  if [[ -z "$value" || "$value" == --* ]]; then
    echo "$flag requires a value" >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --ui)
      ENTRYPOINT="ui"
      shift
      ;;
    --real)
      RUNTIME_MODE="real"
      CLI_ARGS+=("--real")
      shift
      ;;
    --gazebo)
      RUNTIME_MODE="gazebo"
      CLI_ARGS+=("--gazebo")
      shift
      ;;
    --sim)
      RUNTIME_MODE="sim"
      CLI_ARGS+=("--sim")
      shift
      ;;
    --digital-twin|--digital_twin|--real-camera)
      CLI_ARGS+=("--digital-twin")
      shift
      ;;
    --mp4-only|--save-mp4)
      ENTRYPOINT="cli"
      CLI_ARGS+=("--mp4-only")
      shift
      ;;
    --run-policy|--dry-run|--validate-scene-only)
      ENTRYPOINT="cli"
      CLI_ARGS+=("$1")
      shift
      ;;
    --text|--task-id|--registry|--model|--device|--correction-x-mm|--correction-y-mm|--seed|--episode-count|--episode-trigger)
      need_value "$1" "${2:-}"
      ENTRYPOINT="cli"
      CLI_ARGS+=("$1" "$2")
      shift 2
      ;;
    --port)
      need_value "$1" "${2:-}"
      PORT="$2"
      shift 2
      ;;
    --open-browser)
      OPEN_BROWSER="true"
      shift
      ;;
    --no-open-browser)
      OPEN_BROWSER="false"
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      echo "" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ "$ENTRYPOINT" == "cli" ]]; then
  exec "${PYTHON_BIN}" -m multi_agent_ai "${CLI_ARGS[@]}"
fi

if ! "${PYTHON_BIN}" -m streamlit version >/dev/null 2>&1; then
  echo "Streamlit is not available for ${PYTHON_BIN}." >&2
  echo "Use the project Docker image or install streamlit in the active environment." >&2
  exit 1
fi

choose_port() {
  "${PYTHON_BIN}" -c 'import socket,sys
start=int(sys.argv[1])
for port in range(start, start + 50):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", port))
        except OSError:
            continue
        print(port)
        raise SystemExit(0)
raise SystemExit("No free port found")' "$1"
}

CHOSEN_PORT="$(choose_port "$PORT")"
if [[ "$CHOSEN_PORT" != "$PORT" ]]; then
  echo "Port $PORT is busy; using $CHOSEN_PORT instead."
fi
PORT="$CHOSEN_PORT"
URL="http://localhost:${PORT}"

if [[ "$OPEN_BROWSER" == "true" ]]; then
  (
    sleep 3
    if command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$URL" >/dev/null 2>&1 || true
    elif command -v google-chrome >/dev/null 2>&1; then
      google-chrome --new-window --app="$URL" >/dev/null 2>&1 || true
    elif command -v chromium >/dev/null 2>&1; then
      chromium --new-window --app="$URL" >/dev/null 2>&1 || true
    else
      "${PYTHON_BIN}" -c 'import sys, webbrowser; webbrowser.open(sys.argv[1])' "$URL" >/dev/null 2>&1 || true
    fi
  ) &
fi

export AGENTIC_RUNTIME_MODE="$RUNTIME_MODE"
case "$RUNTIME_MODE" in
  real)
    export ROS_DOMAIN_ID="${AGENTIC_REAL_ROS_DOMAIN_ID:-77}"
    ;;
  gazebo|sim)
    export ROS_DOMAIN_ID="${AGENTIC_SIM_ROS_DOMAIN_ID:-11}"
    ;;
esac

echo "Launching UR5 VLA Agentic Exhibit UI"
echo "Runtime mode: $RUNTIME_MODE"
echo "ROS_DOMAIN_ID: ${ROS_DOMAIN_ID}"
echo "URL: $URL"

exec "${PYTHON_BIN}" -m streamlit run multi_agent_ai/app.py \
  --server.address 0.0.0.0 \
  --server.headless true \
  --server.port "${PORT}" \
  --theme.base dark \
  --theme.primaryColor "#2563eb" \
  --theme.backgroundColor "#0b0f14" \
  --theme.secondaryBackgroundColor "#111821" \
  --theme.textColor "#e8edf2"
