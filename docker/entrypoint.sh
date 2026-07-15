#!/usr/bin/env bash
set -eo pipefail

# ROS setup scripts reference optional vars that may be unset.
# Avoid nounset behavior while sourcing.
set +u
source /opt/ros/humble/setup.bash
set -u

if [ ! -x /opt/venv/bin/python ]; then
  echo "Missing /opt/venv in container. Rebuild image: docker build -t lerobot-ur5-sim ."
  exit 1
fi

# LeRobot depends on the PyPI `cmake` package, which drops a CMake 4.x wrapper
# into /opt/venv/bin. ROS Humble + Gazebo packages in Ubuntu 22.04 expect the
# distro CMake 3.22 toolchain instead, so always pin the executable wrappers
# back to the system binaries before any colcon/ROS work happens.
ensure_system_cmake_wrappers() {
  rm -f /opt/venv/bin/cmake /opt/venv/bin/ctest /opt/venv/bin/cpack || true
  ln -sf /usr/bin/cmake /opt/venv/bin/cmake
  ln -sf /usr/bin/ctest /opt/venv/bin/ctest
  ln -sf /usr/bin/cpack /opt/venv/bin/cpack
}

ensure_system_cmake_wrappers

if [ -d /usr/local/cuda/bin ]; then
  export CUDA_HOME=/usr/local/cuda
  export PATH="/usr/local/cuda/bin:${PATH}"
  export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
fi
if [ -d /opt/curobo-src/src ] && [ -z "${CUROBO_SRC_PATH:-}" ]; then
  export CUROBO_SRC_PATH=/opt/curobo-src/src
fi
if [ -d "${CUROBO_SRC_PATH:-/opt/curobo-src/src}" ]; then
  export PYTHONPATH="${CUROBO_SRC_PATH:-/opt/curobo-src/src}:${PYTHONPATH:-}"
fi

# Let ROS2 (system python) see venv site-packages
VENV_SITE_PKGS="$(/opt/venv/bin/python -c 'import site; print(site.getsitepackages()[0])')"
CMEEL_SITE_PKGS="${VENV_SITE_PKGS}/cmeel.prefix/lib/python3.10/site-packages"
export PYTHONPATH="/workspace/lerobot/src:/workspace/sim_libero/lerobot-libero:${CMEEL_SITE_PKGS}:${VENV_SITE_PKGS}:${PYTHONPATH:-}"

# Repair stale venv volumes that still contain incompatible NumPy / pandas / pin stacks.
if ! /opt/venv/bin/python - <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

def ok() -> bool:
    try:
        def base_version(name: str) -> str:
            return version(name).split("+", 1)[0]

        import numpy as np
        major, minor, *_ = [int(p) for p in np.__version__.split(".")]
        if (major, minor) < (1, 24):
            return False
        import pandas  # noqa: F401
        import cv2  # noqa: F401
        if getattr(cv2, "__version__", None) != "4.7.0":
            return False
        if not hasattr(cv2, "imread"):
            return False
        import pinocchio  # noqa: F401
        import yaml  # noqa: F401
        import dotenv  # noqa: F401
        import huggingface_hub  # noqa: F401
        import em  # noqa: F401
        import lark  # noqa: F401
        import scipy  # noqa: F401
        import h5py  # noqa: F401
        import psutil  # noqa: F401
        import streamlit  # noqa: F401
        import curobo  # noqa: F401
        if base_version("torch") != "2.7.1":
            return False
        if base_version("torchvision") != "0.22.1":
            return False
        if base_version("torchaudio") != "2.7.1":
            return False
        if version("wandb") != "0.21.4":
            return False
        # Importing the top-level kaggle package requires kaggle.json and can
        # fail on otherwise healthy environments. Check installed metadata
        # instead so missing credentials do not trigger a full repair loop.
        if version("kaggle").split(".", 1)[0] != "1":
            return False
    except PackageNotFoundError:
        return False
    except Exception:
        return False
    return True

sys.exit(0 if ok() else 1)
PY
then
  echo "[entrypoint] Repairing Python env: simulation, ROS build, and bridge dependencies"
  /opt/venv/bin/python -m pip uninstall -y \
    numpy opencv-python opencv-python-headless pin cmeel-boost coal libcoal libpinocchio \
    torch torchvision torchaudio triton wandb >/dev/null 2>&1 || true
  /opt/venv/bin/python -m pip install --no-cache-dir \
    "torch==2.7.1" "torchvision==0.22.1" "torchaudio==2.7.1" --index-url "https://download.pytorch.org/whl/cu126"
  /opt/venv/bin/python -m pip install --no-cache-dir \
    "numpy==1.24.4" "opencv-python==4.7.0.72" "pin==2.6.20" "empy==3.3.4" lark typeguard \
    scipy h5py psutil streamlit pybind11 \
    "wandb==0.21.4" \
    "huggingface_hub>=0.30.0" "kaggle>=1.6.12" "python-dotenv>=1.0.1" "PyYAML>=6.0.2" "requests>=2.32.0"
  ensure_system_cmake_wrappers
  /opt/venv/bin/python -m pip check || true
fi

if [ -f /workspace/ros2_ws/install/setup.bash ]; then
  set +u
  source /workspace/ros2_ws/install/setup.bash
  set -u
fi

exec "$@"
