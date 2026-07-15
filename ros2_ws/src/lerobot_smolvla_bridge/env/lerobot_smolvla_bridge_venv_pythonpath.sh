# Add venv site-packages so ROS2 nodes can import torch/lerobot
VENV_SITE="/opt/venv/lib/python3.10/site-packages"
CMEEL_SITE="/opt/venv/lib/python3.10/site-packages/cmeel.prefix/lib/python3.10/site-packages"
if [ -d "$VENV_SITE" ]; then
  export PYTHONPATH="$VENV_SITE:$PYTHONPATH"
  export PATH="/opt/venv/bin:$PATH"
fi
if [ -d "$CMEEL_SITE" ]; then
  export PYTHONPATH="$CMEEL_SITE:$PYTHONPATH"
fi
