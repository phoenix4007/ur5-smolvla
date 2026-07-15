FROM osrf/ros:humble-desktop

ENV DEBIAN_FRONTEND=noninteractive \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    VIRTUAL_ENV=/opt/venv \
    CUDA_HOME=/usr/local/cuda \
    CUROBO_SRC_PATH=/opt/curobo-src/src \
    PYTHONPATH=/opt/curobo-src/src \
    PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64

SHELL ["/bin/bash", "-c"]

RUN set -eux; \
    if [ -f /usr/share/ros-apt-source/ros2.sources ]; then \
      sed -i \
        -e 's/^Types: deb deb-src$/Types: deb/' \
        -e 's|^URIs: http://packages.ros.org/ros2/ubuntu$|URIs: https://packages.ros.org/ros2/ubuntu|' \
        /usr/share/ros-apt-source/ros2.sources; \
    fi

RUN set -eux; \
    apt-get update \
      -o Acquire::Retries=10 \
      -o Acquire::http::Timeout=120 \
      -o Acquire::https::Timeout=120; \
    apt-get install -y --no-install-recommends --fix-missing \
      -o Acquire::Retries=10 \
      -o Acquire::http::Timeout=120 \
      -o Acquire::https::Timeout=120 \
      ca-certificates \
      gnupg \
      wget \
      curl; \
    rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb; \
    dpkg -i cuda-keyring_1.1-1_all.deb; \
    rm -f cuda-keyring_1.1-1_all.deb

RUN set -eux; \
    apt-get update \
      -o Acquire::Retries=10 \
      -o Acquire::http::Timeout=120 \
      -o Acquire::https::Timeout=120; \
    apt-get install -y --no-install-recommends --fix-missing \
      -o Acquire::Retries=10 \
      -o Acquire::http::Timeout=120 \
      -o Acquire::https::Timeout=120 \
      build-essential \
      cuda-toolkit-12-6 \
      git \
      git-lfs \
      ninja-build \
      python3-dev \
      python3-pip \
      python3-venv \
      python3-lxml \
      python3-rosdep \
      python3-colcon-common-extensions \
      python3-catkin-pkg \
      python3-opencv \
      xvfb; \
    rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    apt-get update \
      -o Acquire::Retries=10 \
      -o Acquire::http::Timeout=120 \
      -o Acquire::https::Timeout=120; \
    apt-get install -y --no-install-recommends --fix-missing \
      -o Acquire::Retries=10 \
      -o Acquire::http::Timeout=120 \
      -o Acquire::https::Timeout=120 \
      ros-humble-rmw-cyclonedds-cpp \
      ros-humble-ros2-control \
      ros-humble-ros2-controllers \
      ros-humble-gripper-controllers \
      ros-humble-gazebo-ros2-control \
      ros-humble-gazebo-ros-pkgs \
      ros-humble-xacro \
      ros-humble-cv-bridge \
      ros-humble-message-filters \
      ros-humble-ros2controlcli; \
    rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    apt-get update \
      -o Acquire::Retries=10 \
      -o Acquire::http::Timeout=120 \
      -o Acquire::https::Timeout=120; \
    apt-get install -y --no-install-recommends --fix-missing \
      -o Acquire::Retries=10 \
      -o Acquire::http::Timeout=120 \
      -o Acquire::https::Timeout=120 \
      ros-humble-ur-client-library \
      ros-humble-ur-dashboard-msgs \
      ros-humble-ur-msgs \
      ros-humble-ur-controllers \
      ros-humble-ur-description \
      ros-humble-ur-robot-driver \
      ros-humble-ur-calibration \
      ros-humble-ur-moveit-config; \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN python3 -m venv /opt/venv \
 && python -m pip install --no-cache-dir -U pip wheel "setuptools==79.0.1"

# Install Python dependencies at build time so runtime is fully cached.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
ARG TORCH_VERSION=2.7.1
ARG TORCHVISION_VERSION=0.22.1
ARG TORCHAUDIO_VERSION=2.7.1
ARG WANDB_VERSION=0.21.4
ARG CUROBO_VERSION=v0.7.7

COPY ./lerobot/pyproject.toml /tmp/lerobot/pyproject.toml
COPY ./lerobot/setup.py /tmp/lerobot/setup.py
COPY ./lerobot/README.md /tmp/lerobot/README.md
COPY ./lerobot/LICENSE /tmp/lerobot/LICENSE
COPY ./lerobot/MANIFEST.in /tmp/lerobot/MANIFEST.in
COPY ./lerobot/src /tmp/lerobot/src
COPY ./lerobot-remote/requirements.txt /tmp/lerobot-remote-requirements.txt

RUN git lfs install --system \
 && git clone --depth 1 --branch "${CUROBO_VERSION}" https://github.com/NVlabs/curobo.git /opt/curobo-src \
 && rm -rf /opt/curobo-src/.git

RUN /opt/venv/bin/python -m pip install --no-cache-dir \
      "torch==${TORCH_VERSION}" \
      "torchvision==${TORCHVISION_VERSION}" \
      "torchaudio==${TORCHAUDIO_VERSION}" \
      --index-url "${TORCH_INDEX_URL}" \
 && /opt/venv/bin/python -m pip install --no-cache-dir "/tmp/lerobot[smolvla,libero]" \
 && /opt/venv/bin/python -m pip install --no-cache-dir pin==2.6.20 catkin-pkg lxml numpy==1.24.4 opencv-python==4.7.0.72 scipy h5py psutil streamlit pybind11 typeguard \
 && /opt/venv/bin/python -m pip install --no-cache-dir "empy==3.3.4" lark \
 && /opt/venv/bin/python -m pip install --no-cache-dir "wandb==${WANDB_VERSION}" \
 && /opt/venv/bin/python -m pip install --no-cache-dir -r /tmp/lerobot-remote-requirements.txt \
 && rm -f /opt/venv/bin/cmake /opt/venv/bin/ctest /opt/venv/bin/cpack \
 && ln -sf /usr/bin/cmake /opt/venv/bin/cmake \
 && ln -sf /usr/bin/ctest /opt/venv/bin/ctest \
 && ln -sf /usr/bin/cpack /opt/venv/bin/cpack \
 && cp /opt/venv/lib/python3.10/site-packages/robosuite/macros.py /opt/venv/lib/python3.10/site-packages/robosuite/macros_private.py

COPY ./docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
