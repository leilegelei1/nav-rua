# syntax=docker/dockerfile:1
# nav-robot-agent runtime:
#   - agent / MCP / mapping: Python 3.12
#   - VLN-CE / Habitat-Sim 0.1.7: Python 3.6 headless
#
# Build from the repository root:
#   docker build -f docker/Dockerfile -t nav-robot-agent:dev .
#
# Run (GPU + Matterport3D mounted at the default dataset path):
#   docker run --gpus all \
#     -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
#     -v /data/MatterPort3D:/data/MatterPort3D:ro \
#     -v "$PWD/maps:/opt/nav-robot-agent/maps" \
#     -v "$PWD/runs:/opt/nav-robot-agent/runs" \
#     -p 8765:8765 -p 8767:8767 -p 8768:8768 -p 18765:18765 \
#     -it nav-robot-agent:dev
#
# Start sim + MCP, and the lab UI when model env vars are set:
#   docker run --gpus all ... nav-robot-agent:dev stack

FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG MINICONDA_URL=https://repo.anaconda.com/miniconda/Miniconda3-py39_25.9.1-3-Linux-x86_64.sh
ARG HABITAT_SIM_URL=https://anaconda.org/aihabitat/habitat-sim/0.1.7/download/linux-64/habitat-sim-0.1.7-py3.6_headless_linux_856d4b08c1a2632626bf0d205bf46471a99502b7.tar.bz2

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    CONDA_DIR=/opt/conda \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
    NAV_ROBOT_ROOT=/opt/nav-robot-agent \
    VLNCE_PYTHON=/opt/conda/envs/vlnce/bin/python \
    AGENT_PYTHON=/opt/conda/envs/agent/bin/python \
    VLNCE_HOST=0.0.0.0 \
    VLNCE_PORT=18765 \
    NAV_ROBOT_MCP_HOST=0.0.0.0 \
    NAV_ROBOT_MCP_PORT=8767 \
    NAV_ROBOT_MAP_DEBUG_HOST=0.0.0.0 \
    NAV_ROBOT_MAP_DEBUG_PORT=8768 \
    NAV_ROBOT_MAP_ROOT=/opt/nav-robot-agent/maps \
    VLNCE_SERVER_URL=http://127.0.0.1:18765 \
    PATH=/opt/conda/envs/agent/bin:/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update && apt-get install -y --no-install-recommends \
        bash \
        bzip2 \
        ca-certificates \
        curl \
        git \
        libegl1 \
        libgl1 \
        libglvnd0 \
        libglx0 \
        libopengl0 \
        libgles2 \
        libglib2.0-0 \
        libgomp1 \
        libsm6 \
        libx11-6 \
        libxext6 \
        libxrender1 \
        libxi6 \
        libxrandr2 \
        libxinerama1 \
        libxcursor1 \
        libxfixes3 \
        libxau6 \
        libxdmcp6 \
        libxcb1 \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL "$MINICONDA_URL" -o /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p "$CONDA_DIR" \
    && rm -f /tmp/miniconda.sh \
    && conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
    && conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r \
    && conda clean -afy

# VLN-CE process: Python 3.6 + Habitat-Sim 0.1.7 headless (EGL).
RUN conda create -n vlnce python=3.6 -y \
    && curl -fsSL "$HABITAT_SIM_URL" -o /tmp/habitat-sim.tar.bz2 \
    && conda install -n vlnce -y /tmp/habitat-sim.tar.bz2 \
    && conda install -n vlnce -y -c aihabitat \
        "habitat-sim-mutex=1.0=headless_nobullet" \
        headless \
    && /opt/conda/envs/vlnce/bin/python -m pip install \
        "dataclasses==0.8" \
        "numpy==1.19.5" \
        "scipy==1.5.4" \
        "Pillow==8.4.0" \
        "numpy-quaternion==2021.8.30.10.33.11" \
        "attrs==22.2.0" \
        "matplotlib==3.3.4" \
        "tqdm==4.64.1" \
        "numba==0.53.1" \
        "GitPython==3.1.18" \
        "imageio==2.15.0" \
        "imageio-ffmpeg==0.5.1" \
    && rm -f /tmp/habitat-sim.tar.bz2 \
    && conda clean -afy \
    && /opt/conda/envs/vlnce/bin/python -c "import dataclasses, habitat_sim, numpy, scipy, PIL, quaternion; print('habitat-sim', habitat_sim.__version__)"

# Agent / MCP / map process: Python >= 3.11.
RUN conda create -n agent python=3.12 -y \
    && conda clean -afy

WORKDIR /opt/nav-robot-agent

COPY pyproject.toml README.md ./

# Keep the mirror after apt/conda layers so those cached steps stay reusable.
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple

# Dependency install stays cached when only source files change.
# The pip cache mount keeps large wheels such as openai-codex-cli-bin across rebuilds.
RUN --mount=type=cache,target=/root/.cache/pip \
    /opt/conda/envs/agent/bin/python -m pip install \
        -i "${PIP_INDEX_URL}" \
        --upgrade pip setuptools wheel \
    && /opt/conda/envs/agent/bin/python -c "import pathlib, tomllib; print('\n'.join(tomllib.loads(pathlib.Path('pyproject.toml').read_text())['project']['dependencies']))" > /tmp/requirements.txt \
    && PIP_NO_CACHE_DIR=0 /opt/conda/envs/agent/bin/python -m pip install \
        -i "${PIP_INDEX_URL}" \
        -r /tmp/requirements.txt \
        pytest \
        opencv-python-headless \
        PyYAML \
        openai \
    && rm -f /tmp/requirements.txt

COPY nav_robot_agent ./nav_robot_agent
COPY mcps ./mcps
COPY vlnce ./vlnce
COPY tools ./tools
COPY scripts ./scripts
COPY data ./data
COPY tests ./tests
COPY docker/entrypoint.sh /usr/local/bin/nav-robot-entrypoint

RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_NO_CACHE_DIR=0 /opt/conda/envs/agent/bin/python -m pip install \
        -i "${PIP_INDEX_URL}" \
        -e . --no-deps \
    && chmod +x /usr/local/bin/nav-robot-entrypoint scripts/*.sh \
    && mkdir -p maps runs .nav_stack/logs vlnce_dumps \
    && /opt/conda/envs/agent/bin/python -c "import nav_robot_agent, mcp_vlnce, tools.map, openai_codex, fastapi, mcp; print('agent env ok')" \
    && /opt/conda/envs/agent/bin/python -m pytest -q

# GLVND must load NVIDIA EGL, otherwise Habitat-Sim cannot bind CUDA device 0.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d \
    && printf '%s\n' \
        '{' \
        '    "file_format_version" : "1.0.0",' \
        '    "ICD" : {' \
        '        "library_path" : "libEGL_nvidia.so.0"' \
        '    }' \
        '}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

ENV __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json

# Match the usual host uid so mounted maps/runs stay writable.
RUN if getent passwd ubuntu >/dev/null; then userdel -r ubuntu || true; fi \
    && if getent passwd 1000 >/dev/null; then userdel -r "$(getent passwd 1000 | cut -d: -f1)" || true; fi \
    && useradd -m -u 1000 -s /bin/bash nav \
    && chown -R nav:nav /opt/nav-robot-agent

USER nav

EXPOSE 8765 8767 8768 18765

ENTRYPOINT ["nav-robot-entrypoint"]
CMD ["bash"]
