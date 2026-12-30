# 运行说明

本文说明如何安装并启动实验。任务如何执行见 [方案总览](approach.md) 与 [架构](architecture.md)。

## 环境要求

| 组件 | 环境 |
| --- | --- |
| Agent、MCP、地图算法 | Python ≥ 3.11 |
| VLNCE / Habitat-Sim 仿真 | 独立 conda 环境：Python 3.6 + Habitat-Sim 0.1.7 headless |
| 模型 | 支持视觉与工具调用的 OpenAI-compatible 服务 |

VLNCE 仿真和 Agent 使用不同 Python 进程，通过 HTTP 解耦。不要把 Habitat-Sim 装进 Agent 的 venv。

### 1. 安装 Agent / MCP 环境

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -e .
```

若镜像里没有足够新的 `setuptools`，可临时改用官方源：`pip install -e . -i https://pypi.org/simple`。

### 2. 安装 VLNCE / Habitat-Sim 环境

仿真必须用 Python 3.6 的 conda 环境，版本与 Docker 镜像一致：Habitat-Sim **0.1.7** headless。以下步骤假设已安装 Miniconda / Anaconda，且当前是 Linux + NVIDIA GPU。

先装无头渲染相关系统库（Ubuntu / Debian）：

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  libegl1 libgl1 libglvnd0 libglx0 libopengl0 libgles2 \
  libglib2.0-0 libgomp1 libsm6 libx11-6 libxext6 libxrender1
```

创建环境并安装 Habitat-Sim：

```bash
HABITAT_SIM_URL=https://anaconda.org/aihabitat/habitat-sim/0.1.7/download/linux-64/habitat-sim-0.1.7-py3.6_headless_linux_856d4b08c1a2632626bf0d205bf46471a99502b7.tar.bz2

conda create -n vlnce python=3.6 -y
curl -fsSL "$HABITAT_SIM_URL" -o /tmp/habitat-sim.tar.bz2
conda install -n vlnce -y /tmp/habitat-sim.tar.bz2
conda install -n vlnce -y -c aihabitat \
  "habitat-sim-mutex=1.0=headless_nobullet" \
  headless
rm -f /tmp/habitat-sim.tar.bz2
```

再装仿真进程依赖的 pip 包（版本与 `docker/Dockerfile` 对齐）：

```bash
VLNCE_PY="$(conda info --base)/envs/vlnce/bin/python"
"$VLNCE_PY" -m pip install \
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
  "imageio-ffmpeg==0.5.1"
```

验证：

```bash
export VLNCE_PYTHON="$(conda info --base)/envs/vlnce/bin/python"
"$VLNCE_PYTHON" -c "import habitat_sim, numpy, scipy, PIL, quaternion; print(habitat_sim.__version__)"
# 期望输出: 0.1.7
```

无头 GPU 渲染需要 NVIDIA EGL。写入 GLVND 配置（与 Docker 相同）：

```bash
sudo mkdir -p /usr/share/glvnd/egl_vendor.d
sudo tee /usr/share/glvnd/egl_vendor.d/10_nvidia.json >/dev/null <<'EOF'
{
    "file_format_version" : "1.0.0",
    "ICD" : {
        "library_path" : "libEGL_nvidia.so.0"
    }
}
EOF
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
```

启动脚本默认查找 `/home/lenovo/miniconda3/envs/vlnce/bin/python`。本机路径不同时，每次启动前导出：

```bash
export VLNCE_PYTHON="$(conda info --base)/envs/vlnce/bin/python"
```

不想本机装仿真环境时，直接用 Docker；镜像已内置 `/opt/conda/envs/vlnce`。Colab 步骤见 [Colab 运行](colab.md)。

准备 Matterport3D 场景。默认目录是 `/data/MatterPort3D`（结构为 `mp3d/<scan_id>/<scan_id>.glb`）。默认 episode 文件是 `data/opennav_r2r_ce_100.json`，可用 `--episodes-json` 覆盖。场景目录用 `--scenes-dir` 覆盖。关键帧语义增强调用与 Agent 相同的 OpenAI-compatible 视觉接口，写入 `content`、`room` 和 `key_pois`。

## 启动导航实验

### 1. 启动模型服务

服务需兼容 `POST {provider-url}/chat/completions`，base URL 包含 `/v1`。例如已有本地服务：

```bash
export NAV_ROBOT_PROVIDER_URL=http://127.0.0.1:30000/v1
export NAV_ROBOT_API_KEY=dummy
export NAV_ROBOT_MODEL=<your-vlm-name>
```

### 2. 启动 VLNCE 与 MCP

```bash
export VLNCE_PYTHON="$(conda info --base)/envs/vlnce/bin/python"
./scripts/start_nav_stack.sh
source .nav_stack/env.sh
```

默认地址：

- VLNCE：`http://127.0.0.1:18765`
- MCP：`http://127.0.0.1:8767/mcp`
- 地图调试：`http://127.0.0.1:8768`

`start_nav_stack.sh` 与 `vlnce.server` 启动前会自动检查 `.glb` 是否已有同名 `.navmesh`，缺失时调用 `scripts/ensure_navmesh.py` 提取（若场景目录只读，如 Docker `:ro` 挂载，则回退保存到 `VLNCE_NAVMESH_CACHE_DIR`，默认 `.nav_stack/navmeshes`）。`/reset` 加载任意场景时也会兜底检查。手动提前检查/提取：

```bash
"$VLNCE_PYTHON" scripts/ensure_navmesh.py --episodes-json data/opennav_r2r_ce_100.json --scenes-dir /data/MatterPort3D
```

日志在 `.nav_stack/logs/`。

### 3. 启动实验网页

```bash
nav-robot-agent agent-server \
  --model "$NAV_ROBOT_MODEL" \
  --provider-url "$NAV_ROBOT_PROVIDER_URL"
# 场景不在 /data/MatterPort3D 时追加:
#   --scenes-dir /你的路径/MatterPort3D
# episode 文件不是默认的 data/opennav_r2r_ce_100.json 时追加:
#   --episodes-json /你的路径/episodes.json
```

打开 `http://127.0.0.1:8765`，输入 episode ID 并确认，再发送“开始建图”“找到电视”或导航指令。停止仿真与 MCP：

```bash
./scripts/stop_nav_stack.sh
```

成功以仿真器的 `done && success` 为准，而不是 Agent 是否生成了回答。

## 常用环境变量

| 变量 | 含义 |
| --- | --- |
| `NAV_ROBOT_PROVIDER_URL` | OpenAI-compatible 模型 base URL |
| `NAV_ROBOT_API_KEY` | 模型 API Key |
| `NAV_ROBOT_MAP_ROOT` | 地图根目录，默认 `maps` |
| `VLNCE_SERVER_URL` | VLNCE HTTP 地址 |
| `VLNCE_PYTHON` | 可运行 Habitat-Sim 的 Python |
| `AGENT_PYTHON` | 启动 MCP 的 Python ≥ 3.11 解释器 |
| `NAV_ROBOT_TOOL_CALL_FORMAT` | `auto` / `openai` / `qwen_xml` |
| `NAV_ROBOT_AGENT_MODE` | `mcp`（纯 MCP，默认）/ `coding`（启用常驻 `bwrap` Python MCP 工具） |
| `NAV_ROBOT_CODING_WORKSPACE_ROOT` | Coding 模式沙箱 `/workspace` 宿主机根目录，默认 `.nav_stack/coding_workspaces` |
| `NAV_ROBOT_CODING_TIMEOUT_S` | Coding 模式单次 `run_python` 默认超时（秒），默认 `30` |
| `NAV_ROBOT_CODING_MEMORY_MB` | Coding 模式沙箱内存上限（`RLIMIT_AS`，MB），默认 `1024` |
| `NAV_ROBOT_CODING_IDLE_TTL_S` | Coding 模式常驻 kernel 空闲回收时间（秒），默认 `600` |
| `VLNCE_DUMP_ROOT` | 仿真 dump 目录，默认 `vlnce_dumps` |

> 说明：Coding 模式使用 `bwrap --unshare-all --clearenv` 隔离网络和环境变量，沙箱内启动的 HTTP 服务（如 `localhost:8080`）无法从宿主机浏览器直接访问；生成的文件位于 `.nav_stack/coding_workspaces/<session_id>/`。若在 Docker 内使用 Coding 模式，容器默认可能禁止嵌套 user namespace。

地图位于 `maps/<map_scene_id>/map_memory.db`。每次运行写入 `runs/run_*/result.json` 和 `trajectory.jsonl`。

## Docker

镜像会直接装好本项目需要的两套 Python 环境，仿真和 Agent 仍是两个进程，通过 HTTP 通信。

| 内容 | 镜像内环境 |
| --- | --- |
| Agent、MCP、地图算法 | `/opt/conda/envs/agent`，Python 3.12 |
| VLNCE / Habitat-Sim 0.1.7 无头渲染 | `/opt/conda/envs/vlnce`，Python 3.6 |
| 工作目录 | `/opt/nav-robot-agent` |

需要本机已安装：

| 依赖 | 用途 |
| --- | --- |
| Docker | 构建与运行镜像 |
| NVIDIA 驱动 | 宿主机 GPU |
| [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) | 让容器使用 `--gpus all`；**只有驱动不够** |
| Matterport3D 场景目录 | 挂载进容器；场景与 episode 不打进镜像 |

当前用户需能访问 Docker。安装 Toolkit 后先确认 GPU 能进容器：

```bash
docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
```

### 构建

在仓库根目录执行：

```bash
docker build -f docker/Dockerfile -t nav-robot-agent:dev .
```

构建过程会安装 Habitat-Sim、项目依赖，并运行单元测试。pip 默认使用阿里云镜像 `https://mirrors.aliyun.com/pypi/simple`，包文件也从该镜像下载。依赖安装与源码拷贝分层；pip 下载缓存在 BuildKit cache 中，`openai-codex-cli-bin` 这类大包在后续构建里会复用，不必每次重新下载。需要改用其他源时传入 `--build-arg PIP_INDEX_URL=...`。

### 启动实验

先准备模型服务。启动前把命令里的 `$名称$` 换成实际值。容器访问宿主机上的模型时，地址使用 `host.docker.internal`，不要写容器内的 `127.0.0.1`。外部模型服务直接写它的 URL。同名容器已存在时，先执行 `docker rm -f $CONTAINER_NAME$`。

```bash
docker run --gpus all \
  --add-host=host.docker.internal:host-gateway \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
  -e NAV_ROBOT_MODEL=$NAV_ROBOT_MODEL$ \
  -e NAV_ROBOT_PROVIDER_URL=$NAV_ROBOT_PROVIDER_URL$ \
  -e NAV_ROBOT_API_KEY=$NAV_ROBOT_API_KEY$ \
  -v $MATTERPORT3D_DIR$:/data/MatterPort3D:ro \
  -v $ROBOT_MEMORY_DIR$:/data/codes/robot_memory:ro \
  -v $MAPS_DIR$:/opt/nav-robot-agent/maps \
  -v $RUNS_DIR$:/opt/nav-robot-agent/runs \
  -p $LAB_UI_PORT$:8765 \
  -p $MCP_PORT$:8767 \
  -p $MAP_DEBUG_PORT$:8768 \
  -p $VLNCE_PORT$:18765 \
  --name $CONTAINER_NAME$ \
  $IMAGE_NAME$ stack
```

| 占位符 | 含义 | 示例 |
| --- | --- | --- |
| `$NAV_ROBOT_MODEL$` | 模型名，必须填写，否则实验网页不会启动 | `deepseek-flash` |
| `$NAV_ROBOT_PROVIDER_URL$` | OpenAI-compatible 模型地址，需包含 `/v1` | `https://api.deepseek.com/v1` |
| `$NAV_ROBOT_API_KEY$` | 模型 API Key | 你的模型服务 key |
| `$MATTERPORT3D_DIR$` | Matterport3D 场景目录 | `/data/MatterPort3D` |
| `$ROBOT_MEMORY_DIR$` | 可选挂载目录，当前语义增强不再读取 | `/data/codes/robot_memory` |
| `$MAPS_DIR$` | 地图输出目录 | `"$PWD/maps"` |
| `$RUNS_DIR$` | 运行记录目录 | `"$PWD/runs"` |
| `$LAB_UI_PORT$` | 实验网页宿主机端口 | `8765` |
| `$MCP_PORT$` | MCP 宿主机端口 | `8767` |
| `$MAP_DEBUG_PORT$` | 地图调试页宿主机端口 | `8768` |
| `$VLNCE_PORT$` | VLNCE 宿主机端口 | `18765` |
| `$CONTAINER_NAME$` | 容器名 | `nav-robot-agent` |
| `$IMAGE_NAME$` | 镜像名 | `nav-robot-agent:dev` |

`stack` 会启动 VLNCE 和 MCP。同时设置了 `NAV_ROBOT_MODEL` 与 `NAV_ROBOT_PROVIDER_URL` 时，还会启动实验网页。打开 `http://127.0.0.1:$LAB_UI_PORT$`，输入 episode ID 并确认，再发送“开始建图”“找到电视”或导航指令。

也可以：

```bash
docker compose -f docker/compose.yaml up --build
```

Compose 默认读取 `NAV_ROBOT_MODEL`、`NAV_ROBOT_PROVIDER_URL`、`NAV_ROBOT_API_KEY`。数据集路径可用 `MATTERPORT3D_DIR` 覆盖。

### 进入容器

只准备环境、稍后手动启动时：

```bash
docker run --gpus all -it \
  --add-host=host.docker.internal:host-gateway \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
  -v /data/MatterPort3D:/data/MatterPort3D:ro \
  -v /data/codes/robot_memory:/data/codes/robot_memory:ro \
  -v "$PWD/maps:/opt/nav-robot-agent/maps" \
  -v "$PWD/runs:/opt/nav-robot-agent/runs" \
  -p 8765:8765 -p 8767:8767 -p 8768:8768 -p 18765:18765 \
  --name nav-robot-agent \
  nav-robot-agent:dev
```

进入后：

```bash
./scripts/start_nav_stack.sh
nav-robot-agent agent-server \
  --host 0.0.0.0 \
  --model "$NAV_ROBOT_MODEL" \
  --provider-url "$NAV_ROBOT_PROVIDER_URL"
```

已在运行的容器可以再开一个终端：

```bash
docker exec -it nav-robot-agent bash
```

容器内测试：

```bash
python -m pytest -q
```

### 挂载与端口

| 宿主机 | 容器内 | 用途 |
| --- | --- | --- |
| `/data/MatterPort3D` | `/data/MatterPort3D` | 场景数据，只读 |
| `/data/codes/robot_memory` | `/data/codes/robot_memory` | 可选挂载，当前语义增强不再读取 |
| `./maps` | `/opt/nav-robot-agent/maps` | 场景地图 |
| `./runs` | `/opt/nav-robot-agent/runs` | 运行记录 |
| `8765` | `8765` | 实验网页 |
| `8767` | `8767` | MCP |
| `8768` | `8768` | 地图调试 |
| `18765` | `18765` | VLNCE HTTP |

停止并删除容器：

```bash
docker stop nav-robot-agent
docker rm nav-robot-agent
```

Compose 启动时用 `docker compose -f docker/compose.yaml down`。

## 测试

```bash
python -m pytest -q
```

单元测试不需要 GPU 或 Habitat-Sim；真实仿真与模型链路需要上述外部服务。
