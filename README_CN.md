# nav-robot-agent

[English](README.md) · [文档索引](docs/README.md) · [方案总览](docs/approach.md) · [架构](docs/architecture.md)

基于 **Codex Agent + MCP + 视觉语言模型** 的室内导航实验工程。Agent 按用户意图选择 Skill，通过 MCP 调用观测、动作、建图与规划能力，在 Matterport3D / VLN-CE 仿真中完成语言导航、自主建图，以及有图 / 无图找物。

> [!TIP]
> **最新全向相机分支结果（`omni-1214` 分支）**  
> 如需使用我们的 **4×90° 全向相机**版本，请切换到 [`omni-1214`](https://github.com/leilegelei1/nav-rua/tree/omni-1214) 分支（`git checkout omni-1214`）。
>
> 在 **OpenNav-100**（`data/opennav_r2r_ce_100.json`，100 局）上使用 **`deepseek-v4.1-flash-1214`** 达到的指标：
>
> | 模型 | 局数 | SR | OSR | SPL | NE |
> | --- | :---: | :---: | :---: | :---: | :---: |
> | `deepseek-v4.1-flash-1214` | 100 | **77.0%** (77/100) | **83.0%** (83/100) | **58.21%** | **2.20 m** |

## 方案一览

决策、能力封装、仿真传感分层：

<p align="center">
  <img src="assets/fig1_architecture.png" alt="系统架构" width="100%" />
</p>

| 用户意图 | Skill | 做法 |
| --- | --- | --- |
| 按自然语言到达位置 | `vln-instruction-nav` | 先写 Plan，再按子目标做 RGB grounding 与图像点导航，失败后局部脱困，到达后 STOP |
| 构建或复用场景地图 | `autonomous-mapping` | Agent 只启动后台探索并轮询；几何保存完成即可结束 |
| 已有地图找物 | `object-goal-mapped` | 关键帧 POI 检索 → RGB grounding → 3D 反投影 → 规划跟随 |
| 没有地图找物 | `object-goal-unmapped` | 在线建图，每个 frontier 停下环视，VLM 看到目标后再接近 |

系统提示只做身份与意图路由。具体流程放在 Skill 里，避免每次请求塞入完整 VLN / 建图 / 找物步骤。场景键统一使用 `get_episode_info` 返回的 `map_scene_id`。

方案细节见 [方案总览](docs/approach.md)、[架构](docs/architecture.md)、[任务与 Skill 路由](docs/skills_mcp_routing.md)、[建图与找物](docs/mapping_and_object_goal.md)。

## 演示

<table>
  <tr>
    <td align="center" width="50%">
      <p><b>常规 VLN</b></p>
      <img src="assets/vln.gif" alt="常规 VLN" width="100%" />
    </td>
    <td align="center" width="50%">
      <p><b>记忆导航</b></p>
      <img src="assets/vln_2.gif" alt="记忆导航" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <p><b>自主探索</b></p>
      <img src="assets/vln_3.gif" alt="自主探索" width="100%" />
    </td>
    <td align="center" width="50%">
      <p><b>无图 Object Goal</b></p>
      <img src="assets/vln_4.gif" alt="无图 Object Goal" width="100%" />
    </td>
  </tr>
</table>

实验结果可以从 [Google Drive](https://drive.google.com/file/d/1Kwyck9QGqzPmMOsP4Bg-mSm3DOH5zlaK/view?usp=sharing) 找到。

## 数据

Matterport3D 场景不放进仓库。默认位置：

```text
/data/MatterPort3D/
└── mp3d/<scan_id>/<scan_id>.glb
```

`mp3d` 的 GLB 场景从 [清华云盘](https://cloud.tsinghua.edu.cn/f/03e0ca1430a344efa72b/?dl=1) 下载，解压后放到上述目录。场景不在默认位置时，启动实验网页加上 `--scenes-dir /你的路径/MatterPort3D`。目录结构仍需是 `mp3d/<scan_id>/<scan_id>.glb`。

| 文件 | 用途 |
| --- | --- |
| `data/opennav_r2r_ce_100.json` | OpenNav-100，R2R / VLN-CE `val_unseen` 的 100 条语言导航 episode |
| `data/objectnav_mp3d_val_100.json` | 同楼层 ObjectNav 100 条找物 episode |

`scene_id` 形如 `mp3d/<scan_id>/<scan_id>.glb`。地图键使用规范化后的 `map_scene_id`，即 `<scan_id>`。语言导航成功半径取 `goals[0].radius`，缺省 3.0 m。找物成功要求 STOP 后距目标类别实例或其视点不超过 1.0 m。

运行产物：

```text
maps/<map_scene_id>/map_memory.db     场景占据栅格 / GVD / 关键帧

runs/run_<timestamp>/
├── result.json                       指令、成功与否、步数、耗时
├── trajectory.jsonl                  Agent 事件流
└── artifacts/                        工具返回的 RGB / 地图图像
```

`success` 以仿真器在 STOP 后的 `done && success` 为准。字段与批量评测落盘见 [数据格式](docs/data.md)。

## 快速开始

需要两套 Python：**Agent / MCP**（≥ 3.11）与 **VLNCE / Habitat-Sim 0.1.7**（Python 3.6 conda），通过 HTTP 通信。模型服务需兼容 `POST {provider-url}/chat/completions`。不想本机装仿真时，可直接用下文 Docker。

### Agent / MCP

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -e .
# 若镜像缺少新版 setuptools: pip install -e . -i https://pypi.org/simple
```

### VLNCE / Habitat-Sim

创建独立 conda 环境（不要装进上面的 `.venv`）：

```bash
HABITAT_SIM_URL=https://anaconda.org/aihabitat/habitat-sim/0.1.7/download/linux-64/habitat-sim-0.1.7-py3.6_headless_linux_856d4b08c1a2632626bf0d205bf46471a99502b7.tar.bz2

conda create -n vlnce python=3.6 -y
curl -fsSL "$HABITAT_SIM_URL" -o /tmp/habitat-sim.tar.bz2
conda install -n vlnce -y /tmp/habitat-sim.tar.bz2
conda install -n vlnce -y -c aihabitat \
  "habitat-sim-mutex=1.0=headless_nobullet" \
  headless

VLNCE_PY="$(conda info --base)/envs/vlnce/bin/python"
"$VLNCE_PY" -m pip install \
  "dataclasses==0.8" "numpy==1.19.5" "scipy==1.5.4" "Pillow==8.4.0" \
  "numpy-quaternion==2021.8.30.10.33.11" "attrs==22.2.0" "matplotlib==3.3.4" \
  "tqdm==4.64.1" "numba==0.53.1" "GitPython==3.1.18" \
  "imageio==2.15.0" "imageio-ffmpeg==0.5.1"
"$VLNCE_PY" -c "import habitat_sim; print(habitat_sim.__version__)"  # 期望 0.1.7
export VLNCE_PYTHON="$VLNCE_PY"
```

系统库、NVIDIA EGL 配置与完整说明见 [运行说明 · 安装 VLNCE](docs/running.md)。

准备好 Matterport3D 场景。默认 episode 文件是 `data/opennav_r2r_ce_100.json`，可用 `--episodes-json` 覆盖。场景默认从 `/data/MatterPort3D` 读取，其他目录用 `--scenes-dir` 指定。关键帧语义增强由项目内的视觉接口完成，使用与 Agent 相同的模型地址和 Key。

```bash
export NAV_ROBOT_PROVIDER_URL=http://127.0.0.1:30000/v1
export NAV_ROBOT_API_KEY=dummy
export NAV_ROBOT_MODEL=<your-vlm-name>
export VLNCE_PYTHON=/path/to/miniconda3/envs/vlnce/bin/python

./scripts/start_nav_stack.sh
source .nav_stack/env.sh

nav-robot-agent agent-server \
  --model "$NAV_ROBOT_MODEL" \
  --provider-url "$NAV_ROBOT_PROVIDER_URL"
# 场景不在 /data/MatterPort3D 时追加:
#   --scenes-dir /你的路径/MatterPort3D
```

打开 `http://127.0.0.1:8765`，输入 episode ID 并确认，再发送「开始建图」「找到电视」或导航指令。停止：

```bash
./scripts/stop_nav_stack.sh
```

### 纯 MCP 模式与 Coding 模式

默认运行在**纯 MCP 模式**（`NAV_ROBOT_AGENT_MODE=mcp`）：Codex 保持 `lightweight=True`，不注册任何代码执行工具，零额外 token 开销。

需要让 Agent 做多轮写代码/数据分析时，切换到 **Coding 模式**（`NAV_ROBOT_AGENT_MODE=coding`）。此时 Codex 仍不打开宿主机 `shell_tool`，而是由 `mcp_vlnce` 注册三个基于常驻 `bubblewrap`（`bwrap`）Python kernel 的受控工具：`run_python`、`reset_python`、`list_workspace_files`：

```bash
export NAV_ROBOT_AGENT_MODE=coding
# 可选配置：
# export NAV_ROBOT_CODING_WORKSPACE_ROOT="$PWD/.nav_stack/coding_workspaces"
# export NAV_ROBOT_CODING_TIMEOUT_S=30
# export NAV_ROBOT_CODING_MEMORY_MB=1024
# export NAV_ROBOT_CODING_IDLE_TTL_S=600

./scripts/start_nav_stack.sh
source .nav_stack/env.sh
nav-robot-agent agent-server \
  --model "$NAV_ROBOT_MODEL" \
  --provider-url "$NAV_ROBOT_PROVIDER_URL" \
  --agent-mode "$NAV_ROBOT_AGENT_MODE"
```

同一个 `session_id` 内的内存变量与 `/workspace` 文件可跨轮次保留；沙箱使用 `--unshare-all` 与 `--clearenv`，**完全断网且隔离端口**（在沙箱里起 `localhost:8080` 宿主机浏览器无法访问），生成的文件可在宿主机 `.nav_stack/coding_workspaces/<session_id>/` 下直接查看。

### Google Colab

> [!IMPORTANT]
> **我们更推荐使用网页版 Google Colab**（`https://colab.research.google.com`）。VS Code 的 Colab 插件存在 **不能使用上传控件上传文件（`files.upload()`）**、**无法正常显示内嵌网页（以及 `eval_js` 阻塞卡住）** 等问题，会影响使用体验。

仓库提供中英文两个功能一致的 notebook：

| Notebook | 语言 |
| --- | --- |
| [`notebooks/colab_nav_robot_agent.ipynb`](notebooks/colab_nav_robot_agent.ipynb) | 中文 |
| [`notebooks/colab_nav_robot_agent_en.ipynb`](notebooks/colab_nav_robot_agent_en.ipynb) | 英文 |

使用方法：

1. 将对应 notebook 上传到 **网页版 Google Colab**，并将运行时切换为 **GPU**。
2. 按顺序运行各单元格。在 **第 2 节** 中：
   - 网页版可直接上传打包为 `nav_robot_agent.zip` 或 `nav-rua.zip` 的仓库压缩包（也可直接拖到 `/content/`）；
   - 或手动上传工程目录 / `nav_robot_agent.zip` / `nav-rua.zip` 到 Google Drive，设置 `USE_DRIVE = True` 并按需填写 `DRIVE_PROJECT`（在 VS Code 中执行时只能通过这种方式或手动放到 `/content/`）。
3. 在 **第 7 节** 挂载 Google Drive 或将 `SCENES_DIR` 指向包含 `mp3d/<scan_id>/<scan_id>.glb` 的目录。
4. 在 **第 9 节** 填写模型名、OpenAI-compatible `/v1` 地址和 API Key（推荐写入 **Colab 密钥 / Secrets**，名称为 `NAV_ROBOT_API_KEY`，或在运行时输入，不要写进 notebook）。
5. 在 **第 12 节**：使用网页版 Colab 时可将 `USE_COLAB_IFRAME = True` 直接查看内嵌实验页或代理地址；在 VS Code 中保持 `USE_COLAB_IFRAME = False`，跳过 `serve_kernel_port_as_iframe` 和 `eval_js`，直接通过 `cloudflared` 隧道生成临时公网链接打开实验页。
6. 使用完毕后运行 **第 13 节** 查看日志或停止 `cloudflared`、`agent`、`mcp` 和 `vlnce`。

更多说明见 [Colab 运行](docs/colab.md)。

### Docker

> [!IMPORTANT]
> 宿主机必须安装 **Docker + NVIDIA 驱动 + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)**。  
> **只有驱动不够**——`--gpus all` 依赖 Container Toolkit，否则容器拿不到 GPU。

先确认 GPU 能进容器：

```bash
docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
```

```bash
docker build -f docker/Dockerfile -t nav-robot-agent:dev .
```

启动前把命令里的 `$名称$` 换成实际值。同名容器已存在时，先执行 `docker rm -f $CONTAINER_NAME$`。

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

模型跑在宿主机时，地址使用 `host.docker.internal`，例如 `http://host.docker.internal:30000/v1`。外部模型服务直接写它的 URL。`NAV_ROBOT_MODEL` 和 `NAV_ROBOT_PROVIDER_URL` 都设置后，`stack` 会同时启动 VLNCE、MCP 和实验网页。打开 `http://127.0.0.1:$LAB_UI_PORT$`。也可以 `docker compose -f docker/compose.yaml up --build`。

```bash
python -m pytest -q
```

单元测试不需要 GPU 或 Habitat-Sim。安装、端口、环境变量和 Docker 细节见 [运行说明](docs/running.md)。

## 文档

| 文档 | 内容 |
| --- | --- |
| [方案总览](docs/approach.md) | 四类任务怎么做、分层职责、成功判定 |
| [总体架构](docs/architecture.md) | 组件关系、VLN 时序、模型网关、端口 |
| [任务与 Skill 路由](docs/skills_mcp_routing.md) | 系统提示、Skill、MCP 能力边界 |
| [建图与找物](docs/mapping_and_object_goal.md) | 地图表示、探索、路径跟随、有图 / 无图找物 |
| [运行说明](docs/running.md) | 安装、启动、环境变量、Docker |
| [Colab 运行](docs/colab.md) | 在 Google Colab 上安装并启动实验 |
| [数据格式](docs/data.md) | 目录、episode、地图库、运行记录 |
