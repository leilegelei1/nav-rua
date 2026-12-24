# 在 Colab 中运行

这份说明按当前工程依赖整理，方便在 Google Colab 上安装并启动实验。仓库里的启动脚本默认面向本机 Linux 和 Docker，Colab 需要单独准备两套 Python 环境。下面步骤尚未在 Colab 上实际跑通，第一次使用时以单元格输出为准。

可执行步骤在 [`notebooks/colab_nav_robot_agent.ipynb`](../notebooks/colab_nav_robot_agent.ipynb)。把该 notebook 上传到 Colab 后，按顺序运行即可。

## 运行前准备

| 项目 | 要求 |
| --- | --- |
| 运行时 | GPU。当前默认环境是 Ubuntu 24.04、Python 3.13。Agent 环境单独使用 Python 3.12 |
| 代码 | 远程仓库 `https://github.com/leilegelei1/nav-rua.git` 目前不能匿名克隆。把本仓库打成 zip 上传，或放到 Google Drive |
| 场景 | Matterport3D GLB，目录形如 `mp3d/<scan_id>/<scan_id>.glb` |
| 模型 | 支持图像和工具调用的 OpenAI 兼容接口，地址包含 `/v1` |
| 磁盘 | 建议预留数 GB。默认评测用到 11 个场景，不必准备全部 Matterport3D |

默认评测场景：

```text
2azQ1b91cZZ
8194nk5LbLH
EU6Fwq7SyZv
QUCTc6BB5sX
TbHJrupSAjP
X7HyMhZNoso
Z6MFQCViBuw
oLBMNvg9in8
pLe4wQe7qrG
x8F5xyUWy9e
zsNo4HB9uLZ
```

OpenNav-100 使用其中 10 个场景，不含 `pLe4wQe7qrG`。ObjectNav-100 使用全部 11 个。场景可从 [清华云盘](https://cloud.tsinghua.edu.cn/f/03e0ca1430a344efa72b/?dl=1) 获取。只验证单条 episode 时，准备该 episode 对应的一个 GLB 即可。

建议把场景放到 Google Drive，例如：

```text
/content/drive/MyDrive/nav-robot-agent/MatterPort3D/mp3d/<scan_id>/<scan_id>.glb
```

Colab 会话结束后，本地磁盘上的环境和结果会丢失。`maps/` 和 `runs/` 也可以改到 Drive。

## 为什么不用 Docker

镜像需要 NVIDIA Container Toolkit，并且会安装 Habitat-Sim 0.1.7。Colab 本身已是容器环境，按 Docker 方式启动通常不可用。notebook 按 `docker/Dockerfile` 的环境拆分，直接在运行时里安装：

| 进程 | 环境 |
| --- | --- |
| Agent、MCP、地图算法 | `/content/miniconda3/envs/agent`，Python 3.12 |
| VLNCE / Habitat-Sim 0.1.7 无头渲染 | `/content/miniconda3/envs/vlnce`，Python 3.6 |

两套进程仍通过 HTTP 通信。

## 安装顺序

1. 选择 GPU 运行时，运行 `nvidia-smi`，确认已经分配到 GPU。
2. 上传工程 zip，或从 Drive 复制到 `/content/nav-robot-agent`。
3. 安装 EGL 和图形库：`libegl1`、`libgl1`、`libglvnd0`、`libglib2.0-0`、`libgomp1`。
4. 安装 Miniconda 到 `/content/miniconda3`。版本与 Dockerfile 一致，使用 `Miniconda3-py39_25.9.1-3`。
5. 创建 Python 3.12 的 `agent` 环境，安装本项目，以及 `pytest`、`opencv-python-headless`、`PyYAML`、`openai`。
6. 创建 Python 3.6 的 `vlnce` 环境，安装 Habitat-Sim 0.1.7 headless，以及 Dockerfile 中的仿真依赖。
7. 写入 NVIDIA EGL 配置，让 Habitat-Sim 使用 `libEGL_nvidia.so.0`。Colab 上该库常见路径是 `/usr/lib64-nvidia/libEGL_nvidia.so.0`。
8. 把场景目录链接到 `/data/MatterPort3D`，并检查所需 GLB 是否存在。
9. 用 Agent 环境运行 `python -m pytest -q`。单元测试不需要 GPU，也不需要 Habitat-Sim。

Habitat-Sim 安装地址与 Dockerfile 相同：

```text
https://anaconda.org/aihabitat/habitat-sim/0.1.7/download/linux-64/habitat-sim-0.1.7-py3.6_headless_linux_856d4b08c1a2632626bf0d205bf46471a99502b7.tar.bz2
```

如果 Python 3.12 的依赖在当前运行时安装失败，可以在命令面板执行 “Change runtime version”，改到 2026.07。该版本是 Ubuntu 22.04、Python 3.12。这个选择不会带到下一次新会话。

## 启动实验

启动前设置：

```bash
export VLNCE_PYTHON=/content/miniconda3/envs/vlnce/bin/python
export AGENT_PYTHON=/content/miniconda3/envs/agent/bin/python
export NAV_ROBOT_PROVIDER_URL=https://api.deepseek.com/v1
export NAV_ROBOT_API_KEY=<你的模型服务 key>
export NAV_ROBOT_MODEL=<模型名>
export NAV_ROBOT_ENABLE_VLM_MEMORY=0
export NAV_ROBOT_MAP_ROOT=/content/nav-robot-agent/maps
```

`scripts/start_nav_stack.sh` 默认查找 `/home/lenovo/miniconda3/envs/vlnce/bin/python`，在 Colab 上必须改用上面的解释器路径。notebook 直接启动两个进程，不依赖这个默认路径。

VLNCE 需要带上仓库根目录的 `PYTHONPATH`，并设置 EGL 环境变量：

```bash
export PYTHONPATH=/content/nav-robot-agent
export __EGL_VENDOR_LIBRARY_FILENAMES=/content/nav-robot-agent/.nav_stack/10_nvidia.json
"$VLNCE_PYTHON" scripts/ensure_navmesh.py --episodes-json data/opennav_r2r_ce_100.json --scenes-dir /data/MatterPort3D
"$VLNCE_PYTHON" -m vlnce.server --host 127.0.0.1 --port 18765
```

健康检查地址是 `http://127.0.0.1:18765/health`。

MCP 使用 Agent 环境：

```bash
export PYTHONPATH=/content/nav-robot-agent/mcps:/content/nav-robot-agent
"$AGENT_PYTHON" -m mcp_vlnce \
  --transport streamable-http \
  --host 127.0.0.1 \
  --port 8767 \
  --vlnce-url http://127.0.0.1:18765 \
  --map-root "$NAV_ROBOT_MAP_ROOT" \
  --debug-host 127.0.0.1 \
  --debug-port 8768 \
  --no-enable-vlm-memory
```

实验页需要监听 `0.0.0.0`，否则 Colab 的端口转发访问不到：

```bash
"$AGENT_PYTHON" -m nav_robot_agent agent-server \
  --host 0.0.0.0 \
  --port 8765 \
  --model "$NAV_ROBOT_MODEL" \
  --provider-url "$NAV_ROBOT_PROVIDER_URL" \
  --api-key "$NAV_ROBOT_API_KEY" \
  --scenes-dir /data/MatterPort3D \
  --episodes-json /content/nav-robot-agent/data/opennav_r2r_ce_100.json
```

`http://127.0.0.1:8765` 只在 Colab 虚拟机内部有效，本机浏览器直接打开这个地址访问不到实验页。

notebook 第 12 节会先把实验页嵌到输出区。如果 Colab 端口代理报 `TypeError: Failed to fetch`，会再启动一条临时隧道，并打印 `https://....trycloudflare.com` 地址。打开该地址后输入 episode ID 并确认，再发送“开始建图”“找到电视”或导航指令。OpenNav-100 的第一条 episode ID 是 `7`，对应场景 `x8F5xyUWy9e`。

临时地址在隧道停止后失效。拿到这个地址的人都可以访问当前实验页，用完后重新运行停止单元格，并结束隧道进程。

模型 key 不要写进 notebook 文件。可以在运行时输入，或放到 Colab 密钥里，名称使用 `NAV_ROBOT_API_KEY`。

## 关键帧语义增强

关键帧语义增强由项目内的视觉客户端完成，使用与 Agent 相同的模型地址和 Key。模型需要支持图像输入。关闭增强时设置 `NAV_ROBOT_ENABLE_VLM_MEMORY=0`。语言导航和几何建图仍可进行。有图找物依赖关键帧 POI，关闭增强后检索能力会下降。

## 建议先做的检查

在调用模型之前，先确认仿真可用：

1. `nvidia-smi` 能看到 GPU。
2. `vlnce` 环境可以 `import habitat_sim`，版本为 `0.1.7`。
3. `/health` 返回成功。
4. 对一条 episode 执行 reset，并能保存返回的 RGB 图像。

如果出现 `unable to find CUDA device 0`，先检查 EGL 配置是否指向 NVIDIA 的 `libEGL_nvidia.so.0`，并确认当前运行时确实分配了 GPU。

## 使用限制

- 免费档会话有空闲断开和时长限制。一次导航会多次调用模型，批量评测更容易超时。
- 模型走外部接口。在 Colab 本地再启动视觉模型，会和 Habitat-Sim 争用同一块 GPU。
- 会话断开后需要重新安装环境。场景、地图和运行记录放到 Drive 后可以复用。
- 这套步骤按当前代码编写，还没有在 Colab 运行时里验证过 Habitat-Sim 0.1.7 的安装和 EGL 渲染。
