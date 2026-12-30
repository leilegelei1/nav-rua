# nav-robot-agent

[中文](README_CN.md) · [Docs](docs/README.md) · [Approach](docs/approach.md) · [Architecture](docs/architecture.md)

An indoor navigation research stack built on a **Codex Agent**, **MCP**, and **vision-language models**. The agent selects a skill from user intent, then calls observation, action, mapping, and planning tools through MCP. The Habitat-Sim / VLN-CE simulator supports language-guided navigation, autonomous mapping, and object search with or without a saved scene map.

> [!NOTE]
> **Omnidirectional Camera Branch (`omni-1214`)**  
> This branch uses an **omnidirectional (4×90° panoramic) camera** observation setup (`view_index` 0=front, 1=right, 2=back, 3=left) with lightweight ordered checklist prompting.
>
> Benchmark on **OpenNav-100** (`data/opennav_r2r_ce_100.json`, 100 episodes) with **`deepseek-v4.1-flash-1214`**:
>
> | Model | Episodes | SR | OSR | SPL | NE |
> | --- | :---: | :---: | :---: | :---: | :---: |
> | `deepseek-v4.1-flash-1214` | 100 | **77.0%** (77/100) | **83.0%** (83/100) | **58.21%** | **2.20 m** |

## Approach

Decision making, robot capabilities, and simulation are separated:

<p align="center">
  <img src="assets/fig1_architecture.png" alt="System architecture" width="100%" />
</p>

| User intent | Skill | Procedure |
| --- | --- | --- |
| Reach a place from a language instruction | `vln-instruction-nav` | Write a plan first, then follow subgoals with RGB grounding and image-point navigation; escape locally after repeated planning failures; STOP on arrival |
| Build or reuse a scene map | `autonomous-mapping` | Start the background explorer and poll status; stop once geometry is saved |
| Find an object with an existing map | `object-goal-mapped` | Keyframe POI search → RGB grounding → 3D unprojection → plan and follow |
| Find an object with no map | `object-goal-unmapped` | Build an online map, pause and look around at every frontier, then approach once the VLM sees the target |

The system prompt only states identity and routes intent. Full VLN, mapping, and object-search procedures live in skills so they are not stuffed into every request. Scene keys always come from `map_scene_id` returned by `get_episode_info`.

See [approach](docs/approach.md), [architecture](docs/architecture.md), [skill routing](docs/skills_mcp_routing.md), and [mapping and object goals](docs/mapping_and_object_goal.md) for details. Those design notes are written in Chinese.

## Demos

<table>
  <tr>
    <td align="center" width="50%">
      <p><b>Standard VLN</b></p>
      <img src="assets/vln.gif" alt="Standard VLN" width="100%" />
    </td>
    <td align="center" width="50%">
      <p><b>Memory navigation</b></p>
      <img src="assets/vln_2.gif" alt="Memory navigation" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <p><b>Autonomous exploration</b></p>
      <img src="assets/vln_3.gif" alt="Autonomous exploration" width="100%" />
    </td>
    <td align="center" width="50%">
      <p><b>Object goal (no map)</b></p>
      <img src="assets/vln_4.gif" alt="Object goal (no map)" width="100%" />
    </td>
  </tr>
</table>

Experiment results are available at [Google Drive](https://drive.google.com/file/d/1Kwyck9QGqzPmMOsP4Bg-mSm3DOH5zlaK/view?usp=sharing).

## Data

Matterport3D scenes stay outside the repository. Default location:

```text
/data/MatterPort3D/
└── mp3d/<scan_id>/<scan_id>.glb
```

Download the MP3D GLB scenes from [Tsinghua Cloud](https://cloud.tsinghua.edu.cn/f/03e0ca1430a344efa72b/?dl=1) and extract them into the directory above. If the scenes live elsewhere, start the lab UI with `--scenes-dir /your/path/MatterPort3D`. Keep the layout `mp3d/<scan_id>/<scan_id>.glb`.

| File | Role |
| --- | --- |
| `data/opennav_r2r_ce_100.json` | OpenNav-100: 100 language-navigation episodes from R2R / VLN-CE `val_unseen` |
| `data/objectnav_mp3d_val_100.json` | 100 same-floor ObjectNav episodes |

`scene_id` looks like `mp3d/<scan_id>/<scan_id>.glb`. Map keys use the normalized `map_scene_id`, which is `<scan_id>`. Language-navigation success uses `goals[0].radius`, defaulting to 3.0 m. Object search succeeds when the agent is within 1.0 m of an instance of the target category or one of its viewpoints after STOP.

Run artifacts:

```text
maps/<map_scene_id>/map_memory.db     occupancy grid / GVD / keyframes

runs/run_<timestamp>/
├── result.json                       instruction, success, steps, elapsed time
├── trajectory.jsonl                  agent event stream
└── artifacts/                        RGB and map images returned by tools
```

`success` is taken from the simulator after STOP: `done && success`. Field meanings and batch-eval layouts are in [data formats](docs/data.md).

## Quick start

You need two Python environments: **Agent / MCP** (≥ 3.11) and **VLN-CE / Habitat-Sim 0.1.7** (Python 3.6 conda). They talk over HTTP. The model service must support `POST {provider-url}/chat/completions`. Skip the local sim install and use Docker below if you prefer.

### Agent / MCP

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -e .
# If your mirror lacks a new enough setuptools: pip install -e . -i https://pypi.org/simple
```

### VLN-CE / Habitat-Sim

Create a separate conda env (do not install Habitat into `.venv`):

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
"$VLNCE_PY" -c "import habitat_sim; print(habitat_sim.__version__)"  # expect 0.1.7
export VLNCE_PYTHON="$VLNCE_PY"
```

System packages, NVIDIA EGL setup, and full notes are in [running · install VLNCE](docs/running.md).

Prepare Matterport3D scenes first. The default episode file is `data/opennav_r2r_ce_100.json`; override it with `--episodes-json`. Scenes are read from `/data/MatterPort3D` by default; point `--scenes-dir` at another directory when needed. Keyframe semantic enrichment uses the in-repo vision client and the same model URL and API key as the agent.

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
# If scenes are not under /data/MatterPort3D, also pass:
#   --scenes-dir /your/path/MatterPort3D
```

Open `http://127.0.0.1:8765`, enter an episode ID, confirm it, then send commands such as “start mapping”, “find the TV”, or a navigation instruction. Stop the stack with:

```bash
./scripts/stop_nav_stack.sh
```

### Pure MCP vs Coding Mode

By default the agent runs in **pure MCP mode** (`NAV_ROBOT_AGENT_MODE=mcp`), with Codex `lightweight=True` and no coding tools registered.

To enable multi-turn Python coding without exposing the host shell, switch to **coding mode** (`NAV_ROBOT_AGENT_MODE=coding`). `mcp_vlnce` then registers three MCP tools backed by a persistent per-session `bubblewrap` (`bwrap`) Python kernel (`run_python`, `reset_python`, `list_workspace_files`):

```bash
export NAV_ROBOT_AGENT_MODE=coding
# Optional limits / workspace path:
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

Memory variables and `/workspace` files persist across turns within each `session_id`. Because `bwrap` runs with `--unshare-all` and `--clearenv`, the sandbox has **no network access** and cannot expose ports (e.g., `localhost:8080`) to the host browser; generated files are readable on the host under `.nav_stack/coding_workspaces/<session_id>/`.

### Google Colab

> [!IMPORTANT]
> **We strongly recommend running the notebooks in the web version of Google Colab** (`https://colab.research.google.com`). The **VS Code Colab extension** has limitations—such as not supporting the file upload widget (`files.upload()`) and failing to display embedded web pages (or hanging on `eval_js`)—which significantly degrades the experience.

Two notebooks are provided with identical functionality:

| Notebook | Language |
| --- | --- |
| [`notebooks/colab_nav_robot_agent_en.ipynb`](notebooks/colab_nav_robot_agent_en.ipynb) | English |
| [`notebooks/colab_nav_robot_agent.ipynb`](notebooks/colab_nav_robot_agent.ipynb) | Chinese |

Usage:

1. Upload the notebook to **Google Colab (web browser)** and switch the runtime to **GPU**.
2. Run the cells in order. In **Section 2**, either upload the repo packaged as `nav_robot_agent.zip` / `nav-rua.zip` (when using the Colab web UI), place the zip directly in `/content/`, or upload the folder/zip to Google Drive and set `USE_DRIVE = True` (and optionally `DRIVE_PROJECT`). When running in VS Code, you must upload via Google Drive or `/content/` manually.
3. In **Section 7**, mount Google Drive or point `SCENES_DIR` to your Matterport3D GLB directory (`mp3d/<scan_id>/<scan_id>.glb`).
4. In **Section 9**, configure your model name, OpenAI-compatible `/v1` endpoint, and API key (prefer **Colab Secrets** with key name `NAV_ROBOT_API_KEY`, or enter it at the runtime prompt—do not commit API keys).
5. In **Section 12**, set `USE_COLAB_IFRAME = True` in the Colab web browser to use the embedded UI / port proxy directly; keep `USE_COLAB_IFRAME = False` in VS Code to skip `serve_kernel_port_as_iframe` and `eval_js` and open the lab UI via a temporary `cloudflared` tunnel URL instead.
6. Run **Section 13** to inspect logs or stop `cloudflared`, `agent`, `mcp`, and `vlnce`.

More details are in [Colab](docs/colab.md).

### Docker

> [!IMPORTANT]
> The host must have **Docker + NVIDIA drivers + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)**.  
> **Drivers alone are not enough** — `--gpus all` needs the Container Toolkit, or the container will not see the GPU.

Verify GPU access inside a container first:

```bash
docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
```

```bash
docker build -f docker/Dockerfile -t nav-robot-agent:dev .
```

Replace every `$NAME$` placeholder before starting. If a container with the same name already exists, remove it first with `docker rm -f $CONTAINER_NAME$`.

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

| Placeholder | Meaning | Example |
| --- | --- | --- |
| `$NAV_ROBOT_MODEL$` | Model name. Required, otherwise the lab UI does not start | `deepseek-flash` |
| `$NAV_ROBOT_PROVIDER_URL$` | OpenAI-compatible model URL, including `/v1` | `https://api.deepseek.com/v1` |
| `$NAV_ROBOT_API_KEY$` | Model API key | Your model service key |
| `$MATTERPORT3D_DIR$` | Matterport3D scene directory | `/data/MatterPort3D` |
| `$ROBOT_MEMORY_DIR$` | Optional mount; semantic enrichment no longer reads it | `/data/codes/robot_memory` |
| `$MAPS_DIR$` | Map output directory | `"$PWD/maps"` |
| `$RUNS_DIR$` | Run record directory | `"$PWD/runs"` |
| `$LAB_UI_PORT$` | Host port for the lab UI | `8765` |
| `$MCP_PORT$` | Host port for MCP | `8767` |
| `$MAP_DEBUG_PORT$` | Host port for the map debug page | `8768` |
| `$VLNCE_PORT$` | Host port for VLNCE | `18765` |
| `$CONTAINER_NAME$` | Container name | `nav-robot-agent` |
| `$IMAGE_NAME$` | Image name | `nav-robot-agent:dev` |

When the model runs on the host, use `host.docker.internal`, for example `http://host.docker.internal:30000/v1`. For an external model service, use that service URL directly. With both `NAV_ROBOT_MODEL` and `NAV_ROBOT_PROVIDER_URL` set, `stack` starts VLNCE, MCP, and the lab UI. Open `http://127.0.0.1:$LAB_UI_PORT$`. You can also run `docker compose -f docker/compose.yaml up --build`.

```bash
python -m pytest -q
```

Unit tests need neither a GPU nor Habitat-Sim. Install steps, ports, environment variables, and Docker details are in [running](docs/running.md).

## Documentation

| Document | Contents |
| --- | --- |
| [Approach](docs/approach.md) | How the four tasks work, layering, and success criteria |
| [Architecture](docs/architecture.md) | Components, VLN sequence, model gateway, ports |
| [Skills and MCP routing](docs/skills_mcp_routing.md) | System prompt, skills, and MCP capability boundaries |
| [Mapping and object goals](docs/mapping_and_object_goal.md) | Map representation, exploration, path following, mapped / unmapped search |
| [Running](docs/running.md) | Install, launch, environment variables, Docker |
| [Colab](docs/colab.md) | Install and launch on Google Colab |
| [Data formats](docs/data.md) | Layout, episodes, map store, run records |
