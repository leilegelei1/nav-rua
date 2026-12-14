# 数据格式

本文记录仓库目录、外部数据、场景地图和运行落盘。方案说明见 [方案总览](approach.md)。

## 仓库目录

```text
nav-robot-agent/
├── nav_robot_agent/                 Agent 运行时
│   ├── agents/codex/                Codex Agent、系统提示、Skills
│   │   ├── vln_prompt.py
│   │   └── skills/
│   │       ├── vln-instruction-nav/SKILL.md
│   │       ├── autonomous-mapping/SKILL.md
│   │       ├── object-goal-mapped/SKILL.md
│   │       └── object-goal-unmapped/SKILL.md
│   ├── provider/                    Responses 与 Chat Completions 互转
│   ├── events/                      运行事件与订阅
│   ├── ui/                          实验页、网页状态与控制台输出
│   ├── agent_server.py              实验网页入口
│   ├── runner.py                    一次 Agent 运行的编排与结果写入
│   ├── run_store.py                 网页侧运行索引
│   ├── opennav_batch.py             OpenNav-100 批量评测
│   ├── objectnav_batch.py           objnav-100找物批量评测
│   ├── cli.py                       命令行入口
│   └── config.py
├── mcps/mcp_vlnce/                  导航 MCP：观测、动作、建图、规划、记忆
├── tools/map/                       占据栅格、GVD、frontier、A*、关键帧记忆
├── tools/path_follow/               路径跟随与卡住检测
├── vlnce/                           Habitat-Sim / VLN-CE HTTP 服务
├── scripts/                         启动与停止导航栈
├── docker/
│   ├── Dockerfile
│   ├── compose.yaml
│   └── entrypoint.sh
├── data/
│   ├── opennav_r2r_ce_100.json      OpenNav-100 完整 episode
│   └── objectnav_mp3d_val_100.json  同楼层 ObjectNav 100 条 episode
├── docs/                            方案、架构、建图与运行说明
├── tests/                           不依赖 GPU / Habitat-Sim 的单元测试
├── maps/                            运行后生成的场景地图
├── runs/                            运行后生成的轨迹与结果
├── vlnce_dumps/                     仿真逐步 RGB 与位姿
└── .nav_stack/                      本地启动状态与日志
```

## 外部数据

Matterport3D 场景不放进仓库。默认位置：

```text
/data/MatterPort3D/
└── mp3d/<scan_id>/<scan_id>.glb
```

默认 episode 文件是仓库内的 `data/opennav_r2r_ce_100.json`，路径定义在 `vlnce/dataset.py`，可用启动参数 `--episodes-json` 覆盖。场景默认目录是 `/data/MatterPort3D`，用 `--scenes-dir` 覆盖，例如：

```bash
nav-robot-agent agent-server \
  --model "$NAV_ROBOT_MODEL" \
  --provider-url "$NAV_ROBOT_PROVIDER_URL" \
  --scenes-dir /你的路径/MatterPort3D
```

`scene_id` 形如 `mp3d/<scan_id>/<scan_id>.glb`。地图键使用规范化后的 `map_scene_id`，也就是 `<scan_id>`。

### `data/opennav_r2r_ce_100.json`

从 R2R/VLN-CE `val_unseen` 选出的 100 条完整 episode。文件是对象，包含 `episodes` 列表。每条 episode 至少包含：

| 字段 | 含义 |
| --- | --- |
| `episode_id` | episode 编号 |
| `trajectory_id` | 轨迹编号 |
| `scene_id` | 场景路径，如 `mp3d/<scan_id>/<scan_id>.glb` |
| `start_position` | 起点 `[x, y, z]` |
| `start_rotation` | 起点四元数 |
| `info.geodesic_distance` | 起点到目标的测地距离 |
| `goals` | 目标列表；使用 `goals[0].position`，成功半径取 `radius`，缺省 3.0 m |
| `instruction.instruction_text` | 导航指令文本 |
| `reference_path` | 参考路径点 |

示例：

```json
{
  "episode_id": 1,
  "trajectory_id": 15,
  "scene_id": "mp3d/zsNo4HB9uLZ/zsNo4HB9uLZ.glb",
  "start_position": [15.0686, 0.1716, -4.4848],
  "start_rotation": [0.0, 0.5, 0.0, 0.8660],
  "info": {"geodesic_distance": 7.9608},
  "goals": [
    {
      "position": [13.0464, 0.1716, 1.8740],
      "radius": 3.0
    }
  ],
  "instruction": {
    "instruction_text": "Exit the bedroom and turn left. Walk straight passing the gray couch and stop near the rug. ",
    "instruction_tokens": [816, 2202, 246]
  },
  "reference_path": [
    [15.0686, 0.1716, -4.4848],
    [13.0464, 0.1716, 1.8740]
  ]
}
```

文件还保留 OpenNav-100 的 `name`、`source`、`split`、`n`，以及每条上的 `map_scene_id`、`geodesic_distance`、`instruction_words`。仿真按 `episode_id` 从这份文件读取起点、目标和指令。

## 场景地图

每个场景一份库，目录由 `NAV_ROBOT_MAP_ROOT` 决定，默认 `maps`：

```text
maps/<map_scene_id>/
└── map_memory.db
```

| 表 | 内容 |
| --- | --- |
| `map_layer` | 占据栅格、log-odds、GVD mask/nodes、分辨率、原点、`start_frame`、地图参数 |
| `map_keyframe` | RGB、压缩 depth、地图系位姿、相机位姿与内参、房间、POI、摘要、VLM 完成状态 |

`map_layer` 主要列：`episode_id`、`frame`、`resolution`、`origin_x`、`origin_z`、`height`、`width`、`grid`、`log_odds`、`gvd_mask`、`gvd_nodes`、`gvd_nodes_json`、`meta_json`、`updated_at`。

`map_keyframe` 主要列：`id`、`spatial_key`、`x/y/z`、`yaw_deg`、`step`、`image`、`depth`、`room`、`key_pois`、`content`、`abstract`、`vlm_done`，以及相机位姿和内参 `fx/fy/cx/cy`。

坐标系是该场景首次建图时的 `start_baselink`。后续同一 `map_scene_id` 的运行复用这份库和同一地图原点。`meta_json` 中保存 `start_frame`、地图参数和 frontier 等信息。

## 一次运行的记录

```text
runs/run_<timestamp>/
├── codex_user_input.md
├── codex_base_instructions.md
├── skills_used.json
├── trajectory.jsonl
├── result.json
├── artifacts/                       工具返回的 RGB / 地图图像
└── .codex/                          Codex 会话状态
```

`skills_used.json` 记录本次注入的 Skill 名称、路径和 `sha256`。

`trajectory.jsonl` 按事件追加，包含助手文本、工具调用和工具结果。常见 `type` 有 `SessionOpened`、`SessionStart`、`ToolCall`、`ToolResult`、`AssistantText`、`ErrorEvent`、`SessionEnd`、`SessionClosed`。图像落在 `artifacts/`，JSON 里只保留路径。

`result.json` 主要字段：

| 字段 | 含义 |
| --- | --- |
| `run_dir` | 本次运行目录 |
| `instruction` | 本次指令 |
| `episode_id` / `scene_id` | episode 与地图场景 |
| `model` | 使用的模型 |
| `success` | 仿真是否完成目标，要求 `done && success` |
| `message` | Agent 最终文本 |
| `error` | 运行异常 |
| `turns` / `tool_calls` / `steps` | 轮次、工具次数、仿真步数 |
| `elapsed_s` | 耗时 |
| `stop_reason` | 预算或中止原因 |

成功以仿真器的 `done && success` 为准，而不是 Agent 是否生成了回答。

## 仿真逐步记录

实验页把当前 episode 的逐步轨迹写到：

```text
runs/vlnce_dump/<episode_id>/
├── meta.json
├── trajectory.jsonl
└── rgb/
    └── <index>_<ACTION>.jpg
```

`meta.json` 记录 `episode_id`、`trajectory_id`、`scene_id`、`map_scene_id`、`scene_path`、起点、朝向、目标、成功半径、指令，以及 RGB 宽高。

`trajectory.jsonl` 每行一步，包含 `index`、`step`、`action`、`position`、`rotation`、`yaw`、到目标的欧氏/测地距离、`done`、当时是否已进入成功半径，以及 `rgb_path`。评测成功仍以 Agent 执行 `STOP` 后的 `done && success` 为准。

启动脚本默认把仿真 dump 写到 `vlnce_dumps/`，可用 `VLNCE_DUMP_ROOT` 覆盖。

## 批量评测

网页侧 OpenNav-100 评测写到：

```text
runs/opennav100_lab/eval_<timestamp>/
├── config.json
├── results.jsonl
├── summary.json
└── episodes/ep_<episode_id>/
    ├── run_<timestamp>/
    └── vlnce_dump/
```

`config.json` 记录模型、超时、episode 数量和地图清理策略。`results.jsonl` 每行一条 episode 结果，包含 `success`、`osr`、`ne_m`、`spl`、路径长度、步数和对应 `run_dir`。`summary.json` 汇总 SR、OSR、NE、SPL，以及超时、跳过和错误计数。

网页侧 objnav-100找物评测读取 `data/objectnav_mp3d_val_100.json`，写到：

```text
runs/objectnav100_lab/eval_<timestamp>/
├── config.json
├── results.jsonl
├── summary.json
└── episodes/ep_<episode_id>/
    ├── run_<timestamp>/
    └── vlnce_dump/
```

默认每条开始前清空 `maps/`，Agent 使用 `object-goal-unmapped`，这是无图找物。启动时可传 `clear_maps=false`，此时不删除地图，保留已有地图和关键帧，按记忆找物搜索；记忆未命中时继续探索，并保留地图给后续同场景 episode。成功要求仿真在 `STOP` 后 `done && success`。到同类别任意实例的欧氏距离不超过 1.0 m，或到该实例任意可观测视点的欧氏距离不超过 1.0 m，都算进入成功范围。接口为 `/api/objectnav/status|start|next|restart|stop`。`start` 和 `restart` 接受 `clear_maps`，默认 `true`。
