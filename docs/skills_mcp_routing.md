# 任务与 Skill 路由

## 1. 路由原则

- 系统提示只做身份、坐标系说明和意图路由。
- 具体流程写在 Codex Skills 中，通过显式 `SkillInput` 注入；lightweight 模式不扫描宿主 skills。
- MCP 提供稳定能力；Skill 规定调用顺序和完成条件。
- 场景键使用 `get_episode_info` 返回的 `map_scene_id`，地图路径为 `NAV_ROBOT_MAP_ROOT/<map_scene_id>/map_memory.db`，默认根目录是 `maps`。

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart TD
    classDef prompt fill:#e0e7ff,stroke:#4f46e5,color:#312e81,stroke-width:1.5px
    classDef skill fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:1.5px
    classDef mcp fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px
    classDef out fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px

    P["BASE_SYSTEM_PROMPT<br/>身份 + 路由"]:::prompt --> R{用户意图}:::prompt
    R -->|语言导航| S1[vln-instruction-nav]:::skill
    R -->|建图 / 复用| S2[autonomous-mapping]:::skill
    R -->|找物且已有地图| S3[object-goal-mapped]:::skill
    R -->|找物且无地图| S4[object-goal-unmapped]:::skill
    S1 --> M[mcp_vlnce 工具]:::mcp
    S2 --> M
    S3 --> M
    S4 --> M
    M --> F[RGB、位姿、地图、执行反馈]:::out
```

Skill 文件位于 `nav_robot_agent/agents/codex/skills/*/SKILL.md`。系统提示定义见 [`vln_prompt.py`](../nav_robot_agent/agents/codex/vln_prompt.py)。

## 2. 四个 Skill

| Skill | 何时用 | Agent 角色 |
| --- | --- | --- |
| `vln-instruction-nav` | 语言 / episode 指令导航 | 写 Plan、判断子目标、grounding、调用导航工具 |
| `autonomous-mapping` | 探索建图 / 复用已有场景图 | 监督后台任务并轮询，不逐步探索 |
| `object-goal-mapped` | 有图找物 | 检索 POI、看关键帧 RGB、grounding 后规划跟随 |
| `object-goal-unmapped` | 无图找物 | 逐个 frontier 停下看图，看到目标后再接近 |

`mcp_vlnce` 在同一进程暴露 VLN 动作、建图、路径跟随和关键帧查询。有图找物才使用跨运行 POI 记忆；普通 VLN 不调用这些接口。

## 3. MCP 能力边界

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart TB
    classDef sense fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px
    classDef map fill:#ccfbf1,stroke:#0d9488,color:#115e59,stroke-width:1.5px
    classDef plan fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px
    classDef obj fill:#fce7f3,stroke:#db2777,color:#9d174d,stroke-width:1.5px
    classDef mem fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:1.5px

    subgraph S[场景 / 观测 / 动作]
        A1[get_episode_info]:::sense
        A2[get_observation]:::sense
        A3[execute_action / execute_actions]:::sense
        A4[get_pose_history]:::sense
    end

    subgraph M[在线地图与自主建图]
        B1[ensure_mapping / map_status / load_map]:::map
        B2[start_autonomous_mapping]:::map
        B3[get_autonomous_mapping_status]:::map
    end

    subgraph P[规划与运动]
        C1[navigate_to_image_point]:::plan
        C2[plan_to_pose / follow_path]:::plan
        C3[get_local_waypoints]:::plan
    end

    subgraph U[无图找物]
        D1[scan_in_place]:::obj
        D2[explore_next_frontier]:::obj
        D3[face_yaw]:::obj
    end

    subgraph K[找物记忆]
        E1[search_kf_poi / get_kf_rgb]:::mem
        E2[get_kf_content]:::mem
        E3[get_point3d_from_kf]:::mem
    end
```

| 类别 | 工具 | 主要使用者 |
| --- | --- | --- |
| 场景 / 观测 / 动作 | `get_episode_info`、`get_observation`、`execute_action(s)`、`get_pose_history` | 全部任务 |
| 在线地图 | `ensure_mapping`、`map_status`、`load_map`、`update_map`、`save_map` | VLN、找物、调试 |
| 自主建图 | `start_autonomous_mapping`、`get_autonomous_mapping_status`、`stop_autonomous_mapping` | `autonomous-mapping` |
| 规划 / 运动 | `navigate_to_image_point`、`plan_to_pose`、`follow_path`、`get_local_waypoints` | VLN、接近目标 |
| 无图找物探索 | `scan_in_place`、`explore_next_frontier`、`face_yaw` | `object-goal-unmapped` |
| 找物记忆 | `search_kf_poi`、`list_all_kf_poi`、`get_kf_content`、`get_kf_rgb`、`get_point3d_from_kf` | `object-goal-mapped` |

观测地图绘制蓝到红的历史轨迹。`get_observation` 附带 `motion_check`，要求结合 RGB 判断最近移动是否正确。`get_pose_history` 返回走过的位姿和左右转判定，可用 `expected_turn` 核对指令。

VLN 连续 2 次规划失败后进入局部模式，后续规划调用会被拒绝，并返回 `suggested_actions`。Agent 直接执行这些离散动作脱困。

## 4. 任务入口

实验页按用户输入路由到对应 Skill。推荐启动顺序：

```bash
./scripts/start_nav_stack.sh
source .nav_stack/env.sh
nav-robot-agent agent-server -m <model> --provider-url ...
```

打开 `http://127.0.0.1:8765` 后，可发送「开始建图」「找到电视」或语言导航指令。
