# 建图、路径跟随与找物

本文说明地图如何表示、探索如何推进，以及路径跟随和两种找物如何接到 MCP 上。任务选择见 [方案总览](approach.md) 与 [Skill 路由](skills_mcp_routing.md)。

## 1. 模块边界

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart TB
    classDef mcp fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px
    classDef sess fill:#ccfbf1,stroke:#0d9488,color:#115e59,stroke-width:1.5px
    classDef algo fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px
    classDef job fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:1.5px
    classDef fol fill:#ffedd5,stroke:#ea580c,color:#9a3412,stroke-width:1.5px

    S[mcp_vlnce.server<br/>参数校验、工具返回、动作互斥]:::mcp
    M[MappingSession<br/>场景、在线 Mapper、MapService、Follower、后台任务]:::sess
    E[ExploreMapper<br/>RGB-D 融合、GVD/frontier、关键帧与异步 VLM]:::algo
    R[MapService<br/>读取已保存地图、规划、POI/KF 查询]:::algo
    J[ExploreJobRunner<br/>自主探索状态机与预算]:::job
    F[PathFollower<br/>路径离散化、位姿闭环、卡住检测]:::fol

    S --> M
    M --> E
    M --> R
    M --> J
    M --> F
```

正常「开始建图」调用 `start_autonomous_mapping`，由后台任务驱动探索；Agent 只负责启动和轮询。`start_mapping`、`get_frontiers` 等低层接口用于在线建图和特殊调试。

## 2. 坐标与地图表示

### 2.1 `start_baselink`

首次建图时的世界位姿定义地图原点，后续位姿通过 `T_start⁻¹ · T_current` 转换。坐标为 Y-up，初始前方为 `-Z`，右方为 `+X`；导航主要使用 `(x, z, yaw_deg)`。

```text
forward(yaw) = (-sin(yaw), -cos(yaw))
MOVE_FORWARD = 0.25 m
TURN_LEFT / TURN_RIGHT = ±15°
```

左转增大 `yaw_deg`，右转减小 `yaw_deg`。`face_yaw(yaw_deg)` 使用地图坐标系航向，不能直接套用 episode 起始航向。

加载已有地图时复用数据库中的 `start_frame`，因此同一 `map_scene_id` 的多次运行处于同一坐标系。

### 2.2 占据栅格

`OccupancyGrid.grid[gz, gx]` 的取值为 `UNKNOWN=-1`、`FREE=0`、`OCCUPIED=1`。格中心转换为：

```text
x = origin_x + (gx + 0.5) * resolution
z = origin_z + (gz + 0.5) * resolution
```

深度点先经针孔模型反投影到相机/机器人局部坐标，再变换到地图系。命中点累积正 log-odds，传感器到障碍之间的射线累积负 log-odds；高度带、深度范围和像素步长用于过滤与控制开销。

### 2.3 GVD 与 frontier

- 对障碍膨胀后的自由空间提取骨架，作为可通行图。
- 骨架端点和分叉点构成拓扑节点。
- frontier 是能看到未知区域、视线通畅的拓扑节点，并带有信息增益和推荐朝向。
- 目标选择综合增益、距离与转向代价；NMS 抑制相邻重复候选。
- **建图 / frontier**：仍用 GVD 骨架规划（`plan_to_frontier` → `plan_gvd_path_world`），不连通则失败。
- **VLN / `plan_to_pose` / `navigate_to_image_point`**：栅格软代价 A\*（`plan_astar_path_world`），机器人半径默认 0.30 m；FREE / UNKNOWN / OCCUPIED 均可通行，后两者代价更高，优先绕行。

## 3. 数据落盘与关键帧记忆

每个场景只有一份数据库：

```text
NAV_ROBOT_MAP_ROOT/<map_scene_id>/
└── map_memory.db
    ├── map_layer       栅格、GVD、frontier、start_frame、地图参数
    └── map_keyframe    RGB、压缩 depth、位姿、内参、文本摘要、POI、VLM 状态
```

关键帧通过空间距离与航向阈值去重。SQLite 插入同步完成，VLM 描述/POI 提取由 FIFO 工作线程执行，避免阻塞运动闭环。建图结束后的 `vlm_drain` 阶段会继续处理未完成关键帧，因此“没有 frontier”不等于“所有关键帧语义都已完成”。对用户侧建图任务，几何保存完成即可结束，不必等待全部关键帧语义写完。

## 4. 自主探索流程

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart LR
    classDef init fill:#e0e7ff,stroke:#4f46e5,color:#312e81,stroke-width:1.5px
    classDef run fill:#ccfbf1,stroke:#0d9488,color:#115e59,stroke-width:1.5px
    classDef pick fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:1.5px
    classDef done fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px

    I[start_autonomous_mapping]:::init --> L[加载或创建地图]:::init
    L --> X[融合观测并提取 frontier]:::run
    X --> C[选择目标并规划]:::pick
    C --> F[跟随路径并持续融合]:::run
    F --> X
    C -->|无 frontier / 预算用尽 / 取消| D[保存地图并处理 VLM 队列]:::done
    D --> E[status=done]:::done
```

`stop_reason=no_frontier` 表示当前地图没有可探索边界；`max_actions` / `max_legs` 只是预算停止，不能声称场景已完整建完。`force_remap=false` 时复用已有地图；只有用户明确要求重建才应强制清空。

## 5. 图像点导航与路径跟随

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart LR
    classDef step fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px
    classDef geo fill:#ccfbf1,stroke:#0d9488,color:#115e59,stroke-width:1.5px
    classDef act fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px
    classDef loc fill:#ffedd5,stroke:#ea580c,color:#9a3412,stroke-width:1.5px

    A[当前 RGB-D 与位姿]:::step --> B[更新在线地图]:::geo
    B --> C["grounding (u,v) ∈ [0,1000]"]:::step
    C --> D[反投影到地图系]:::geo
    D --> E[校验地面并 A* 规划]:::geo
    E --> F[PathFollower 闭环执行]:::act
    E -->|连续失败 2 次| G[局部模式 suggested_actions]:::loc
```

连续规划失败（点选失败、A\* 不可达，或跟随 `forward_blocked` / `no_progress` / `turn_stuck`）累计到 2 次后进入局部模式：后续 `navigate_to_image_point` / `plan_to_pose` / `follow_path` 会拒绝继续规划，并返回 `suggested_actions`。Agent 应直接执行这些离散动作脱困；一次离散动作后退出局部模式。`get_local_waypoints` 只观察附近地面候选和脱困动作，不移动。

`navigate_to_image_point(u, v)` 组合了以下步骤：

1. 读取当前 RGB-D 和位姿，更新在线地图与拓扑。
2. 将 VLM grounding 坐标 `(u,v)∈[0,1000]` 反归一化为像素，再深度反投影到地图系。
3. 校验近地面 / 可通行格子，检查可达性并规划路径。
4. `follow=true` 时交给 `PathFollower` 执行。

跟随器每个周期重新读取位姿：先对齐当前 waypoint 朝向，再执行一个 `MOVE_FORWARD`。中间点与最终目标使用不同到达半径；连续多次前进位移过小则报告卡住，而不是继续盲走。

## 6. 有图找物

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "actorBkg": "#dbeafe",
    "actorBorder": "#2563eb",
    "actorTextColor": "#1e3a8a",
    "signalColor": "#334155",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
sequenceDiagram
    autonumber
    participant A as Agent
    participant M as MCP / MapService
    A->>M: load_map(map_scene_id)
    A->>M: search_kf_poi(object)
    M-->>A: 候选 kf_id 与 key_pois
    A->>M: get_kf_content(candidate_ids)
    A->>M: get_kf_rgb(best_kf_id)
    M-->>A: RGB 图像
    A->>A: VLM grounding，得到物体中心 (u,v)
    A->>M: get_point3d_from_kf(kf_id,u,v)
    M-->>A: point3d + nav_goal
    A->>M: plan_to_pose(nav_goal.x,nav_goal.z)
    A->>M: follow_path(waypoints,goal_yaw)
    A->>M: get_observation()
```

语义检索负责缩小候选，**像素 grounding 由 Agent/VLM 完成**，MCP 只根据关键帧深度、内参和位姿做几何反投影。POI 没有明确匹配时不能凭房间上下文猜测；深度无效时尝试其他匹配关键帧。

## 7. 无图找物与 VLN 的区别

无图找物按 Matterport3D ObjectNav 的 21 个类别判定成功。类别定义写在
`object-goal-unmapped` / `object-goal-mapped` skill 中：`seating` 只覆盖
bench / pew / window seat / seat / pouffe，与 `sofa`、`chair`、`stool` 分开。
外观相近但类别不同的物体不算找到目标。

无图找物在没有持久化地图时创建在线地图，并按 frontier 探索，但每个停靠点都要停下来看图：

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart TD
    classDef step fill:#ccfbf1,stroke:#0d9488,color:#115e59,stroke-width:1.5px
    classDef vis fill:#fce7f3,stroke:#db2777,color:#9d174d,stroke-width:1.5px
    classDef ask fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:1.5px
    classDef act fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px

    A[map_status 确认无场景地图]:::step --> B[ensure_mapping 创建在线栅格/GVD]:::step
    B --> C[起点 scan_in_place]:::vis
    C --> D{当前视图有目标?}:::ask
    D -->|否| E[explore_next_frontier 前往一个 frontier]:::step
    E --> F[到达后停止并扫描]:::vis
    F --> D
    D -->|是| G[必要时 face_yaw 转到该视角]:::act
    G --> H[对物体前方地面 grounding]:::act
    H --> I[navigate_to_image_point 接近]:::act
    I --> J[目标在正前方后再 STOP]:::act
```

1. `map_status` 确认没有场景地图后，`ensure_mapping` 创建在线栅格/GVD。
2. 起点先 `scan_in_place`，返回环视 RGB，由 Agent/VLM 判断当前图像是否有目标。
3. 未发现目标时调用 `explore_next_frontier`：只前往 **一个** frontier，到达后停止并扫描，把扫描图交回 Agent。
4. 任一视图看到目标后停止探索；必要时 `face_yaw` 转到该视角，再对物体前方地面做 grounding，并用 `navigate_to_image_point` 接近。目标仍可见时尽可能靠近，确认就在正前方后再 `STOP`。成功判定为距该类别实例或其视点不超过 1 m。
5. 未看到目标才继续下一个 frontier。`start_autonomous_mapping` 不会在 frontier 处等待视觉确认，因此不用于找物。

- 普通 VLN 只使用在线地图辅助当前指令，不启动完整自主探索，也不使用跨运行 POI 记忆，以免混入与当前 episode 无关的信息。
- `get_point3d_from_kf` 用于持久化关键帧；当前图像点导航使用 `navigate_to_image_point`，两者不要混用。

## 8. 主要 MCP 接口

| 类别 | 工具 |
| --- | --- |
| 场景/观测/动作 | `get_episode_info`、`get_observation`、`execute_action(s)`、`get_pose_history`。观测地图绘制蓝→红历史轨迹，并要求 VLM 根据 `motion_check` 判断最近移动是否正确 |
| 在线地图 | `ensure_mapping`、`update_map`、`map_status`、`load_map`、`save_map`、`close_mapping` |
| 自主建图 | `start_autonomous_mapping`、`get_autonomous_mapping_status`、`stop_autonomous_mapping` |
| 规划/运动 | `navigate_to_image_point`、`get_local_waypoints`、`get_frontiers`、`plan_to_frontier`、`plan_to_pose`、`follow_path` |
| 无图找物探索 | `scan_in_place`、`explore_next_frontier`、`face_yaw` |
| 找物记忆 | `search_kf_poi`、`list_all_kf_poi`、`get_kf_content`、`get_kf_rgb`、`get_point3d_from_kf` |

地图语义增强使用独立 VLM 配置，通常由 `agent-server` 启动时推送给地图调试服务；也可通过 `configure_mapping_vlm` 设置。增强过程把关键帧图像发给 OpenAI-compatible `chat/completions`，把返回的房间、POI 和描述写入 `map_memory.db`。密钥应通过环境变量或服务配置传入，不应写入运行日志。
