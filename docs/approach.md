# 方案总览

工程把室内导航做成 **意图路由 + 任务 Skill + MCP 工具闭环**。模型不直接控制仿真器，也不猜测场景键或评测真值；它根据当前图像和工具反馈，按对应 Skill 完成导航、建图或找物。

## 1. 分层

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "primaryColor": "#dbeafe",
    "primaryTextColor": "#1e3a5f",
    "primaryBorderColor": "#3b82f6",
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart TB
    classDef layer fill:#f8fafc,stroke:#94a3b8,color:#0f172a,stroke-width:1px
    classDef ui fill:#e0e7ff,stroke:#4f46e5,color:#312e81,stroke-width:1.5px
    classDef agent fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px
    classDef skill fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:1.5px
    classDef mcp fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px
    classDef map fill:#ccfbf1,stroke:#0d9488,color:#115e59,stroke-width:1.5px
    classDef sim fill:#ffedd5,stroke:#ea580c,color:#9a3412,stroke-width:1.5px
    classDef model fill:#fce7f3,stroke:#db2777,color:#9d174d,stroke-width:1.5px

    subgraph L1[交互层]
        direction LR
        UI[实验网页 / CLI]:::ui
        REC[运行记录 runs/]:::ui
    end

    subgraph L2[决策层]
        direction LR
        AG[Codex Agent]:::agent
        SK[四个 Navigation Skills]:::skill
        GW[ProviderGateway]:::model
        VLM[VLM Chat Completions]:::model
    end

    subgraph L3[能力层 MCP]
        direction LR
        MCP[mcp_vlnce]:::mcp
        MAP[占据栅格 / GVD / A*]:::map
        MEM[关键帧记忆]:::map
        FOL[PathFollower]:::map
    end

    subgraph L4[仿真层]
        direction LR
        SIM[VLNCE HTTP]:::sim
        HAB[Habitat-Sim + MP3D]:::sim
    end

    UI --> AG
    AG --> SK
    AG --> GW --> VLM
    AG --> MCP
    MCP --> MAP
    MCP --> MEM
    MCP --> FOL
    MCP --> SIM --> HAB
    AG --> REC
```

| 层 | 负责 | 不负责 |
| --- | --- | --- |
| 决策 | 理解意图、选择 Skill、写计划、做视觉 grounding、调用工具 | 直接操作 Habitat、改地图算法参数 |
| MCP | 观测、离散动作、建图、规划、跟随、关键帧几何 | 判断子目标是否完成、选择找物类别 |
| 仿真 | 加载 episode、执行动作、给出 RGB-D 与成功谓词 | 向 Agent 暴露目标坐标或评测字段 |
| 模型网关 | 把 Codex Responses 转到 Chat Completions | 改变导航策略 |

## 2. 意图到任务

系统提示只声明身份、坐标系和路由规则。四个 Skill 分别承载完整流程：

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart TD
    classDef start fill:#e0e7ff,stroke:#4f46e5,color:#312e81,stroke-width:1.5px
    classDef ask fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:1.5px
    classDef task fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px
    classDef ok fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px

    U[用户指令]:::start --> I{意图?}:::ask
    I -->|语言导航| V[vln-instruction-nav]:::task
    I -->|开始建图 / 复用地图| M[autonomous-mapping]:::task
    I -->|找物| Q{场景地图已存在?}:::ask
    Q -->|是| G[object-goal-mapped]:::task
    Q -->|否| N[object-goal-unmapped]:::task
    V --> S[STOP / 汇报结果]:::ok
    M --> S
    G --> S
    N --> S
```

场景键一律取 `get_episode_info` 的 `map_scene_id`。同一场景一份地图：`maps/<map_scene_id>/map_memory.db`。

## 3. 语言导航

普通 VLN 使用在线地图辅助当前指令，不启动完整自主探索，也不读取跨运行 POI 记忆，避免混入与当前 episode 无关的信息。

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
    classDef gate fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:1.5px
    classDef act fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px
    classDef endn fill:#e0e7ff,stroke:#4f46e5,color:#312e81,stroke-width:1.5px

    A[观测 + ensure_mapping]:::step --> B[写出 3–8 步 Plan]:::gate
    B --> C[判断运动与子目标状态]:::gate
    C --> D[RGB 地面 grounding]:::step
    D --> E[navigate_to_image_point]:::act
    E --> F{连续规划失败 ≥ 2?}:::gate
    F -->|否| C
    F -->|是| G[局部模式：直接离散脱困]:::act
    G --> C
    C --> H[末子目标完成]:::gate --> I[STOP]:::endn
```

要点：

- 没有 Plan 时只允许感知和建图，不能移动。
- 每次行动前写出运动是否正确、当前子目标是否完成；看见地标不等于完成。
- `into` 某区域必须站到该区域内部地面；`pass / by` 才允许走侧面过道。
- 图像点使用 `[0, 1000]` 相对坐标，点在通往当前子目标的可通行地面上。
- 迷路时可调用一次附近关键帧辅助定位。

## 4. 自主建图

Agent 是监督者：启动后台探索，轮询状态，几何保存完成后结束。不要自己循环 frontier。

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart LR
    classDef step fill:#ccfbf1,stroke:#0d9488,color:#115e59,stroke-width:1.5px
    classDef wait fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:1.5px
    classDef done fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px

    A[get_episode_info]:::step --> B[start_autonomous_mapping]:::step
    B --> C[后台探索 frontier]:::step
    C --> D[轮询 mapping status]:::wait
    D -->|仍在运行| D
    D -->|几何已保存| E[汇报 stop_reason]:::done
```

`stop_reason=no_frontier` 表示当前没有可探索边界。`max_actions` / `max_legs` 是预算停止，地图仍可能不完整。只有用户明确要求重建时才 `force_remap=true`。

## 5. 有图找物

语义检索缩小候选，像素 grounding 由 Agent / VLM 完成，MCP 用关键帧深度、内参和位姿做几何反投影。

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
    classDef vis fill:#fce7f3,stroke:#db2777,color:#9d174d,stroke-width:1.5px
    classDef act fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px

    A[load_map]:::step --> B[search_kf_poi]:::step
    B --> C[核对 key_pois]:::step
    C --> D[读取关键帧 RGB]:::vis
    D --> E[VLM grounding]:::vis
    E --> F[反投影 nav_goal]:::step
    F --> G[plan_to_pose + follow_path]:::act
    G --> H[观测确认]:::vis
```

POI 没有明确匹配时，不能凭房间上下文猜测。深度无效时改试其他匹配关键帧。

## 6. 无图找物

没有持久化地图时创建在线地图，按 frontier 探索，但每个停靠点都停下来看图。`start_autonomous_mapping` 不会在 frontier 处等待视觉确认，因此不用于找物。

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

    A[ensure_mapping]:::step --> B[起点 scan_in_place]:::vis
    B --> C{看到目标类别?}:::ask
    C -->|否| D[explore_next_frontier 一次]:::step
    D --> E[检查本次全部扫描图]:::vis
    E --> C
    C -->|是| F[必要时 face_yaw]:::act
    F --> G[对物体前方地面 grounding 并接近]:::act
    G --> H[目标在正前方且已尽量靠近]:::ask --> I[STOP]:::act
```

成功按 Matterport3D ObjectNav 的 21 个类别判定。`seating` 只覆盖长凳、教堂长椅、窗边座等，与 `sofa`、`chair`、`stool` 分开。外观相近但类别不同的物体不算找到目标。

## 7. 成功判定

| 任务 | 判定 |
| --- | --- |
| 语言导航 | STOP 后仿真 `done && success`；成功半径默认 3.0 m |
| 找物 | STOP 后仿真 `done && success`；距该类别实例或其可观测视点不超过 1.0 m |
| 建图 | 后台任务结束并保存几何；不以 Agent 文本自称完成作为地图结果 |

`agent_success` 表示 Agent 是否正常结束，`success` 表示仿真目标是否完成。评测字段只由 runner 读取，不通过导航工具暴露给 Agent。

## 8. 相关文档

- 组件、时序与端口：[architecture.md](architecture.md)
- Skill 与工具边界：[skills_mcp_routing.md](skills_mcp_routing.md)
- 地图、规划与找物实现：[mapping_and_object_goal.md](mapping_and_object_goal.md)
