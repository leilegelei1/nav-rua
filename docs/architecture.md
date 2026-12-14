# 总体架构与运行流程

任务怎么做见 [方案总览](approach.md)。本文说明组件如何协作、一次运行如何推进。

## 1. 设计目标

工程将“决策”“机器人能力”“仿真/传感”分开：

- Codex Agent 负责理解用户意图、选择 Skill、规划和调用工具。
- MCP 负责把观测、动作、地图、规划和关键帧记忆封装成稳定接口。
- VLNCE 仿真独立运行，隔离 Habitat-Sim 与 Agent 的 Python 版本。
- 模型网关兼容只提供 Chat Completions 的 VLM，不让模型协议影响机器人模块。

## 2. 组件关系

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
    classDef ui fill:#e0e7ff,stroke:#4f46e5,color:#312e81,stroke-width:1.5px
    classDef agent fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px
    classDef model fill:#fce7f3,stroke:#db2777,color:#9d174d,stroke-width:1.5px
    classDef skill fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:1.5px
    classDef mcp fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px
    classDef map fill:#ccfbf1,stroke:#0d9488,color:#115e59,stroke-width:1.5px
    classDef sim fill:#ffedd5,stroke:#ea580c,color:#9a3412,stroke-width:1.5px
    classDef store fill:#f1f5f9,stroke:#64748b,color:#334155,stroke-width:1.5px

    subgraph UI[交互与记录]
        U[CLI / Web UI]:::ui
        S[AgentLabService]:::ui
        R[SessionRecorder / EventBus]:::ui
        J[runs/run_id/trajectory.jsonl + result.json]:::store
        W[Web Monitor]:::ui
    end

    subgraph DEC[决策]
        A[CodexAgent]:::agent
        K[Navigation Skills]:::skill
        G[ProviderGateway]:::model
        V[VLM / SGLang / 云端服务]:::model
    end

    subgraph CAP[MCP 能力]
        M[mcp_vlnce]:::mcp
        P[MappingSession]:::map
        T[ExploreMapper / MapService / PathFollower]:::map
        D[(maps/scene_id/map_memory.db)]:::store
    end

    subgraph SIM[仿真]
        E[VLNCE HTTP Server]:::sim
        H[Habitat-Sim / Episode 数据]:::sim
    end

    U --> S --> A
    A -->|SkillInput| K
    A -->|Responses API| G
    G -->|Chat Completions| V
    A -->|MCP streamable-http / stdio| M
    M -->|HTTP JSON + base64 RGB-D| E --> H
    M --> P --> T --> D
    S --> R --> J --> W
```

| 模块 | 目录 | 职责 |
| --- | --- | --- |
| Agent 运行时 | `nav_robot_agent/agents/codex/` | Codex SDK 配置、Skills 注入、事件转换、超时与调用预算 |
| 模型适配 | `nav_robot_agent/provider/` | Responses ↔ Chat Completions，工具名路由与 SSE 合成 |
| 运行编排 | `agent_server.py` | 实验页 |
| 公共运行层 | `runner.py`、`run_store.py` | 事件与结果记录、网页运行索引 |
| 导航 MCP | `mcps/mcp_vlnce/` | 仿真客户端、坐标变换、地图会话、自主探索后台任务 |
| 地图算法 | `tools/map/` | 占据栅格、GVD、frontier、路径规划、SQLite 关键帧记忆 |
| 路径跟随 | `tools/path_follow/` | 将连续路径转成闭环离散动作，处理阻挡 |
| 仿真 | `vlnce/` | episode 加载、Habitat-Sim、HTTP API、调试轨迹 |

## 3. 为什么使用 MCP + Skills

MCP 描述“能做什么”，Skill 描述“完成某类任务应按什么顺序做”。系统提示只做身份与意图路由，避免把完整的 VLN、建图和找物流程全部塞进每次请求。

| 用户意图 | Skill | 核心路径 |
| --- | --- | --- |
| 按自然语言到达位置 | `vln-instruction-nav` | 子目标拆解 → RGB 定位 → 图像点导航/离散动作 → 连续规划失败则局部模式直接出动作脱困 → STOP |
| 构建或复用场景地图 | `autonomous-mapping` | 后台自主探索 → 状态轮询 → 几何保存完成后结束 |
| 已有地图找物 | `object-goal-mapped` | POI 检索 → RGB grounding → 3D 反投影 → 规划跟随 |
| 没有地图找物 | `object-goal-unmapped` | 在线建图 → 每个 frontier 停下环视 → VLM 看到目标后接近 |

场景键统一使用 `get_episode_info` 返回的 `map_scene_id`，不能由模型猜测。

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart LR
    classDef prompt fill:#e0e7ff,stroke:#4f46e5,color:#312e81,stroke-width:1.5px
    classDef skill fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:1.5px
    classDef mcp fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px

    P[系统提示：身份 + 路由]:::prompt --> S[按意图注入 Skill]:::skill
    S --> T[按 Skill 顺序调用 MCP]:::mcp
    T --> F[观测 / 动作 / 地图反馈回到 Agent]:::mcp
```

## 4. 一次 VLN 运行的时序

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "actorBkg": "#dbeafe",
    "actorBorder": "#2563eb",
    "actorTextColor": "#1e3a8a",
    "signalColor": "#334155",
    "noteBkgColor": "#fef3c7",
    "noteBorderColor": "#d97706",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
sequenceDiagram
    autonumber
    participant C as CLI
    participant E as VLNCE Server
    participant M as mcp_vlnce
    participant A as CodexAgent
    participant V as VLM
    C->>E: health / reset(episode_id)
    C->>M: 启动或复用 MCP
    C->>A: instruction + Skill + MCP URL
    loop 直到完成、超时或预算耗尽
        A->>V: 历史消息 + 工具定义 + 图像
        V-->>A: 文本或工具调用
        A->>M: observation / action / map / path 工具
        M->>E: 必要时读取观测或执行动作
        M-->>A: RGB、位姿、地图或执行反馈
    end
    C->>E: status
    E-->>C: done、goal predicate、距离、步数
    C->>C: 写 result.json，success=done && goal predicate
```

Agent 文本成功与导航成功是两个字段：`agent_success` 表示 Agent 是否正常结束，`success` 表示仿真目标是否完成。评测字段只由 runner 读取，不通过导航工具暴露给 Agent。

## 5. 模型网关

`ProviderGateway` 在本机随机端口暴露 `/v1/responses`，上游请求 `{provider-url}/chat/completions`。

- 将 Codex 的 system/developer 消息合并为单个前导 system 消息。
- 将 MCP namespace 工具展开为 Chat function，并保留名称到 MCP 路由的映射。
- 支持结构化 tool calls，以及 Qwen/Hermes `<tool_call>` 文本解析。
- 上游非流式返回后，合成 Codex 所需的 Responses SSE，最后发送 `response.completed`。
- VLN 模式把 `allow_model_request` 作为请求守卫，按实际上游调用次数执行预算。

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart LR
    classDef agent fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px
    classDef gw fill:#fce7f3,stroke:#db2777,color:#9d174d,stroke-width:1.5px
    classDef model fill:#fdf2f8,stroke:#be185d,color:#9d174d,stroke-width:1.5px

    A[Codex Responses 请求]:::agent --> G[ProviderGateway]:::gw
    G --> B[合并 system 消息 / 展开 MCP 工具]:::gw
    B --> U["POST {provider-url}/chat/completions"]:::model
    U --> S[合成 Responses SSE]:::gw
    S --> A2[Codex 收到 response.completed]:::agent
```

## 6. 状态、并发与持久化

- 一个 `mcp_vlnce` 进程持有一个 `MappingSession`，地图、路径跟随与自主探索共享同一状态。
- 自主探索运行期间禁止并发离散动作或路径跟随。
- 网页服务一次只运行一个 Agent turn，完成后网页与 MCP 不退出。
- 每次 Agent turn 有独立 `EventBus`；控制台和 JSONL 订阅者互不影响。
- `RunReader` 增量读取 JSONL，网页通过轮询或 SSE 获取投影后的状态。
- `runs/` 保存提示、Skill 哈希、工具轨迹和结果；`maps/` 保存跨运行复用的场景地图。

## 7. 进程与端口

| 默认端口 | 服务 | 生命周期 |
| --- | --- | --- |
| 18765 | VLNCE HTTP | 由启动脚本管理 |
| 8767 | `mcp_vlnce` streamable-http | 通常常驻 |
| 8768 | 地图调试网页 | 随 MCP 启动 |
| 8765 | Agent 实验页 | 常驻或按命令运行 |

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "lineColor": "#64748b",
    "fontFamily": "ui-sans-serif, system-ui, sans-serif"
  }
}}%%
flowchart LR
    classDef p fill:#e0e7ff,stroke:#4f46e5,color:#312e81,stroke-width:1.5px
    classDef s fill:#ffedd5,stroke:#ea580c,color:#9a3412,stroke-width:1.5px
    classDef m fill:#d1fae5,stroke:#059669,color:#065f46,stroke-width:1.5px
    classDef d fill:#ccfbf1,stroke:#0d9488,color:#115e59,stroke-width:1.5px

    W[":8765 实验页"]:::p --> MCP[":8767 mcp_vlnce"]:::m
    MCP --> SIM[":18765 VLNCE HTTP"]:::s
    MCP --> DBG[":8768 地图调试"]:::d
```

停止脚本只停止 pidfile 对应的进程；不要用它替代模型服务的停止流程。
