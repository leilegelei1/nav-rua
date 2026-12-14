# 文档索引

本目录主要说明导航方案：Agent 如何按意图选 Skill，MCP 如何封装观测、建图、规划与记忆，以及四类任务的执行路径。

## 方案

- [方案总览](approach.md)：分层职责、四类任务、评测判定
- [总体架构与运行流程](architecture.md)：组件关系、VLN 时序、模型网关
- [任务与 Skill 路由](skills_mcp_routing.md)：系统提示、Skill 选择、MCP 能力边界
- [建图、路径跟随与找物](mapping_and_object_goal.md)：地图表示、探索、规划跟随、有图 / 无图找物

## 使用

- [运行说明](running.md)：Agent / VLNCE 安装、启动实验页、环境变量、Docker
- [Colab 运行](colab.md)：在 Google Colab 上安装并启动实验
- [数据格式](data.md)：仓库目录、episode、场景地图、运行与批量评测记录

阅读顺序建议：方案总览 → 架构 → Skill 路由 → 建图与找物。需要跑通实验时再看运行说明与数据格式。
