# MCP servers

Top-level import name stays `mcp_vlnce` (see `pyproject.toml` `where = ["mcps"]`).

```text
mcps/
  mcp_vlnce/        # VLN-CE + mapping / path_follow / KF POI tools
```

```bash
python -m mcp_vlnce --transport streamable-http --port 8767 --map-root maps
```

## mcp_vlnce tools

**VLN：** `get_instruction` / `get_observation` / `execute_action(s)` / `save_keyframe` / `get_memory` / `return_to_keyframe`

**Map：** `map_status` / `load_map` / `start_mapping` / `update_map` / `get_frontiers` / `plan_to_frontier` / `plan_to_pose` / `save_map` / `close_mapping`

**Autonomous mapping (background job):** `start_autonomous_mapping` / `get_autonomous_mapping_status` / `stop_autonomous_mapping`

**Path：** `follow_path` / `get_local_waypoints`（局部地面候选与脱困动作）

**Unmapped object search：** `scan_in_place` / `explore_next_frontier` / `face_yaw`

**Object memory：** `list_all_kf_poi` / `get_kf_content` / `get_kf_rgb` / `get_point3d_from_kf`

Scene maps live at `NAV_ROBOT_MAP_ROOT/<scene_id>/map_memory.db` (default root `maps`).
