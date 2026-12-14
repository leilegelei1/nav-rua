---
name: autonomous-mapping
description: >-
  Build or reuse a per-scene occupancy/GVD map via MCP. Use when the user asks
  to explore, map, or build a map for a scene, or when map_status shows no map.
---

# Autonomous Mapping

One scene stores exactly one map under `NAV_ROBOT_MAP_ROOT/<scene_id>/`.

**You are a supervisor, not a mapper.** Do NOT manually loop frontiers / follow_path /
execute_action for ordinary mapping. Kick off the background job and poll status.

## Workflow

1. Resolve map key: call **`get_episode_info`** and use **`map_scene_id`**
   (e.g. `zsNo4HB9uLZ`). Context `scene_id=...` is only a fallback.
   Do **not** invent `scene_1` / `apartment_001`, and do **not** use raw episode_id
   when `map_scene_id` is present.
2. Call **`start_autonomous_mapping(map_scene_id)`** once.
   - Job **resumes** an existing scene map (same map frame) or creates one, then explores.
   - If it returns `running=true` / `status=queued|running`, continue to step 3.
   - Only use `force_remap=true` when the user explicitly wants a wipe/rebuild.
3. Poll **`get_autonomous_mapping_status`** every ~10–20 seconds (brief reply between polls).
   - Read `phase`, `actions`, `legs`, `frontiers`, `message`, `stop_reason`.
   - Also read VLM fields: `keyframe_count`, `vlm_done_count`, `vlm_pending_count`,
     `vlm_complete` (informational only).
   - **Exit as soon as `running=false` / `status=done|failed|cancelled`.**
     Geometry save finishes first; VLM drain (if any) must **not** keep you polling.
   - If you see `stop_reason` set and `result.save` / “geometry saved” even while
     `phase=vlm_drain`, treat mapping as done for the user and **stop** (do not wait
     for all keyframe VLM).
4. When done:
   - `status=done` → report `stop_reason`, actions/legs, frontiers,
     `vlm_done_count/keyframe_count` if present, and `result.save` paths. Then **end**.
     - `stop_reason=no_frontier` means the explorer found no more frontiers
       (map may still be incomplete if LOS params were too strict — say what the
       status reported, do not invent coverage).
     - `stop_reason=unreachable_frontiers` means frontiers remain but none are
       reachable on the GVD; mapping stopped instead of spinning in place.
     - `stop_reason=max_actions` / `max_legs` means **budget stop** (map may still have frontiers; say so — do not claim 建完了).
     - If `vlm_complete=false` / `vlm_pending_count>0`, note VLM may still catch up
       in the background; do **not** keep polling for it.
   - `status=failed` → report `error` and end.
   - `status=cancelled` → say mapping was cancelled and end.
   - Do **not** call `save_map` yourself; the job already saves.
5. Only use `force_remap=true` if the user explicitly asks to rebuild an existing map.
6. Use `stop_autonomous_mapping` only if the user asks to stop.

## Rules

- Do **not** call `start_mapping` + frontier/follow loops yourself for 「开始建图」.
- Do **not** invent geometry or claim the map is finished while `running=true`.
- Low-level tools (`follow_path`, `get_frontiers`, …) are for debugging / special cases only.
- Keep replies short while polling.
