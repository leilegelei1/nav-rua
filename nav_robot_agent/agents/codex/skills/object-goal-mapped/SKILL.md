---
name: object-goal-mapped
description: >-
  Find an object using an existing scene map and keyframe POIs. Use when the map
  exists and the user asks to find / locate / whether you have seen an object.
---

# Object-Goal (Mapped)

Agentic memory search over map keyframes, then plan/follow to the object.

Match the requested Matterport3D ObjectNav category exactly:

- `chair`: chairs, armchairs, sofa chairs, office chairs, beanbags. Not sofas.
- `sofa`: sofa, couch, loveseat. Not chairs or benches.
- `stool`: stool, ottoman, footstool.
- `seating`: bench, pew, window seat, generic seat, pouffe. Not sofa, chair, or stool.
- `cushion`: cushion or pillow, not the furniture under it.
- `table` includes desks; `chest_of_drawers` includes dressers and nightstands;
  `counter` includes countertops and kitchen islands; `tv_monitor` includes TVs and monitors.
- Other labels keep their usual meaning: `picture`, `cabinet`, `bed`, `plant`,
  `sink`, `toilet`, `towel`, `shower`, `bathtub`, `fireplace`, `gym_equipment`, `clothes`.

A POI or visible object of a different category is not a match.

## Preconditions

1. Resolve map key via `get_episode_info` → use `map_scene_id` (not episode_id).
2. `map_status(map_scene_id)` — if missing, switch to autonomous-mapping or object-goal-unmapped.
3. `load_map(map_scene_id)`.

## Workflow

1. `search_kf_poi("<object>")` first (e.g. `电视` / `tv`). The tool returns a
   page of `{id, key_pois}` and does **not** pre-filter by string match.
   Do **not** dump keyframes with `list_all_kf_poi()`.
2. **You** choose the matching `id`s from `key_pois`.
   - Match the object category by meaning: 电视 / 显示器 / tv are the same target;
     沙发 is not 椅子.
   - A listed object name is enough. Do not require the query string to appear verbatim.
   - Do NOT guess from room context. `key_pois` is only object names.
   - If `has_more` is true and this page has no match, call again with `offset`
     set to the next page. Do not sample random ids.
   - If `total=0`, say the object is not in memory and stop.
3. `get_kf_content([matched_ids])` to read the spatial description and confirm.
4. For the best match: `get_kf_rgb(kf_id)` and visually ground the object center
   with VLM **[0,1000]** coords `(u, v)` (not raw pixels).
5. Navigate: call `navigate_to_keyframe_point(kf_id, u, v)` directly — it
   defaults to `update_map=false` and aligns the heading to the object.
   `get_point3d_from_kf(kf_id, u, v)` remains available only if you need to
   inspect 3D coordinates without moving.
6. If the move fails or is blocked, try another matched keyframe, re-ground
   `(u, v)`, or approach step by step with
   `navigate_to_image_point(u, v, view_index=i)`.
7. `get_observation` (all panoramic views when available) to verify the object;
   if still far, approach closer via `navigate_to_image_point(u, v, view_index=i)`
   before calling `STOP`. Report success or residual uncertainty.

## Rules

- Grounding `(u,v)` is your job from the RGB image in **[0,1000]**; MCP denormalizes + unprojects.
- Prefer the keyframe whose `key_pois` name the target category, including clear synonyms.
- If depth/unprojection fails, try another matched keyframe; do not invent coordinates.
- Call `get_pose_history` to inspect walked poses and recent heading changes
  while approaching the object.
- Keep answers in the user's language; be explicit when memory has no match.
