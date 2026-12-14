---
name: object-goal-unmapped
description: >-
  Find an object without a persisted scene map by frontier exploration with a
  visual check at every stop. Use when the user asks to find an object and
  map_status shows no map.
---

# Object-Goal (Unmapped)

Search for a named object when the scene has no saved map. Explore like mapping,
but stop at the start pose and at **every** frontier, then inspect RGB with VLM
before moving on.

Match the requested Matterport3D ObjectNav category exactly. Use the category
glossary below. A nearby lookalike from another category is **not** the target.

## Coordinates / actions

Same Habitat discrete actions and `start_baselink` pose as VLN:
MOVE_FORWARD 0.25 m, TURN_LEFT/RIGHT ±15°.
Image grounding uses **[0,1000]** coords, not raw pixels.

## Preconditions

1. `get_episode_info` → use `map_scene_id`.
2. `map_status(map_scene_id)`.
   - If `exists=true`, this is mapped search: `load_map` and follow object-goal-mapped.
   - If `exists=false`, continue here.
3. `ensure_mapping(map_scene_id)` to create the online occupancy/GVD map.
4. Do **not** call `start_autonomous_mapping`. That job explores without pausing
   for a target check.

## Category glossary (MP3D ObjectNav)

Habitat MP3D ObjectNav uses 21 Matterport3D categories. Success is judged
against instances of **that exact category**, within 1 m of the object or one
of its viewpoints. Everyday synonyms do not merge categories.

Seating lookalikes, kept separate:

- `chair`: chair, dining/office/desk/swivel chair, armchair, sofa chair,
  lounge/easy chair, recliner, highchair, beanbag. A sofa chair is a chair.
- `sofa`: sofa, couch, loveseat, sofa set, L-shaped or circular sofa.
- `stool`: stool, ottoman, footstool, footrest.
- `seating`: bench, dining/piano/shower/stone/sauna/spa bench, pew,
  window seat, generic seat, pouffe. **Not** sofa, chair, or stool.
- `cushion`: cushion, pillow, throw pillow. A cushion on a sofa is cushion,
  not the sofa.

Other categories:

- `table`: table, desk, dining/coffee/end/side table, stand, vanity, altar.
  A workbench is a table. Nightstand is `chest_of_drawers`.
- `picture`: picture, painting, photo, poster, picture frame, wall art.
- `cabinet`: cabinet, cupboard, closet, kitchen/bath/file/medicine cabinet.
- `bed`: bed, bed frame, headboard, massage bed.
- `chest_of_drawers`: dresser, chest of drawers, nightstand, drawers.
- `plant`: plant, potted plant, flowers, tree, bush, grass.
- `sink`: sink, washbasin, basin.
- `toilet`: toilet, bidet, commode.
- `towel`: towel, paper towel.
- `tv_monitor`: TV, monitor, display. Whiteboard / bulletin board also map here.
- `shower`: shower, showerhead. Shower curtain is not the shower.
- `bathtub`: bathtub, tub.
- `counter`: counter, countertop, kitchen counter, kitchen island.
- `fireplace`: fireplace, mantel.
- `gym_equipment`: treadmill, exercise bike, weights, weight bench,
  exercise machine/mat. A weight bench is gym equipment, not `seating`.
- `clothes`: clothes, clothing, coat, hat, dress, robe.

If the visible object belongs to a different category, keep searching.

## Search loop

1. `get_observation`. If the target category is clearly visible, go to **Approach**.
2. `scan_in_place` at the current pose. Inspect **every** returned RGB view.
   If any view shows the target category, remember that view's `yaw_deg` and go to **Approach**.
3. Otherwise call **one** `explore_next_frontier`. It walks to a single frontier,
   stops, scans, and returns the scan RGB views.
4. Inspect every returned scan image before any further motion.
   - Target category visible → **Approach**. Do not keep exploring.
   - Only a lookalike of another category, or target absent → call `explore_next_frontier` again.
5. If `explore_next_frontier` returns `stop_reason=no_frontier` or
   `unreachable_or_skipped`, scan once more if the last action was not a scan.
   If the target is still unseen, report that it was not found.
6. If a frontier is unreachable (`reachable=false`), call `explore_next_frontier`
   again; that failed frontier is skipped automatically.
7. If planning/follow fails repeatedly, use a short `MOVE_FORWARD` / `TURN_*`
   burst toward open space, then `scan_in_place` and resume the loop.
   Keep turns ≤4 per burst and ≤~90° without MOVE_FORWARD.

## Approach

1. If the target was seen in a scan view that is not the current heading,
   call `face_yaw(yaw_deg)` with that view's map-frame `yaw_deg` unchanged, then `get_observation`.
   Left of the scan-start heading has a larger yaw (`side_from_scan_start=left`); right has a smaller yaw.
2. Center the object with tiny turns if needed.
3. Ground **open floor in front of** the object:
   ```
   Grounding: [{"point_2d": [x, y], "label": "<object> floor"}]
   ```
   Then `navigate_to_image_point(u=x, v=y, follow=true)` with the same numbers.
   Never click the object body, wall, or furniture.
4. If the object is already close, use short `MOVE_FORWARD` instead.
5. While the target stays visible, keep approaching until it is immediately
   in front and as close as the view still allows. Do not STOP from across the room.
6. `get_observation` to confirm the object of the requested category is immediately in front.
7. STOP / report success only after that confirmation. Do not claim success from a weak guess,
   and do not STOP at a lookalike of another category.

## Rules

- Call `get_pose_history` to inspect walked poses and recent left/right turns
  (`recent_turn`: left = yaw increased, right = yaw decreased).
- After arriving at a frontier, always inspect the returned images before the next `explore_next_frontier`.
- Seeing the requested category ends exploration; approach it instead of visiting more frontiers.
- A sofa, chair, or stool does not satisfy `seating`. Keep searching for a bench, pew, window seat, or other `seating` instance.
- Blocked ≠ found. If MOVE_FORWARD stalls, turn toward open space.
- Reply briefly; prioritize sensing and acting.
