---
name: vln-instruction-nav
description: >-
  Language-instruction VLN in Habitat discrete actions. Use when the user gives
  a navigation instruction / episode instruction to go somewhere (not pure
  object-find with an existing map).
---

# VLN Instruction Navigation

Use connected MCP tools only. Do not invent tools.

## Goal

Follow the episode instruction and navigate to the described location.
STOP only when the named destination (or its clear landmark) is reached / immediately in front of you.
If unsure, keep searching with small corrections — do not STOP early.

## Gate 0 — Plan before any move (mandatory)

Before **any** movement tool (`execute_action`, `execute_actions`,
`navigate_to_image_point`, `plan_to_pose`, `follow_path`, `get_local_waypoints`):

1. Call `get_instruction` + `get_observation` + `get_episode_info`.
2. Call `ensure_mapping(map_scene_id)` once (resume or create).
3. **Output a full ordered Plan in text** (3–8 subgoals from the instruction), e.g.:
   ```
   Plan:
   1. [ ] walk into kitchen area
   2. [ ] pass sink and oven
   3. [ ] go straight into hallway
   4. [ ] turn right into little room
   5. [ ] turn left into bedroom
   6. [ ] stop by corner of the bed
   current=1
   ```
4. If no Plan has been written yet this episode → **do not move**. Sense / map only.
5. **After writing the Plan, immediately call the first observation/grounding/movement
   tool in the same turn** — do not end turn 1 with text only.

Keep the Plan checklist in later turns. Visible landmarks do **not** replace writing the Plan.

## Gate 1 — Subgoal status every turn (mandatory)

After every observation / move burst, **judge the latest movement and the current subgoal before acting again**.
On every `get_observation`, read RGB, the map trail (blue=earlier, red=later), and `motion_check`.
Write the motion line first, then the status line (then tools):

```
motion=correct|wrong|blocked|unclear evidence=<RGB + blue-to-red trail + recent_turn>
```

If `motion=wrong` or `motion=blocked`, correct heading or path before advancing.
Then reply with a one-line status:

```
current=i status=in_progress|done|blocked evidence=<short visual/motion proof>
```

Rules:
1. **Status from evidence, not intent.** Seeing the landmark, a successful click, or
   nonzero displacement alone does **not** mean done.
2. **Mark `[x]` and advance `current` only when `status=done`.** Evidence must match
   the subgoal type, e.g.:
   - stairs up/down → height trend + top/bottom landing (flat floor ahead), not just steps in view
   - turn left/right/around → heading changed ~as asked; next corridor/opening now ahead.
     Call `get_pose_history(expected_turn="left"|"right"|"around")` and require
     `instruction_match.matches=true`. `recent_turn=left` means yaw increased;
     `recent_turn=right` means yaw decreased. If the latest turn went the opposite
     way, correct with `face_yaw(turn=...)` / `TURN_*` before advancing.
     Once the robot is already visibly inside the destination room, relax redundant
     `get_pose_history` turn loops — do not emit artificial extra turns just to make
     `instruction_match.matches=true`.
   - **Near-accessible-corner stop (final subgoal):** when the last subgoal is to stop
     at/by a room corner, bed, counter, or landmark, once you are standing inside that
     destination room with the target clearly visible adjacent/ahead (~1-2 m), STOP at
     the near accessible side — do **not** walk past or behind large furniture (beds,
     sofas, tables, islands) trying to touch a far corner.
   - **Final-hop overshoot guard:** when the current subgoal is the FINAL subgoal and
     asks to stop/wait at a doorway, threshold, corner, or beside an object, do **not**
     take a single deep jump (>2 m) past the doorway or behind furniture — either use
     short `MOVE_FORWARD` (2–4 steps) or pass `max_distance_m=1.5` to
     `navigate_to_image_point` (click near the doorway threshold / near accessible
     floor, not deep inside the next room).
   - **Dual-evidence endpoint check:** when the final instruction names a small
     wall-mounted object (e.g. thermostat, switch, panel, sign) next to a room or
     doorway, do **not** call `STOP` while facing only a wall / small white box —
     first confirm the named adjacent room / doorway interior itself is clearly
     visible and right beside you.
   - **Stair/railing discrete switch:** near stairs, railings, newel posts, or tight
     thresholds, after 1 `hit_vertical_surface` or `hit_occupied_cell` pick failure,
     prefer short discrete `TURN_LEFT`/`TURN_RIGHT` + `MOVE_FORWARD` (2–4 steps) to
     clear it instead of repeatedly clicking nearby pixels.
   - **Ordered final-check & STOP-gate:** before calling `STOP`, verify EVERY clause
     and modifier (`first`/`second`, `leftmost`/`rightmost`, `walk past`, `across`,
     `inside`) against your observed trajectory — never stop at the first look-alike
     sink/staircase/doorway/bathroom, and never call `STOP` while noting an unresolved
     clause. If `execute_action('STOP')` returns `stop_deferred: true`, genuinely inspect
     the current RGB against every clause before calling `STOP` a second time.
   - **No blind tail forward:** once you reach the target doorway/corner/threshold on
     the final subgoal, do **not** add extra blind `MOVE_FORWARD` steps beyond
     clearing the threshold.
   - enter/through doorway → crossed threshold (inside/beyond opening), not only facing the door
   - **into / enter / walk into room-or-area (kitchen, bedroom, closet, …)** → you are
     **inside that area’s floor**, with its fixtures around you — not merely beside it in
     an adjacent aisle. Example: kitchen visible on the side while walking the
     sofa↔island living-room gap = still `in_progress` / wrong path; done only when on
     kitchen floor (between island and counters/sink/oven, or clearly past the island
     into the kitchen work zone).
   - walk to X / stop at X → X (or its clear landmark) immediately ahead / underfoot
   - pass/past / walk by X → traveling alongside is OK; X moves from ahead to side/behind
3. **`in_progress`** → keep acting on the *same* subgoal only.
4. **`blocked`** → small re-align (≤2 turns or 1–2 forward), re-observe; do not skip ahead.
5. Never jump `current` because a later landmark is visible.

## Coordinates / actions

- `get_observation` `pose.yaw_deg` is the **episode-start** heading.
  After `ensure_mapping`, `map_pose.yaw_deg` and scan-view `yaw_deg` are the
  **map-frame** heading. These two yaw values differ whenever the scene map
  was created from another start pose. `face_yaw(yaw_deg)` uses the map frame.
- MOVE_FORWARD 0.25 m; TURN_LEFT / TURN_RIGHT ±15° (12 steps = 180°).
- Instruction left/right and yaw sign must stay consistent:
  - **left / TURN_LEFT increases `yaw_deg`** (+15° per step).
  - **right / TURN_RIGHT decreases `yaw_deg`** (−15° per step).
  - A left turn of about 90° is `face_yaw(turn="left", degrees=90)` or
    `face_yaw(relative_deg=90)`.
  - A right turn of about 90° is `face_yaw(turn="right", degrees=90)` or
    `face_yaw(relative_deg=-90)`.
  - Do **not** pass `map_pose.yaw_deg + 90` for a right turn, and do **not**
    compute the target from episode `pose.yaw_deg`.
  - To face a `scan_in_place` view, pass that view's `yaw_deg` unchanged.
    Scan turns left, so later views are further left of the scan-start heading.
    Use `side_from_scan_start` (`left` / `right` / `ahead` / `behind`) and match
    it to the instruction turn before calling `face_yaw`.
  - After `face_yaw`, check `turned`: `left` means yaw increased, `right` means
    yaw decreased. If that disagrees with the instruction turn, correct before
    moving forward.
- Image points use **model-agnostic [0, 1000] normalized image coordinates**
  (origin = image top-left; x right, y down). Not raw pixels.
- At multi-way room intersections / uncertain junctions, prefer **one** `scan_in_place`
  over repeated separate `face_yaw` calls so you see all doorways in a single pass.
- When calling `scan_in_place`, prefer `views=4, restore_yaw=False`, then call
  `face_yaw(yaw_deg=...)` directly to the chosen view (saves wasted turns and images).
- `face_yaw` already returns the latest RGB view — do **not** call a redundant
  `get_observation` immediately after `face_yaw` unless you specifically need the
  occupancy map.
- During VLN, inspect visible/nearby doorways along the current room or corridor
  before `get_frontiers` + long `follow_path` (>12 waypoints) exploration detours.

## Gate 2 — Ground then navigate (mandatory for image-point moves)

Never invent `(u,v)` inline inside a tool call without a prior grounding line.
When you will use `navigate_to_image_point`, do **two steps in the same turn**:

### Step A — Ground (text only, no tool yet)

Look at the latest `get_observation` **RGB** (first image; second image is the
occupancy/GVD map for topology only — do not ground on it). Emit **exactly one**
normalized-coordinate JSON point target in [0, 1000] (integer coords preferred):

```
Grounding: [{"point_2d": [x, y], "label": "<short floor target>"}]
```

Rules for the point:
1. `0 ≤ x,y ≤ 1000` relative grid on the **current** image.
2. Point at **traversable open floor on the current subgoal path**, not the landmark body.
   - into kitchen → kitchen interior floor (between island and counters/sink/oven), **not**
     the sofa↔island living aisle and **not** the bright hallway past the kitchen.
   - through doorway → sill / floor through the opening.
   - down corridor (only if that is the current subgoal) → corridor floor ahead.
3. **Anti-blind-click (hard):**
   - Before emitting `[x, y]`, visually verify that exact pixel lands on **open,
     unobstructed walkable floor** — NOT chair seat/backrest, step/riser,
     counter/bar wall, island/table, sofa, wall, or ceiling.
   - Do **NOT** default to image center `x=500` or rounded multiples of 50
     (e.g. `[500, 850]`, `[500, 800]`, `[450, 600]`); place the point on the
     actual visible corridor/floor path toward the subgoal.
   - If `navigate_to_image_point` returns `pick_not_on_traversable_floor`, inspect
     the returned `point_y` / `occ_label` / `ground_diagnosis` and move the next
     click clearly onto open floor away from the failed pixel rather than
     repeating a similar rounded coordinate.
4. Optional legacy mark form is OK only if you immediately map it the same way:
   `<|object_ref_start|>...<|object_ref_end|><|box_start|>(x,y)<|box_end|>`
   Prefer the JSON `point_2d` form.

### Step B — Navigate from that grounding

Call the tool with the **same** numbers:

```
navigate_to_image_point(u=<point_2d[0]>, v=<point_2d[1]>, follow=true)
```

(`u` = x, `v` = y.) Omit tiny `max_actions`; let follow run. Do **not** change the
point between Grounding and the tool call. Do **not** skip Step A.

If the tool returns `pick_not_on_traversable_floor` / `reachable=false`:
inspect the returned `point_y` / `occ_label` / `ground_diagnosis` and move the
next click clearly onto open floor away from the failed pixel (do not repeat a
similar rounded coordinate); re-observe or tiny turn, **re-ground** a clearer
floor pixel (new Grounding line), then call again — do **not** silently fall back
to the adjacent hallway/aisle when the subgoal is *into* an area. If this is the
first failure, one re-ground is OK.

## Local mode — consecutive planning failures

`navigate_to_image_point`, `plan_to_pose`, and `follow_path` share one failure
count. A failed pick, unreachable plan, or blocked follow
(`forward_blocked` / `no_progress` / `turn_stuck`) increments it.

After **2 consecutive** failures the tool returns `local_mode=true` and
`suggested_actions`. Enter local mode immediately:

1. Do **not** call `navigate_to_image_point`, `plan_to_pose`, or `follow_path`
   again while `local_mode=true`. Those calls stay blocked until a discrete escape.
2. You may call `get_local_waypoints` once to see numbered nearby floor patches
   and the current `suggested_actions`. Numbers are geometric options, not labels.
3. **Directly output discrete actions to escape.** Prefer
   `execute_actions(suggested_actions)`. Otherwise turn toward visible open floor
   and `MOVE_FORWARD` 1–3 steps. Do not STOP. Do not spin more than ~90° without
   a forward step.
4. After that discrete burst, re-observe and resume Gate 2 for the **same**
   subgoal. A successful discrete escape clears local mode so planning can resume.

## Priority (do not invert)

1. **Instruction / current subgoal first.** Act only for `current=i`
   (e.g. "Exit the bedroom" → **doorway / exit opening**, not bed / interior floor).
   Do not chase a later landmark just because it is visible.
2. **Honor into vs by.** If the subgoal says *into / enter* an area, aim at **interior
   floor of that area** (kitchen floor past/alongside the island toward sink/counters,
   bedroom floor through the doorway). Do **not** treat the adjacent living-room aisle
   (sofa↔island corridor, hallway past the room) as progress for an *into* subgoal.
   Only *pass / walk by* may use the side aisle.
3. **Prefer ground→`navigate_to_image_point` for mid-range progress** once Plan exists
   and the current subgoal path is visible / still meters away (Gate 2). Landmark is for
   aiming only — never ground the landmark body. Budgets like `max_actions` 6–12 cause
   pure spinning; omit / leave default.
4. **Floor-only grounds (hard).** The `point_2d` **must** be traversable ground:
   lower/mid image, empty floor, not wall/furniture/ceiling/person/sky.
5. **Use short discrete bursts** only when: target is already close / need ±15–30°
   centering; stairs / thresholds / precise stop; navigate failed; local-mode escape;
   or only 1–2 steps. Never chain `TURN_*×4` repeatedly without MOVE_FORWARD.
6. Never ground arbitrary open floor deeper into a room you must **leave**.
7. If plan/follow fails once, re-ground or use a short discrete burst. After **2
   consecutive** planning failures, enter **local mode** and directly output
   `execute_actions(suggested_actions)` (or TURN toward open floor then
   `MOVE_FORWARD`) to escape. Do not invent coords. Do not keep retrying the planner.

## Online map

- Call `ensure_mapping(map_scene_id)` once after `get_episode_info` (resume or create).
- Do **not** start autonomous explore / frontier loops for ordinary VLN.
- The occupancy map (second `get_observation` image) draws the **history trail
  from blue (earlier) to red (later)**. Use that trail, RGB, and `motion_check`
  on every observation to decide whether the latest movement is correct.
- Also use MCP `get_pose_history` and the compact `pose_history` for walked
  poses and turns.
- When choosing or checking left vs right, pass the instruction turn as
  `expected_turn`. Trust `instruction_match` over visual guesswork for whether
  the robot already turned the instructed way.

## Hard rules

1. **No Plan → no move.** First movement turn must follow a written Plan.
2. **Exit means go to the opening.** See doorway → point/navigate or turn+forward into it.
   Do not walk toward room interior, bed, or far wall inside that room.
3. **Into ≠ beside.** Walking the sofa–island gap with kitchen on one side does **not**
   complete “into the kitchen”; turn into the kitchen floor and keep going until fixtures
   surround the work zone (or next subgoal like sink/oven is approachable *from inside*).
4. **When the subgoal path is in view and still meters away:** at most 1–2 tiny turns
   to keep it in frame → **Gate 2 Grounding JSON** → `navigate_to_image_point(u,v)`
   with the same `point_2d`. Omit `max_actions`. Floor only. Do not grind many
   discrete MOVE_FORWARD loops instead.
5. **No search spins.** ≤4 turns per burst; ≤~90° without MOVE_FORWARD or re-observe.
   Do not burn the episode on `TURN_LEFT×4` loops before navigating.
6. **After a navigate follow returns**, re-observe and update Gate 1. Do not truncate
   follows with tiny `max_actions` just to "check often".
7. **Blocked ≠ arrived.** Turn toward the subgoal opening, not a random free cell.
8. **Map keyframes only for recovery.** If lost / cannot find the next landmark
   after re-observing, call `get_nearest_map_keyframes` once (default nearest 4
   RGB views), inspect them, then resume Gate 2 / `plan_to_pose`. Do not spam it.
   Still never call `list_all_kf_poi`, `search_kf_poi`, `get_kf_content`,
   `get_kf_rgb`, `get_point3d_from_kf`, `get_memory`, `save_keyframe`.
9. **No bare navigate.** Calling `navigate_to_image_point` without a preceding
   `Grounding: [{"point_2d":[x,y],...}]` line in the same turn is forbidden.
10. **Local mode escape.** After 2 consecutive planning failures, stop planning and
    directly execute discrete actions (`suggested_actions` or TURN + MOVE_FORWARD)
    to get unstuck, then resume the same subgoal.

## Execute loop (after Gate 0)

1. Observe → **Gate 1 status line** → act only if `in_progress` / `blocked` recovery.
2. One active subgoal. No `[x]` / no `current` bump without Gate 1 `done` evidence.
3. If current subgoal path is visible and still far → **Gate 2** (Grounding JSON →
   `navigate_to_image_point`); else small turns to find it, then ground / discrete.
4. After 2 consecutive planning failures, enter local mode and execute discrete
   escape actions before planning again.
5. STOP only when the last subgoal is `done`.
