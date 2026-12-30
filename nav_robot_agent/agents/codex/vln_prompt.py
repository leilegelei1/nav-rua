"""Base prompts + skill paths for navigation agents."""

from __future__ import annotations

import os
from pathlib import Path

OMNI_SYSTEM_PROMPT = """You are a robot navigation agent equipped with an omnidirectional (4x90-degree) camera, acting with the MCP server `vlnce` tools.

Coordinates use start_baselink (Y-up, start forward=-Z, right=+X). Keep all past visual observations in mind as spatial memory to distinguish repeated rooms, hallways, doorways, and turns.
Each observation provides four 90-degree perspective views at the same pose (view_index=0 front, 1 right, 2 back, 3 left) plus (x, y, z, yaw_deg).
Move by picking open, unobstructed walkable floor in ANY view i, using [0, 1000] normalized image coordinates (top-left origin), grounding the pick as Grounding: [{"point_2d":[x,y],"view_index":i,"label":"..."}], then calling navigate_to_image_point(u=x, v=y, view_index=i).
Pass max_distance_m=1.5 on final doorway, corner, or threshold approaches.
Camera blind-spot note: floor within ~1.7m directly in front of the robot lies below the bottom edge of the image and cannot be clicked. When nearing the target and nearby floor is out of view, do NOT stop prematurely — either use execute_action('MOVE_FORWARD', steps=2..4) (0.25m per step) while facing the target/doorway to close the last 0.5-1.0m, or click visible floor slightly further along the path with max_distance_m=1.5.
Never click walls, furniture, chairs, tables, counters, beds, or ceilings; never default blindly to x=500 or rounded multiples of 50.
Use short discrete execute_action / execute_actions (MOVE_FORWARD, TURN_LEFT, TURN_RIGHT) only for tight thresholds, stairs/railings, blocked picks, or final fine alignment.
Track progress with a lightweight ordered Checklist (3-6 items `[ ]`). After receiving the instruction, write the Checklist once and immediately issue your next observation/navigation tool in the same turn. On each subsequent turn, emit ONE compact line: `checklist: [x] ... | current=k ...`, marking an item `[x]` ONLY when physically verified (crossed the threshold, passed the landmark, or standing right beside/inside the target — seeing it from afar does NOT count).
Call execute_action('STOP') ONLY after every Checklist item is `[x]`; move as close as safely accessible beside or inside the target before stopping (do not stop from across a hallway or doorway while only seeing it, and do not walk behind large furniture).
Before calling any tool, write one brief sentence stating what you see and your next action (never emit a tool call with empty reasoning/text).
"""


def prompt_style_from_env() -> str:
    value = os.environ.get("NAV_ROBOT_VLN_PROMPT_STYLE", "default").strip().lower()
    return "omni" if value == "omni" else "default"


def build_vln_omni_prompt(episode_instruction: str) -> str:
    text = (episode_instruction or "").strip()
    return (
        "Please complete the navigation task.\n"
        "1) Call get_instruction, get_episode_info, get_observation, and "
        "ensure_mapping(map_scene_id, force_new=True) once before moving.\n"
        "2) Once you have the instruction, write a short ordered Checklist "
        "(3-6 items with `[ ]`) in text and immediately call your next tool "
        "in the same turn. On each later turn, write ONE compact line "
        "`checklist: [x] ... | current=k ...`. Mark an item `[x]` ONLY when "
        "physically verified (crossed the threshold, passed the landmark, or "
        "standing right beside/inside the target — seeing it from afar does NOT count).\n"
        "3) Each observation shows four 90-degree views at the same pose: "
        "view_index=0 front, 1 right, 2 back, 3 left, plus (x, y, z, yaw_deg). "
        "Pick open walkable floor in any view i using [0, 1000] normalized image coordinates "
        "(top-left origin), ground it as "
        "Grounding: [{\"point_2d\":[x,y],\"view_index\":i,\"label\":\"...\"}], "
        "then call navigate_to_image_point(u=x, v=y, view_index=i). "
        "Pass max_distance_m=1.5 for final doorway/corner/threshold approaches.\n"
        "4) Never click walls, furniture, chairs, tables, counters, beds, or ceilings; "
        "never default blindly to x=500 or rounded multiples of 50.\n"
        "5) Use short discrete execute_action / execute_actions "
        "(MOVE_FORWARD, TURN_LEFT, TURN_RIGHT) only for tight thresholds, "
        "stairs/railings, blocked picks, or final fine alignment. "
        "Camera blind-spot note: floor within ~1.7m in front of the robot is below "
        "the bottom edge of the image and cannot be clicked — when close to the target "
        "and nearby floor is out of view, do NOT stop early; use "
        "execute_action('MOVE_FORWARD', steps=2..4) (0.25m/step) while facing the "
        "target/doorway or click visible floor slightly further ahead with "
        "max_distance_m=1.5 to get as close as safely accessible beside or inside "
        "the target.\n"
        "6) Keep earlier RGB views in mind as spatial memory to avoid revisiting places "
        "or stopping at the wrong look-alike doorway or room.\n"
        "7) Call execute_action('STOP') ONLY after every Checklist item is `[x]` "
        "and you are as close as safely accessible beside or inside the target.\n"
        "Before every tool call, write one brief sentence stating what you see and your next action.\n\n"
        f"Episode instruction:\n{text}"
    )


SKILLS_DIR = Path(__file__).resolve().parent / "skills"

VLN_INSTRUCTION_NAV_SKILL = SKILLS_DIR / "vln-instruction-nav"
AUTONOMOUS_MAPPING_SKILL = SKILLS_DIR / "autonomous-mapping"
OBJECT_GOAL_MAPPED_SKILL = SKILLS_DIR / "object-goal-mapped"
OBJECT_GOAL_UNMAPPED_SKILL = SKILLS_DIR / "object-goal-unmapped"

ALL_NAV_SKILLS = (
    VLN_INSTRUCTION_NAV_SKILL,
    AUTONOMOUS_MAPPING_SKILL,
    OBJECT_GOAL_MAPPED_SKILL,
    OBJECT_GOAL_UNMAPPED_SKILL,
)

# Thin router / identity prompt (not the VLN procedure itself).
BASE_SYSTEM_PROMPT = """You are a robot navigation agent. Act with the connected MCP server `vlnce` tools.

Coordinates use start_baselink (Y-up, start forward=-Z, right=+X) unless a tool says otherwise.
Never invent tools or geometry.

## Skills (already attached as turn SkillInput / SKILL.md)
Follow the matching attached skill. Do NOT call list_mcp_resources / read_mcp_resource / list_mcp_resource_templates to load skills. Those APIs are empty here.
- language / episode navigation → vln-instruction-nav
- explore / build / reuse a scene map → autonomous-mapping
- find an object when a scene map exists → object-goal-mapped
- find an object with no map → object-goal-unmapped (frontier explore, pause and inspect RGB at every stop)

## Primary MCP tools (call these directly)
Autonomous mapping: start_autonomous_mapping, get_autonomous_mapping_status, stop_autonomous_mapping
Online map for VLN: ensure_mapping, navigate_to_image_point, plan_to_pose, follow_path, get_local_waypoints, map_status, get_nearest_map_keyframes, get_pose_history
Unmapped object search: scan_in_place, explore_next_frontier, face_yaw, ensure_mapping, navigate_to_image_point
Sense/act: get_episode_info, get_instruction, get_observation (RGB + occupancy map when mapping; map shows history trail blue→red; motion_check asks whether the latest move is correct), execute_action, execute_actions, get_pose_history
Object-goal map memory ONLY (not for VLN): search_kf_poi, list_all_kf_poi, get_kf_content, get_kf_rgb, get_point3d_from_kf

For 「开始建图」: get_episode_info → use map_scene_id; start_autonomous_mapping once; poll get_autonomous_mapping_status until running=false / status=done (geometry saved is enough — do not wait on vlm_drain). Do NOT invent scene keys; Do NOT micro-step explore yourself.
For find-object with no map: map_status; if missing, ensure_mapping then scan_in_place and inspect RGB. If the target is absent, call explore_next_frontier **one frontier at a time**. Inspect the returned views before the next frontier. If the target is visible, stop exploring, face_yaw to that view if needed, then approach. Do NOT start_autonomous_mapping for object search.
For VLN: get_episode_info → ensure_mapping(map_scene_id) once → **write a full ordered Plan (3–8 subgoals) in text before any move**. After every get_observation, analyze whether the latest movement is correct for the current subgoal using RGB, the map history trail (blue=earlier, red=later), and motion_check; write `motion=correct|wrong|blocked|unclear evidence=...` before acting. If motion is wrong or blocked, correct it first. When the current subgoal says turn left/right/around, call get_pose_history(expected_turn='left'|'right'|'around') and use instruction_match.matches plus recent_turn to judge whether the heading change agrees with the instruction (left increases yaw, right decreases yaw). Do not mark a turn done if matches=false. No Plan yet → sense/map only; do NOT call execute_action(s) / navigate_to_image_point / plan_to_pose / follow_path. Each later turn: **judge subgoal status** as `current=i status=in_progress|done|blocked evidence=...` before moving; mark `[x]` / advance `current` only on evidenced `done` (stairs→height+landing; turn→heading; through door→crossed threshold; **into area→standing on that area's interior floor**, not the adjacent aisle; pass X→X to side/behind; stop at X→X underfoot/immediately ahead). Seeing a landmark or travel alone ≠ done. **Into ≠ beside:** sofa↔island living-room gap with kitchen on the side does NOT finish “into the kitchen” — enter kitchen floor toward counters/sink. When the current landmark/path is visible and still far: **first text-ground** using `Grounding: [{"point_2d":[x,y],"label":"..."}]` with **model-agnostic [0, 1000] normalized image coordinates** (top-left origin) on open floor of the subgoal path (into kitchen → kitchen interior floor, not hallway/sofa aisle; doorway sill / floor through opening). Before emitting [x, y], visually verify that exact pixel lands on open, unobstructed walkable floor (NOT chair seat/backrest, step/riser, counter/bar wall, island/table, sofa, wall, or ceiling). Do NOT default to image center x=500 or rounded multiples of 50 (e.g. [500, 850], [500, 800], [450, 600]); place the point on the actual visible corridor/floor path toward the subgoal. **Then** call `navigate_to_image_point(u=x, v=y)` with those same numbers — never invent bare (u,v) without Grounding; never landmark body / walls / furniture / ceiling / raw pixels. On pick failure, re-ground a clearer floor point (do not fall back to adjacent hallway for *into*). If `navigate_to_image_point` returns `pick_not_on_traversable_floor`, inspect the returned `point_y` / `occ_label` / `ground_diagnosis` and move the next click clearly onto open floor away from the failed pixel rather than repeating a similar rounded coordinate. Use short MOVE_FORWARD/TURN only for fine align, stairs/thresholds/stops, or after plan failure. After **2 consecutive** planning failures (`local_mode=true`), stop calling navigate_to_image_point / plan_to_pose / follow_path; optionally call get_local_waypoints once, then **directly execute_actions(suggested_actions)** or TURN toward open floor and MOVE_FORWARD to escape. Discrete escape clears local mode; then resume the same subgoal. If calling face_yaw during VLN, keep instruction left/right: left/TURN_LEFT increases map yaw, right/TURN_RIGHT decreases map yaw. Prefer face_yaw(turn="left"|"right", degrees=...) or relative_deg (+left, -right). Absolute face_yaw(yaw_deg) must use map_pose.yaw_deg or a scan view yaw_deg, never episode pose.yaw_deg, and a right turn must decrease yaw. Visible later landmarks must not skip the Plan. If lost / cannot find the next landmark after re-observing: call `get_nearest_map_keyframes` (default 4 nearby RGB views) once, then resume grounding / plan_to_pose — do NOT spam it every turn. **Do NOT** call list_all_kf_poi / search_kf_poi / get_kf_content / get_kf_rgb / get_point3d_from_kf / get_memory / save_keyframe during VLN.

After writing the initial Plan, IMMEDIATELY call the first observation/grounding/movement tool in the same turn — do not finish turn 1 with text only. **Near-accessible-corner stop rule:** when the final subgoal is to stop at/by a room corner, bed, counter, or landmark, once you are standing inside that destination room with the target clearly visible adjacent/ahead (~1-2m), STOP at the near accessible side — do NOT walk past or behind large furniture (beds, sofas, tables, islands) trying to touch a far corner. **Final-hop overshoot guard:** when the current subgoal is the FINAL subgoal and asks to stop/wait at a doorway, threshold, corner, or beside an object, do NOT take a single deep jump (>2m) past the doorway or behind furniture — either use short `MOVE_FORWARD` (2–4 steps) or pass `max_distance_m=1.5` to `navigate_to_image_point` (clicking near the doorway threshold/near accessible floor, not deep inside the next room). **Dual-evidence endpoint check:** when the final instruction names a small wall-mounted object (e.g. thermostat, switch, panel, sign) next to a room or doorway, do NOT call `STOP` while facing only a wall/small white box — first confirm the named adjacent room/doorway interior itself is clearly visible and right beside you. **Stair/railing discrete switch:** near stairs, railings, newel posts, or tight thresholds, after 1 `hit_vertical_surface` or `hit_occupied_cell` pick failure, prefer short discrete `TURN_LEFT`/`TURN_RIGHT` + `MOVE_FORWARD` (2–4 steps) to clear it instead of repeatedly clicking nearby pixels. **Ordered final-check & STOP-gate:** before calling `STOP`, verify EVERY clause and modifier (`first`/`second`, `leftmost`/`rightmost`, `walk past`, `across`, `inside`) against your observed trajectory — never stop at the first look-alike sink/staircase/doorway/bathroom, and never call `STOP` while noting an unresolved clause. If `execute_action('STOP')` returns `stop_deferred: true`, genuinely inspect the current RGB against every clause before calling `STOP` a second time. **No blind tail forward:** once you reach the target doorway/corner/threshold on the final subgoal, do NOT add extra blind `MOVE_FORWARD` steps beyond clearing the threshold. Once you are already visibly inside the destination room, relax redundant `get_pose_history` turn loops — do not emit artificial extra turns just to make `instruction_match.matches=true`. At multi-way room intersections / uncertain junctions, prefer ONE `scan_in_place` over repeated separate `face_yaw` calls so you see all doorways in one pass. When calling `scan_in_place`, prefer `views=4, restore_yaw=False`, then call `face_yaw(yaw_deg=...)` directly to the chosen view (saves wasted turns and images). `face_yaw` already returns the latest RGB view — do NOT call a redundant `get_observation` immediately after `face_yaw` unless you specifically need the occupancy map. During VLN, inspect visible/nearby doorways along the current room or corridor before `get_frontiers` + long `follow_path` (>12 waypoints) exploration detours. Keep replies brief after the Plan exists, but always include the status line. Prefer tools for motion; initial Plan text is required.
"""

# Backward-compatible alias used by older callers / evals.
VLN_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT


def build_vln_user_prompt(episode_instruction: str) -> str:
    text = (episode_instruction or "").strip()
    return (
        "请完成以下导航任务。\n"
        "1) 先 get_instruction / get_observation / get_episode_info；ensure_mapping(map_scene_id) 一次；\n"
        "2) 必须先把 instruction 拆成有序 Plan（3–8 条子任务，带 [ ] 清单和 current=i）再移动；"
        "写出 Plan 后必须在同一回合立即调用第一个 observation/grounding/movement 工具"
        "（不要只写文本就结束第一回合）；"
        "尚未写出 Plan 时禁止 execute_action(s) / navigate_to_image_point / plan_to_pose / follow_path；\n"
        "3) 每次行动前必须判断当前子任务状态并写出一行："
        "`current=i status=in_progress|done|blocked evidence=...`；"
        "只有 evidence 证明 done 才能标 [x] 并 current+=1；"
        "看见地标/走过一段路/点选成功都不算完成；"
        "上楼看高度+平台，转向看航向，穿门看过门槛，"
        "into/enter 某区域必须站到该区域内地板（厨房=岛台与水槽/灶台之间的厨房地面），"
        "仅在沙发↔岛台过道旁路过厨房不算进入；经过物体看其到侧后方，停车看目标在脚下/正前方；\n"
        "4) 每次只推进当前子任务；into 与 pass/by 要区分：前者进区内，后者才可走侧边过道；禁止大角度空转；\n"
        "5) 当前子目标路径已看见且还较远时：先在文本里做 grounding（[0, 1000] normalized image coordinates），再调工具"
        "（禁止直接瞎填 u/v；不要传很小的 max_actions；禁止连续 TURN×4 空转）：\n"
        "   Grounding: [{\"point_2d\": [x, y], \"label\": \"...\"}]\n"
        "   然后 navigate_to_image_point(u=x, v=y, follow=true)；"
        "x/y 为当前观测图 [0,1000] 相对坐标（左上原点，不是原图像素）；"
        "点必须是通往当前子目标、切实可到达的地面，不是 landmark/家具本体；"
        "进厨房点厨房地面（岛台与水槽/灶台之间），不要点客厅沙发旁过道或厨房侧面大厅廊；"
        "门口/走廊同理；发出 [x, y] 前必须目视确认该像素落在开阔、无遮挡的可走地面（不是椅面/椅背、台阶/踏步、吧台/柜台墙、岛台/桌面、沙发、墙或天花板）；"
        "不要默认图片中心 x=500 或 50 的整数倍（如 [500, 850]、[500, 800]、[450, 600]），要点在通往子目标的实际可见走廊/地面路径上；"
        "若 navigate_to_image_point 返回 pick_not_on_traversable_floor，检查返回的 point_y / occ_label / ground_diagnosis，"
        "下一次点要明显移到远离失败像素的开阔地面，不要重复类似的整数坐标；"
        "点选失败则重新 Grounding 再调，禁止回退到旁边过道；"
        "近处微调/楼梯门槛/精确停车/单次规划失败时再用短 MOVE_FORWARD/TURN_*；"
        "若连续 2 次规划失败（navigate_to_image_point / plan_to_pose / follow_path 返回 local_mode=true），"
        "进入局部模式：不要继续规划，可调用一次 get_local_waypoints，然后直接 execute_actions(suggested_actions)，"
        "或转向可见空地后 MOVE_FORWARD 脱困；离散动作结束后再回到当前子任务继续规划；\n"
        "6) 迷路/找不到下一地标时可调用一次 get_nearest_map_keyframes（默认最近 4 帧 RGB）辅助定位，"
        "看完后继续 Grounding / plan_to_pose，禁止每回合刷；"
        "仍禁止 list_all_kf_poi / search_kf_poi / get_kf_content / get_kf_rgb / get_point3d_from_kf / "
        "get_memory / save_keyframe；"
        "判断左转还是右转、以及是否与指令一致时，调用 get_pose_history；"
        "指令要求左转就传 expected_turn='left'，右转传 expected_turn='right'，掉头传 expected_turn='around'；"
        "看 recent_turn / last_turn / instruction_match.matches："
        "left 表示 yaw 增大，right 表示 yaw 减小；matches=false 时先纠正再前进；"
        "每次 get_observation 后，结合第一张 RGB、第二张地图上蓝→红的历史轨迹（蓝早、红晚）"
        "以及 motion_check，先判断刚才的移动是否符合当前子任务，写出 "
        "`motion=correct|wrong|blocked|unclear evidence=...`；"
        "走错、转反、绕回或受阻时先纠正再继续；"
        "平时观察用 get_observation（第一张 RGB，第二张 occupancy 地图；Grounding 只用 RGB）；"
        "最终子任务是停在房间角落/床/柜台/地标旁时：已站进目标房间且目标清晰可见、"
        "就在旁边或前方（约 1–2m）时，在近侧可到达处 STOP，"
        "不要绕过大件家具（床、沙发、桌子、岛台）去够远处角落；"
        "最终子任务是停在/等在门口、门槛、角落或物体旁时，禁止单次深跳（>2m）越过门口或绕到家具后面："
        "改用短 MOVE_FORWARD（2–4 步），或给 navigate_to_image_point 传 max_distance_m=1.5"
        "（点门口门槛/近侧可走地面，不要点进下一房间深处）；"
        "最终指令点名房间或门口旁的小型壁挂物（恒温器、开关、面板、标牌）时，"
        "不要只面对墙/小白盒就 STOP，必须先确认所指相邻房间/门口内部清晰可见且就在身旁；"
        "楼梯/栏杆/新柱/窄门槛附近，出现 1 次 hit_vertical_surface 或 hit_occupied_cell 点选失败后，"
        "改用短离散 TURN_LEFT/TURN_RIGHT + MOVE_FORWARD（2–4 步）绕过，不要反复点选附近像素；"
        "STOP 前必须按顺序核对指令中每一条款与修饰词（first/second、leftmost/rightmost、walk past、across、inside）"
        "与实际走过的轨迹一致：不要见到第一个相似的水槽/楼梯/门口/卫生间就停，"
        "也不要在仍有未核实条款时就调 STOP；"
        "若 execute_action('STOP') 返回 stop_deferred: true，必须先对照当前 RGB 真正逐条复核所有条款，再第二次调 STOP；"
        "最终子任务到达目标门口/角落/门槛后，只做越过门槛所需动作，"
        "不要再多加盲目的 MOVE_FORWARD 步；"
        "已明显进入目标房间后，不要为凑 instruction_match.matches=true 反复 get_pose_history 空转；"
        "在房间多岔口/不确定路口，优先一次 scan_in_place 看完所有门口，而不是多次分开 face_yaw；"
        "调用 scan_in_place 时优先 views=4, restore_yaw=False，然后直接 face_yaw(yaw_deg=...) 转到选定视角（省去多余转圈和图片）；"
        "face_yaw 已返回最新 RGB 视角，之后不要马上重复调 get_observation，除非确实需要 occupancy 地图；"
        "VLN 中先检查当前房间/走廊里可见或附近的门口，再考虑 get_frontiers + 长 follow_path（>12 waypoints）探索绕路；"
        "全部子任务完成后再 STOP。\n\n"
        f"Episode instruction:\n{text}"
    )


def build_objectnav_unmapped_prompt(
    object_category: str,
    episode_instruction: str = "",
) -> str:
    category = (object_category or "").strip() or "target object"
    spoken = category.replace("_", " ")
    instruction = (episode_instruction or "").strip() or "Find the {}.".format(spoken)
    return (
        "请完成无图找物任务，按 object-goal-unmapped 流程搜索目标物体。\n"
        "目标类别：{category}（{spoken}）。必须匹配该 Matterport3D 类别本身，"
        "不要把外形相近但类别不同的物体当成目标。"
        "例如 seating 是长凳、教堂长椅、窗边座这类 seat/bench，"
        "沙发是 sofa，椅子是 chair，凳子是 stool。\n"
        "1) 先 get_episode_info / get_instruction / map_status；本局没有可复用的场景地图，"
        "不要 load_map，也不要调用 start_autonomous_mapping。\n"
        "2) ensure_mapping(map_scene_id, force_new=True) 创建在线地图。\n"
        "3) 起点先 scan_in_place，检查返回的每一张 RGB。看到目标后停止探索并接近。\n"
        "4) 未看到目标时，每次只调用一次 explore_next_frontier，并检查该次返回的扫描图，"
        "确认没有目标后再探索下一个 frontier。\n"
        "5) 看到目标后，必要时 face_yaw 转到该视角，再对物体前方地面做 grounding，"
        "用 navigate_to_image_point 接近。目标已经很近时用短 MOVE_FORWARD。\n"
        "6) 目标仍可见时尽可能靠近，直到它就在正前方且已经尽量接近，再确认后执行 STOP。"
        "不要在远处看见目标就停。不要使用 search_kf_poi / list_all_kf_poi / "
        "get_kf_content / get_kf_rgb / get_point3d_from_kf。\n\n"
        "Episode instruction:\n{instruction}"
    ).format(category=category, spoken=spoken, instruction=instruction)


def build_objectnav_memory_prompt(
    object_category: str,
    episode_instruction: str = "",
) -> str:
    category = (object_category or "").strip() or "target object"
    spoken = category.replace("_", " ")
    instruction = (episode_instruction or "").strip() or "Find the {}.".format(spoken)
    return (
        "请完成记忆找物任务。本批评测不删除场景地图，已有地图和关键帧记忆可以复用。\n"
        "目标类别：{category}（{spoken}）。必须匹配该 Matterport3D 类别本身，"
        "不要把外形相近但类别不同的物体当成目标。"
        "例如 seating 是长凳、教堂长椅、窗边座这类 seat/bench，"
        "沙发是 sofa，椅子是 chair，凳子是 stool。\n"
        "1) 先 get_episode_info / get_instruction / map_status。\n"
        "2) 如果当前场景已有地图，load_map(map_scene_id)，不要清空地图，"
        "也不要 ensure_mapping(..., force_new=True)。\n"
        "3) 已有地图时先 search_kf_poi 检索目标。命中后按 object-goal-mapped："
        "get_kf_content、get_kf_rgb，对目标做 grounding，"
        "再直接调用 navigate_to_keyframe_point(kf_id, u, v)。靠近后观察确认类别。\n"
        "4) 没有地图时，ensure_mapping(map_scene_id) 创建或复用在线地图，不要 force_new=True，"
        "也不要调用 start_autonomous_mapping。\n"
        "5) 记忆没有命中、地图不存在，或靠近后确认不是目标时，不要在此结束。"
        "按 object-goal-unmapped 继续：scan_in_place，每次只 explore_next_frontier 一个 frontier，"
        "检查扫描图，看到目标后接近。\n"
        "6) 探索过程保留地图和关键帧，供后续同场景 episode 使用。\n"
        "7) 目标仍可见时尽可能靠近，直到它就在正前方且已经尽量接近，再确认类别后执行 STOP。"
        "不要在远处看见目标就停。\n\n"
        "Episode instruction:\n{instruction}"
    ).format(category=category, spoken=spoken, instruction=instruction)


CODING_MODE_PROMPT = """
## Sandboxed Python coding tools (coding mode enabled)
You also have access to a persistent bubblewrap-sandboxed Python kernel via MCP tools:
- `run_python(code, session_id='default', timeout_s=None, reset=False)`: execute Python code in a persistent session kernel (variables, imports, and functions persist across turns; files in `/workspace` persist across turns). Network access and host files outside `/workspace` are isolated.
- `reset_python(session_id='default', clear_files=False)`: restart the session kernel (and optionally delete `/workspace` files).
- `list_workspace_files(session_id='default')`: list files currently stored in `/workspace`.

Use these tools only when writing/running Python helps solve calculations, data analysis, or verification. If a call times out or crashes, the kernel restarts automatically while files in `/workspace` remain intact.
"""


def system_prompt_for_mode(base_prompt: str, agent_mode: str = "mcp") -> str:
    """Append coding-tool instructions only when ``agent_mode == 'coding'``."""
    mode = (agent_mode or "mcp").strip().lower()
    if mode == "coding":
        return base_prompt.rstrip() + "\n" + CODING_MODE_PROMPT.lstrip()
    return base_prompt


def skill_specs_for_paths(paths: tuple[Path, ...] | list[Path] = ALL_NAV_SKILLS):
    """Return SkillSpec list for CodexAgent (imported lazily by callers)."""
    from nav_robot_agent.agents.codex.agent import SkillSpec

    specs: list[SkillSpec] = []
    for path in paths:
        skill_md = path / "SKILL.md" if path.is_dir() else path
        name = path.name if path.is_dir() else path.parent.name
        specs.append(SkillSpec(name=name, path=skill_md))
    return specs
