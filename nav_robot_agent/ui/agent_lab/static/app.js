const meta = document.getElementById("meta");
const episodeInput = document.getElementById("episode-id");
const episodeStatus = document.getElementById("episode-status");
const btnConfirm = document.getElementById("btn-confirm");
const instruction = document.getElementById("instruction");
const btnPast = document.getElementById("btn-past");
const btnGo = document.getElementById("btn-go");
const hint = document.getElementById("hint");
const messages = document.getElementById("messages");
const tools = document.getElementById("tools");
const rgbImg = document.getElementById("rgb-img");
const rgbEmpty = document.getElementById("rgb-empty");
const mapImg = document.getElementById("map-img");
const mapEmpty = document.getElementById("map-empty");
const navPickImg = document.getElementById("nav-pick-img");
const navPickEmpty = document.getElementById("nav-pick-empty");
const navPickMeta = document.getElementById("nav-pick-meta");
const poseCurrent = document.getElementById("pose-current");
const poseTarget = document.getElementById("pose-target");
const poseMetrics = document.getElementById("pose-metrics");
const opennavStatus = document.getElementById("opennav-status");
const opennavStats = document.getElementById("opennav-stats");
const opennavRecent = document.getElementById("opennav-recent");
const opennavHint = document.getElementById("opennav-hint");
const opennavTimeout = document.getElementById("opennav-timeout");
const btnOpenNavStart = document.getElementById("btn-opennav-start");
const btnOpenNavNext = document.getElementById("btn-opennav-next");
const btnOpenNavRestart = document.getElementById("btn-opennav-restart");
const btnOpenNavStop = document.getElementById("btn-opennav-stop");
const objectnavStatus = document.getElementById("objectnav-status");
const objectnavStats = document.getElementById("objectnav-stats");
const objectnavRecent = document.getElementById("objectnav-recent");
const objectnavHint = document.getElementById("objectnav-hint");
const objectnavTimeout = document.getElementById("objectnav-timeout");
const btnObjectNavStart = document.getElementById("btn-objectnav-start");
const btnObjectNavNext = document.getElementById("btn-objectnav-next");
const btnObjectNavRestart = document.getElementById("btn-objectnav-restart");
const btnObjectNavStop = document.getElementById("btn-objectnav-stop");
const objectnavModeDialog = document.getElementById("objectnav-mode-dialog");
const objectnavModeForm = document.getElementById("objectnav-mode-form");

let episodeInstruction = "";
let busy = false;
let openNavRunning = false;
let objectNavRunning = false;
let activeRunId = null;
let streamTimer = null;

function timeoutSeconds() {
  const n = Number(opennavTimeout && opennavTimeout.value);
  return Number.isFinite(n) && n >= 30 ? n : 600;
}

function objectNavTimeoutSeconds() {
  const n = Number(objectnavTimeout && objectnavTimeout.value);
  return Number.isFinite(n) && n >= 30 ? n : 900;
}

function anyBatchRunning() {
  return openNavRunning || objectNavRunning;
}

function fmtPct(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  return `${n.toFixed(1)}%`;
}

function setOpenNavHint(text) {
  if (opennavHint) opennavHint.textContent = text || "";
  if (hint && text) hint.textContent = text;
}

function formatApiError(data, fallback) {
  const detail = data && data.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => (item && (item.msg || item.message)) || JSON.stringify(item))
      .join("; ");
  }
  if (detail && typeof detail === "object") return JSON.stringify(detail);
  if (data && data.error) return String(data.error);
  return fallback || "request failed";
}

function renderOpenNav(st) {
  if (!opennavStatus || !opennavStats || !opennavRecent) return;
  const batch = st.opennav || st;
  openNavRunning = !!batch.running;
  const summary = batch.summary || {};
  const idx = Number(batch.index || 0) + (openNavRunning ? 1 : 0);
  const total = batch.total || batch.catalog_n || 100;
  opennavStatus.textContent = [
    batch.phase || (openNavRunning ? "running" : "idle"),
    openNavRunning ? `${Math.min(idx, total)}/${total}` : `${summary.n || 0}/${total}`,
    batch.current_episode_id ? `ep=${batch.current_episode_id}` : null,
    batch.elapsed_episode_s != null ? `${batch.elapsed_episode_s}s` : null,
  ].filter(Boolean).join(" · ");

  const lines = [
    `SR ${fmtPct(summary.sr)}  (${summary.success_count || 0}/${summary.n || 0})`,
    `OSR ${fmtPct(summary.osr)} · NE ${fmtNum(summary.ne_m)}m · SPL ${fmtPct(summary.spl)}`,
    `timeout ${summary.timed_out || 0} · skip ${summary.skipped || 0} · err ${summary.errors || 0}`,
    batch.message || "",
    batch.run_root ? `out: ${batch.run_root}` : "",
  ].filter(Boolean);
  opennavStats.textContent = lines.join("\n");
  opennavStats.className = "opennav-stats" + (openNavRunning ? "" : " muted");

  opennavRecent.innerHTML = "";
  for (const row of (batch.recent || []).slice().reverse()) {
    const div = document.createElement("div");
    const cls = row.skipped ? "row-skip" : (row.success ? "row-ok" : "row-fail");
    div.className = cls;
    const tag = row.skipped ? "SKIP" : (row.success ? "OK" : "FAIL");
    const ne = row.ne_m != null ? ` ne=${fmtNum(row.ne_m)}` : "";
    const why = row.stop_reason || row.error || "";
    div.textContent = `${tag} ep=${row.episode_id}${ne} ${why}`.trim();
    opennavRecent.appendChild(div);
  }

  if (btnOpenNavStart) btnOpenNavStart.disabled = openNavRunning || objectNavRunning;
  if (btnOpenNavNext) btnOpenNavNext.disabled = !openNavRunning;
  if (btnOpenNavStop) btnOpenNavStop.disabled = !openNavRunning;
  if (btnOpenNavRestart) btnOpenNavRestart.disabled = objectNavRunning;
  if (opennavTimeout) opennavTimeout.disabled = openNavRunning;
}

function setObjectNavHint(text) {
  if (objectnavHint) objectnavHint.textContent = text || "";
  if (hint && text) hint.textContent = text;
}

function renderObjectNav(st) {
  if (!objectnavStatus || !objectnavStats || !objectnavRecent) return;
  const batch = st.objectnav || st;
  objectNavRunning = !!batch.running;
  const summary = batch.summary || {};
  const idx = Number(batch.index || 0) + (objectNavRunning ? 1 : 0);
  const total = batch.total || batch.catalog_n || 100;
  objectnavStatus.textContent = [
    batch.phase || (objectNavRunning ? "running" : "idle"),
    objectNavRunning ? `${Math.min(idx, total)}/${total}` : `${summary.n || 0}/${total}`,
    batch.current_episode_id ? `ep=${batch.current_episode_id}` : null,
    batch.elapsed_episode_s != null ? `${batch.elapsed_episode_s}s` : null,
  ].filter(Boolean).join(" · ");

  const modeText = batch.clear_maps === false ? "不删除地图 · 记忆找物" : "删除地图 · 无图找物";
  const lines = [
    modeText,
    `SR ${fmtPct(summary.sr)}  (${summary.success_count || 0}/${summary.n || 0})`,
    `OSR ${fmtPct(summary.osr)} · NE ${fmtNum(summary.ne_m)}m · SPL ${fmtPct(summary.spl)}`,
    `timeout ${summary.timed_out || 0} · skip ${summary.skipped || 0} · err ${summary.errors || 0}`,
    batch.message || "",
    batch.run_root ? `out: ${batch.run_root}` : "",
  ].filter(Boolean);
  objectnavStats.textContent = lines.join("\n");
  objectnavStats.className = "opennav-stats" + (objectNavRunning ? "" : " muted");

  objectnavRecent.innerHTML = "";
  for (const row of (batch.recent || []).slice().reverse()) {
    const div = document.createElement("div");
    const cls = row.skipped ? "row-skip" : (row.success ? "row-ok" : "row-fail");
    div.className = cls;
    const tag = row.skipped ? "SKIP" : (row.success ? "OK" : "FAIL");
    const ne = row.ne_m != null ? ` ne=${fmtNum(row.ne_m)}` : "";
    const cat = row.object_category ? ` ${row.object_category}` : "";
    const why = row.stop_reason || row.error || "";
    div.textContent = `${tag} ep=${row.episode_id}${cat}${ne} ${why}`.trim();
    objectnavRecent.appendChild(div);
  }

  if (btnObjectNavStart) btnObjectNavStart.disabled = objectNavRunning || openNavRunning;
  if (btnObjectNavNext) btnObjectNavNext.disabled = !objectNavRunning;
  if (btnObjectNavStop) btnObjectNavStop.disabled = !objectNavRunning;
  if (btnObjectNavRestart) btnObjectNavRestart.disabled = openNavRunning;
  if (objectnavTimeout) objectnavTimeout.disabled = objectNavRunning;
  if (btnOpenNavStart) btnOpenNavStart.disabled = openNavRunning || objectNavRunning;
}

async function refreshOpenNav() {
  try {
    const res = await fetch("/api/opennav/status");
    const st = await res.json().catch(() => ({}));
    if (!res.ok) {
      setOpenNavHint("OpenNav API 不可用: " + formatApiError(st, res.statusText));
      return null;
    }
    renderOpenNav(st);
    return st;
  } catch (err) {
    setOpenNavHint("OpenNav status 失败: " + err.message);
    return null;
  }
}

async function postOpenNav(path) {
  setOpenNavHint("请求中: " + path + " …");
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ timeout_s: timeoutSeconds() }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(formatApiError(data, res.statusText));
  renderOpenNav(data);
  await refreshStatus();
  await refreshOpenNav();
  return data;
}

async function refreshObjectNav() {
  try {
    const res = await fetch("/api/objectnav/status");
    const st = await res.json().catch(() => ({}));
    if (!res.ok) {
      setObjectNavHint("ObjectNav API 不可用: " + formatApiError(st, res.statusText));
      return null;
    }
    renderObjectNav(st);
    return st;
  } catch (err) {
    setObjectNavHint("ObjectNav status 失败: " + err.message);
    return null;
  }
}

function chooseObjectNavMode() {
  return new Promise((resolve) => {
    if (!objectnavModeDialog || typeof objectnavModeDialog.showModal !== "function") {
      resolve(true);
      return;
    }
    const deleteInput = objectnavModeDialog.querySelector('input[value="delete"]');
    if (deleteInput) deleteInput.checked = true;
    const onClose = () => {
      objectnavModeDialog.removeEventListener("close", onClose);
      if (objectnavModeDialog.returnValue !== "confirm") {
        resolve(null);
        return;
      }
      const selected = objectnavModeDialog.querySelector('input[name="objectnav-map-mode"]:checked');
      resolve(!(selected && selected.value === "keep"));
    };
    objectnavModeDialog.addEventListener("close", onClose);
    objectnavModeDialog.returnValue = "cancel";
    objectnavModeDialog.showModal();
  });
}

async function postObjectNav(path, extra) {
  setObjectNavHint("请求中: " + path + " …");
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ timeout_s: objectNavTimeoutSeconds(), ...(extra || {}) }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(formatApiError(data, res.statusText));
  renderObjectNav(data);
  await refreshStatus();
  await refreshObjectNav();
  return data;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function syncInstructionBox(text) {
  if (!text) return;
  episodeInstruction = text;
  // Auto-fill during batch so the instruction panel mirrors the live episode.
  if (anyBatchRunning() || !instruction.value.trim()) {
    instruction.value = text;
  }
}

function ensureLiveRunPolling(runId) {
  if (!runId) return;
  if (activeRunId === runId && streamTimer) return;
  const switched = activeRunId !== runId;
  activeRunId = runId;
  if (switched) {
    messages.innerHTML = "";
    tools.innerHTML = "";
    messages.dataset.forceScroll = "1";
    tools.dataset.forceScroll = "1";
  }
  if (streamTimer) clearInterval(streamTimer);
  streamTimer = setInterval(async () => {
    if (!activeRunId) return;
    const state = await pollRun(activeRunId);
    await tickDebug();
    if (state && state.running === false && !anyBatchRunning()) {
      clearInterval(streamTimer);
      streamTimer = null;
    }
  }, 700);
  // Immediate first paint; don't wait for the first interval tick.
  pollRun(runId).catch(() => {});
}

async function refreshStatus() {
  const st = await fetch("/api/status").then((r) => r.json());
  const batch = st.opennav || {};
  const objectBatch = st.objectnav || {};
  openNavRunning = !!batch.running;
  objectNavRunning = !!objectBatch.running;
  meta.textContent = [
    `model=${st.model || "?"}`,
    st.busy ? "busy" : "idle",
    openNavRunning ? "opennav100" : null,
    objectNavRunning ? "objectnav100" : null,
    st.episode_id ? `episode=${st.episode_id}` : "no episode",
    `vlnce=${st.vlnce_url}`,
  ].filter(Boolean).join(" · ");
  busy = !!st.busy && !anyBatchRunning();
  btnGo.disabled = st.busy || !st.episode_id;
  btnConfirm.disabled = st.busy;
  btnPast.disabled = !st.episode_id;
  const liveInstruction =
    st.episode_instruction || batch.current_instruction || objectBatch.current_instruction || "";
  if (liveInstruction) {
    syncInstructionBox(liveInstruction);
  }
  if (st.episode_id) {
    episodeInput.value = st.episode_id;
  }
  if (openNavRunning) {
    hint.textContent = `OpenNav-100 进行中：ep=${batch.current_episode_id || "?"} · ${batch.message || ""}`;
  } else if (objectNavRunning) {
    const modeLabel = objectBatch.clear_maps === false ? "记忆找物" : "无图找物";
    hint.textContent = `objnav-100找物（${modeLabel}）进行中：ep=${objectBatch.current_episode_id || "?"} · ${objectBatch.message || ""}`;
  } else {
    hint.textContent = st.busy
      ? "Agent 执行中…"
      : st.episode_id
        ? "可 Past VLN 填入指令，或手写后点 Go；也可跑 OpenNav-100 或 objnav-100找物。"
        : "先输入 episode_id 并确认布置，或直接 Start OpenNav-100 / objnav-100找物。";
  }
  renderOpenNav(batch);
  renderObjectNav(objectBatch);
  const liveRunId = st.current_run_id || batch.current_run_id || objectBatch.current_run_id || null;
  if (liveRunId) {
    ensureLiveRunPolling(liveRunId);
  }
  return st;
}

async function confirmEpisode() {
  const episodeId = episodeInput.value.trim();
  if (!episodeId) {
    episodeStatus.textContent = "请填写 episode_id";
    return;
  }
  btnConfirm.disabled = true;
  episodeStatus.textContent = "resetting…";
  try {
    const res = await fetch("/api/episode/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ episode_id: episodeId }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || data.error || res.statusText);
    episodeInstruction = data.instruction || "";
    episodeStatus.textContent = `ready · scene=${data.scene_id || episodeId}`;
    await refreshStatus();
    await tickDebug();
  } catch (err) {
    episodeStatus.textContent = "failed: " + err.message;
  } finally {
    btnConfirm.disabled = false;
  }
}

function pastVln() {
  if (!episodeInstruction) {
    hint.textContent = "当前 episode 还没有 instruction，请先确认布置。";
    return;
  }
  instruction.value = episodeInstruction;
  hint.textContent = "已填入 episode VLN instruction，点 Go 执行。";
}

const openToolIds = new Set();

function bindPinScroll(el) {
  if (!el || el.dataset.pinBound === "1") return;
  el.dataset.pinBound = "1";
  el.dataset.pinned = "1";
  el.addEventListener("scroll", () => {
    const gap = el.scrollHeight - el.scrollTop - el.clientHeight;
    el.dataset.pinned = gap < 96 ? "1" : "0";
  }, { passive: true });
}

function stickToBottom(el) {
  if (!el) return;
  // After full redraw scrollTop resets to 0, so trust the pin flag
  // (updated by scroll listener) instead of measuring near-bottom now.
  if (el.dataset.forceScroll === "1" || el.dataset.pinned !== "0") {
    requestAnimationFrame(() => {
      el.scrollTop = el.scrollHeight;
      el.dataset.forceScroll = "0";
      el.dataset.pinned = "1";
    });
  }
}

function toolRawText(item) {
  const output = item && item.output;
  if (typeof output === "string") return output;
  if (output && Array.isArray(output.content)) {
    const texts = output.content
      .filter((block) => block && block.type === "text" && block.text)
      .map((block) => block.text);
    if (texts.length) return texts.join("\n\n");
    const rest = output.content.filter((block) => !(block && block.type === "image"));
    if (rest.length) return JSON.stringify({ ...output, content: rest }, null, 2);
    return "";
  }
  if (output != null) return JSON.stringify(output, null, 2);
  if (item && item.arguments != null) return JSON.stringify(item.arguments, null, 2);
  return "";
}

function parseToolJson(text) {
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch (_) {
    const start = text.indexOf("{");
    const end = text.lastIndexOf("}");
    if (start >= 0 && end > start) {
      try {
        return JSON.parse(text.slice(start, end + 1));
      } catch (_) {
        return null;
      }
    }
  }
  return null;
}

function compactArgs(args) {
  if (!args || typeof args !== "object") return "";
  const keys = Object.keys(args);
  if (!keys.length) return "";
  try {
    return JSON.stringify(args);
  } catch (_) {
    return "";
  }
}

function summarizeTool(item, parsed) {
  const name = item.name || "";
  const args = item.arguments || {};
  if (name === "navigate_to_image_point") {
    const bits = [];
    if (args.u != null && args.v != null) bits.push(`(${args.u},${args.v})`);
    if (args.max_actions != null) bits.push(`max=${args.max_actions}`);
    if (parsed) {
      if (parsed.reachable === false) bits.push("unreachable");
      else if (parsed.reachable === true) bits.push("reachable");
      const plan = parsed.plan || {};
      if (plan.error) bits.push(String(plan.error));
      else if (plan.count != null) bits.push(`wp=${plan.count}`);
      const follow = parsed.follow || {};
      if (follow.stopped_reason) bits.push(String(follow.stopped_reason));
      const nAct = Array.isArray(follow.actions) ? follow.actions.length : null;
      if (nAct != null) bits.push(`acts=${nAct}`);
      const rem = follow.remaining_waypoints;
      if (Array.isArray(rem) && rem.length) bits.push(`left=${rem.length}`);
    } else if (item.status === "submitted") {
      bits.push("running…");
    }
    return bits.join(" · ");
  }
  if (name === "follow_path") {
    const bits = [];
    const nWp = Array.isArray(args.waypoints) ? args.waypoints.length : null;
    if (nWp != null) bits.push(`wp=${nWp}`);
    if (args.max_actions != null) bits.push(`max=${args.max_actions}`);
    if (parsed) {
      if (parsed.stopped_reason) bits.push(String(parsed.stopped_reason));
      const nAct = Array.isArray(parsed.actions) ? parsed.actions.length : null;
      if (nAct != null) bits.push(`acts=${nAct}`);
    }
    return bits.join(" · ");
  }
  if (name === "execute_action" || name === "execute_actions") {
    if (args.action) {
      return `${args.action}${args.steps != null ? `×${args.steps}` : ""}`;
    }
    if (Array.isArray(args.actions)) return args.actions.join(", ");
  }
  const raw = compactArgs(args);
  return raw ? raw.slice(0, 140) : (item.status || "");
}

function renderToolCard(item) {
  const card = document.createElement("div");
  card.className = `card tool-card ${item.status === "failed" ? "fail" : "ok"}`;
  if (item.id) card.dataset.toolId = String(item.id);

  const details = document.createElement("details");
  details.className = "tool-details";
  if (item.id && openToolIds.has(String(item.id))) details.open = true;
  details.addEventListener("toggle", () => {
    if (!item.id) return;
    const id = String(item.id);
    if (details.open) openToolIds.add(id);
    else openToolIds.delete(id);
  });

  const summary = document.createElement("summary");
  summary.className = "tool-summary";
  const title = document.createElement("div");
  title.className = "label";
  title.textContent = `${item.name || ""} · ${item.status || ""}`;
  summary.appendChild(title);

  const raw = toolRawText(item);
  const parsed = parseToolJson(raw);
  const brief = summarizeTool(item, parsed);
  if (brief) {
    const briefEl = document.createElement("div");
    briefEl.className = "tool-brief";
    briefEl.textContent = brief;
    summary.appendChild(briefEl);
  }
  details.appendChild(summary);

  const body = document.createElement("pre");
  body.className = "tool-detail";
  const detailText = raw || compactArgs(item.arguments) || "(no payload)";
  body.textContent = detailText.slice(0, 8000);
  details.appendChild(body);

  card.appendChild(details);
  return card;
}

function drawState(state) {
  bindPinScroll(messages);
  bindPinScroll(tools);

  messages.innerHTML = "";
  if (state.instruction) {
    const user = document.createElement("div");
    user.className = "card user";
    user.innerHTML = `<div class="label">user</div>${escapeHtml(state.instruction)}`;
    messages.appendChild(user);
  }
  for (const item of state.messages || []) {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<div class="label">${escapeHtml(item.type)}</div>${escapeHtml(item.text || "")}`;
    messages.appendChild(card);
  }
  tools.innerHTML = "";
  for (const item of state.tools || []) {
    tools.appendChild(renderToolCard(item));
  }
  stickToBottom(messages);
  stickToBottom(tools);
}

async function pollRun(runId) {
  const res = await fetch(`/api/runs/${runId}/state`);
  if (!res.ok) return null;
  const state = await res.json();
  drawState(state);
  return state;
}

async function goAgent() {
  const text = instruction.value.trim();
  if (!text) {
    hint.textContent = "对话框为空";
    return;
  }
  btnGo.disabled = true;
  messages.innerHTML = "";
  tools.innerHTML = "";
  messages.dataset.forceScroll = "1";
  tools.dataset.forceScroll = "1";
  try {
    const res = await fetch("/api/chat/go", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ instruction: text }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || data.error || res.statusText);
    activeRunId = data.run_id;
    if (streamTimer) clearInterval(streamTimer);
    streamTimer = setInterval(async () => {
      const state = await pollRun(activeRunId);
      await tickDebug();
      await refreshStatus();
      if (state && state.running === false) {
        clearInterval(streamTimer);
        streamTimer = null;
        await refreshStatus();
      }
    }, 700);
  } catch (err) {
    hint.textContent = "Go failed: " + err.message;
    await refreshStatus();
  }
}

function fmtNum(value, digits = 2) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  return n.toFixed(digits);
}

function fmtPose(pose, frame) {
  if (!pose) return "waiting…";
  const yaw = pose.yaw_deg != null ? `  yaw=${fmtNum(pose.yaw_deg, 1)}°` : "";
  const y = pose.y != null ? `  y=${fmtNum(pose.y)}` : "";
  const frameTag = frame ? `\nframe=${frame}` : "";
  return `x=${fmtNum(pose.x)}  z=${fmtNum(pose.z)}${y}${yaw}${frameTag}`;
}

function sameXZ(a, b) {
  if (!a || !b) return false;
  return (
    Math.abs(Number(a.x) - Number(b.x)) < 1e-3
    && Math.abs(Number(a.z) - Number(b.z)) < 1e-3
  );
}

function renderPosePanel(st) {
  if (!poseCurrent || !poseTarget || !poseMetrics) return;
  const frame = st.pose_frame || "map/start_baselink";
  poseCurrent.textContent = fmtPose(st.current_pose, frame);
  poseCurrent.className = "pose-value" + (st.current_pose ? "" : " muted");

  // Episode goal in the same map frame; optional live nav overlay if different.
  const primary = st.target_pose || null;
  const navGoal = st.nav_goal_map || null;
  let targetText = fmtPose(primary, frame);
  if (primary) targetText += "\n(episode goal)";
  if (navGoal && primary && !sameXZ(navGoal, primary)) {
    targetText += `\nnav=(${fmtNum(navGoal.x)}, ${fmtNum(navGoal.z)})`;
  } else if (!primary && navGoal) {
    targetText = fmtPose(navGoal, frame) + "\n(nav overlay)";
  }
  poseTarget.textContent = (primary || navGoal) ? targetText : "waiting…";
  poseTarget.className = "pose-value" + ((primary || navGoal) ? "" : " muted");

  const bits = [];
  if (st.steps != null) bits.push(`steps=${st.steps}`);
  if (st.euclidean_to_goal != null) bits.push(`euclid=${fmtNum(st.euclidean_to_goal)}m`);
  if (st.geodesic_to_goal != null) bits.push(`geo=${fmtNum(st.geodesic_to_goal)}m`);
  if (st.success_radius != null) bits.push(`R=${fmtNum(st.success_radius)}m`);
  if (st.success === true) bits.push("IN GOAL");
  else if (st.done === true) bits.push("done");
  else if (st.success === false) bits.push("not in goal");
  poseMetrics.textContent = bits.length ? bits.join("\n") : "waiting…";
  poseMetrics.className = "pose-value" + (
    st.success === true ? " ok" : bits.length ? "" : " muted"
  );
}

async function tickDebug() {
  try {
    const st = await fetch("/api/debug/state").then((r) => r.json());
    renderPosePanel(st);
    if (st.has_rgb) {
      rgbImg.src = "/api/debug/rgb?t=" + Date.now();
      rgbImg.classList.add("visible");
      rgbEmpty.style.display = "none";
    }
    if (st.has_map) {
      mapImg.src = "/api/debug/map?t=" + Date.now();
      mapImg.classList.add("visible");
      mapEmpty.style.display = "none";
    } else {
      mapImg.classList.remove("visible");
      mapEmpty.style.display = "";
      mapEmpty.textContent = st.map_hint || "waiting for map";
    }
    if (navPickImg && navPickEmpty) {
      if (st.has_nav_pick) {
        navPickImg.src = "/api/debug/nav_pick?t=" + Date.now();
        navPickImg.classList.add("visible");
        navPickEmpty.style.display = "none";
        const meta = st.nav_pick || {};
        if (navPickMeta) {
          const bits = [];
          if (meta.label) bits.push(meta.label);
          else if (meta.u != null && meta.v != null) {
            bits.push(`(${meta.u}, ${meta.v})`);
          }
          if (meta.ok === false) bits.push("FAIL");
          else if (meta.ok === true) bits.push("OK");
          navPickMeta.textContent = bits.join(" · ");
        }
      } else {
        navPickImg.classList.remove("visible");
        navPickEmpty.style.display = "";
        if (navPickMeta) navPickMeta.textContent = "";
      }
    }
  } catch (_) {
    // ignore transient errors
  }
}

btnConfirm.addEventListener("click", confirmEpisode);
btnPast.addEventListener("click", pastVln);
btnGo.addEventListener("click", goAgent);
episodeInput.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") confirmEpisode();
});

async function onOpenNavStart() {
  try {
    await postOpenNav("/api/opennav/start");
    setOpenNavHint("OpenNav-100 已开始");
  } catch (err) {
    setOpenNavHint("Start failed: " + err.message);
  }
}
async function onOpenNavNext() {
  try {
    await postOpenNav("/api/opennav/next");
    setOpenNavHint("已请求跳过当前 episode");
  } catch (err) {
    setOpenNavHint("Next failed: " + err.message);
  }
}
async function onOpenNavRestart() {
  try {
    await postOpenNav("/api/opennav/restart");
    setOpenNavHint("OpenNav-100 已请求从头重启");
  } catch (err) {
    setOpenNavHint("Restart failed: " + err.message);
  }
}
async function onOpenNavStop() {
  try {
    await postOpenNav("/api/opennav/stop");
    setOpenNavHint("已请求停止 OpenNav-100");
  } catch (err) {
    setOpenNavHint("Stop failed: " + err.message);
  }
}

if (btnOpenNavStart) btnOpenNavStart.addEventListener("click", onOpenNavStart);
if (btnOpenNavNext) btnOpenNavNext.addEventListener("click", onOpenNavNext);
if (btnOpenNavRestart) btnOpenNavRestart.addEventListener("click", onOpenNavRestart);
if (btnOpenNavStop) btnOpenNavStop.addEventListener("click", onOpenNavStop);

async function onObjectNavStart() {
  try {
    const clearMaps = await chooseObjectNavMode();
    if (clearMaps == null) {
      setObjectNavHint("已取消 objnav-100找物");
      return;
    }
    await postObjectNav("/api/objectnav/start", { clear_maps: clearMaps });
    setObjectNavHint(clearMaps ? "objnav-100找物已开始：删除地图，无图找物" : "objnav-100找物已开始：不删除地图，记忆找物");
  } catch (err) {
    setObjectNavHint("Start failed: " + err.message);
  }
}
async function onObjectNavNext() {
  try {
    await postObjectNav("/api/objectnav/next");
    setObjectNavHint("已请求跳过当前 ObjectNav episode");
  } catch (err) {
    setObjectNavHint("Next failed: " + err.message);
  }
}
async function onObjectNavRestart() {
  try {
    const clearMaps = await chooseObjectNavMode();
    if (clearMaps == null) {
      setObjectNavHint("已取消重启");
      return;
    }
    await postObjectNav("/api/objectnav/restart", { clear_maps: clearMaps });
    setObjectNavHint(clearMaps ? "objnav-100找物已请求从头重启：删除地图，无图找物" : "objnav-100找物已请求从头重启：不删除地图，记忆找物");
  } catch (err) {
    setObjectNavHint("Restart failed: " + err.message);
  }
}
async function onObjectNavStop() {
  try {
    await postObjectNav("/api/objectnav/stop");
    setObjectNavHint("已请求停止 objnav-100找物");
  } catch (err) {
    setObjectNavHint("Stop failed: " + err.message);
  }
}

if (btnObjectNavStart) btnObjectNavStart.addEventListener("click", onObjectNavStart);
if (btnObjectNavNext) btnObjectNavNext.addEventListener("click", onObjectNavNext);
if (btnObjectNavRestart) btnObjectNavRestart.addEventListener("click", onObjectNavRestart);
if (btnObjectNavStop) btnObjectNavStop.addEventListener("click", onObjectNavStop);

window.objectNavStart = onObjectNavStart;
window.objectNavNext = onObjectNavNext;
window.objectNavRestart = onObjectNavRestart;
window.objectNavStop = onObjectNavStop;

// Expose for debugging / manual triggers in DevTools.
window.openNavStart = onOpenNavStart;
window.openNavNext = onOpenNavNext;
window.openNavRestart = onOpenNavRestart;
window.openNavStop = onOpenNavStop;

refreshStatus();
refreshOpenNav();
refreshObjectNav();
tickDebug();
setInterval(tickDebug, 800);
setInterval(refreshStatus, 1500);
setInterval(refreshOpenNav, 1500);
setInterval(refreshObjectNav, 1500);
