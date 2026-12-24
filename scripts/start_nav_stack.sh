#!/usr/bin/env bash
# Start VLNCE sim + mcp_vlnce (with map debug side-channel).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STATE_DIR="${NAV_STACK_STATE_DIR:-$ROOT/.nav_stack}"
LOG_DIR="${NAV_STACK_LOG_DIR:-$STATE_DIR/logs}"
mkdir -p "$STATE_DIR" "$LOG_DIR" "${NAV_ROBOT_MAP_ROOT:-$ROOT/maps}"

VLNCE_URL="${VLNCE_SERVER_URL:-http://127.0.0.1:18765}"
VLNCE_HOST="${VLNCE_HOST:-127.0.0.1}"
VLNCE_PORT="${VLNCE_PORT:-18765}"
VLNCE_PYTHON="${VLNCE_PYTHON:-/home/lenovo/miniconda3/envs/vlnce/bin/python}"
VLNCE_DUMP_ROOT="${VLNCE_DUMP_ROOT:-$ROOT/vlnce_dumps}"
VLNCE_EPISODES_JSON="${VLNCE_EPISODES_JSON:-$ROOT/data/opennav_r2r_ce_100.json}"
VLNCE_SCENES_DIR="${VLNCE_SCENES_DIR:-/data/MatterPort3D}"
VLNCE_NAVMESH_CACHE_DIR="${VLNCE_NAVMESH_CACHE_DIR:-$STATE_DIR/navmeshes}"
VLNCE_SKIP_NAVMESH_CHECK="${VLNCE_SKIP_NAVMESH_CHECK:-0}"

MCP_HOST="${NAV_ROBOT_MCP_HOST:-127.0.0.1}"
MCP_PORT="${NAV_ROBOT_MCP_PORT:-8767}"
MAP_ROOT="${NAV_ROBOT_MAP_ROOT:-$ROOT/maps}"
MAP_DEBUG_HOST="${NAV_ROBOT_MAP_DEBUG_HOST:-127.0.0.1}"
MAP_DEBUG_PORT="${NAV_ROBOT_MAP_DEBUG_PORT:-8768}"
# 1/true = allow async VLM keyframe enrichment; 0/false = hard disable.
ENABLE_VLM_MEMORY="${NAV_ROBOT_ENABLE_VLM_MEMORY:-1}"
# mcp = pure MCP tools only (default); coding = also expose bwrap Python kernel tools.
AGENT_MODE="${NAV_ROBOT_AGENT_MODE:-mcp}"
CODING_WORKSPACE_ROOT="${NAV_ROBOT_CODING_WORKSPACE_ROOT:-$STATE_DIR/coding_workspaces}"
CODING_TIMEOUT_S="${NAV_ROBOT_CODING_TIMEOUT_S:-30}"
CODING_MEMORY_MB="${NAV_ROBOT_CODING_MEMORY_MB:-1024}"
CODING_IDLE_TTL_S="${NAV_ROBOT_CODING_IDLE_TTL_S:-600}"
# mcp_vlnce needs Python >=3.11. Never use the VLNCE/py36 interpreter here.
if [[ -n "${AGENT_PYTHON:-}" ]]; then
  :
elif [[ -x /home/lenovo/miniconda3/bin/python ]]; then
  AGENT_PYTHON=/home/lenovo/miniconda3/bin/python
elif command -v python3.13 >/dev/null 2>&1; then
  AGENT_PYTHON="$(command -v python3.13)"
elif command -v python3.12 >/dev/null 2>&1; then
  AGENT_PYTHON="$(command -v python3.12)"
elif command -v python3.11 >/dev/null 2>&1; then
  AGENT_PYTHON="$(command -v python3.11)"
else
  AGENT_PYTHON="$(command -v python3)"
fi

PY_MAJOR="$("$AGENT_PYTHON" -c 'import sys; print(sys.version_info[0])')"
PY_MINOR="$("$AGENT_PYTHON" -c 'import sys; print(sys.version_info[1])')"
if (( PY_MAJOR < 3 || (PY_MAJOR == 3 && PY_MINOR < 11) )); then
  echo "[err] AGENT_PYTHON must be >=3.11 for mcp_vlnce; got $AGENT_PYTHON ($PY_MAJOR.$PY_MINOR)" >&2
  echo "      export AGENT_PYTHON=/home/lenovo/miniconda3/bin/python" >&2
  exit 1
fi
echo "[nav_stack] AGENT_PYTHON=$AGENT_PYTHON ($PY_MAJOR.$PY_MINOR)"
echo "[nav_stack] VLNCE_PYTHON=$VLNCE_PYTHON"

wait_http() {
  local url="$1"
  local name="$2"
  local timeout_s="${3:-120}"
  local i=0
  while (( i < timeout_s )); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      echo "[ok] $name ready: $url"
      return 0
    fi
    sleep 1
    i=$((i + 1))
  done
  echo "[err] $name not ready after ${timeout_s}s: $url" >&2
  return 1
}

port_open() {
  local host="$1"
  local port="$2"
  (echo >/dev/tcp/"$host"/"$port") >/dev/null 2>&1
}

echo "[nav_stack] root=$ROOT"
echo "[nav_stack] vlnce=$VLNCE_URL  mcp=http://$MCP_HOST:$MCP_PORT/mcp  map-debug=http://$MAP_DEBUG_HOST:$MAP_DEBUG_PORT/"
case "${ENABLE_VLM_MEMORY,,}" in
  0|false|no|off) MCP_VLM_MEMORY_FLAG=(--no-enable-vlm-memory) ;;
  *) MCP_VLM_MEMORY_FLAG=(--enable-vlm-memory) ;;
esac
echo "[nav_stack] vlm-memory flag: ${MCP_VLM_MEMORY_FLAG[*]}"
case "${AGENT_MODE,,}" in
  mcp)
    AGENT_MODE="mcp"
    MCP_CODING_FLAGS=(--no-enable-coding)
    ;;
  coding)
    AGENT_MODE="coding"
    mkdir -p "$CODING_WORKSPACE_ROOT"
    MCP_CODING_FLAGS=(
      --enable-coding
      --coding-workspace-root "$CODING_WORKSPACE_ROOT"
      --coding-timeout-s "$CODING_TIMEOUT_S"
      --coding-memory-mb "$CODING_MEMORY_MB"
      --coding-idle-ttl-s "$CODING_IDLE_TTL_S"
    )
    ;;
  *)
    echo "[err] NAV_ROBOT_AGENT_MODE must be 'mcp' or 'coding'; got '$AGENT_MODE'" >&2
    exit 1
    ;;
esac
echo "[nav_stack] agent-mode: $AGENT_MODE"

# --- VLNCE ---
if curl -fsS "${VLNCE_URL%/}/health" >/dev/null 2>&1; then
  echo "[skip] VLNCE already healthy at $VLNCE_URL"
else
  if [[ ! -x "$VLNCE_PYTHON" ]]; then
    echo "[err] VLNCE_PYTHON not executable: $VLNCE_PYTHON" >&2
    echo "      export VLNCE_PYTHON=/path/to/vlnce/bin/python" >&2
    exit 1
  fi
  mkdir -p "$VLNCE_DUMP_ROOT" "$VLNCE_NAVMESH_CACHE_DIR"
  case "${VLNCE_SKIP_NAVMESH_CHECK,,}" in
    1|true|yes|on)
      echo "[skip] navmesh check disabled (VLNCE_SKIP_NAVMESH_CHECK=$VLNCE_SKIP_NAVMESH_CHECK)"
      ;;
    *)
      echo "[navmesh] checking GLB navmesh files (episodes=$VLNCE_EPISODES_JSON scenes_dir=$VLNCE_SCENES_DIR)"
      PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
        "$VLNCE_PYTHON" "$ROOT/scripts/ensure_navmesh.py" \
          --episodes-json "$VLNCE_EPISODES_JSON" \
          --scenes-dir "$VLNCE_SCENES_DIR" \
          --cache-dir "$VLNCE_NAVMESH_CACHE_DIR"
      ;;
  esac
  echo "[start] VLNCE via $VLNCE_PYTHON"
  nohup env PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    VLNCE_EPISODES_JSON="$VLNCE_EPISODES_JSON" \
    VLNCE_SCENES_DIR="$VLNCE_SCENES_DIR" \
    VLNCE_NAVMESH_CACHE_DIR="$VLNCE_NAVMESH_CACHE_DIR" \
    "$VLNCE_PYTHON" -m vlnce.server \
      --host "$VLNCE_HOST" \
      --port "$VLNCE_PORT" \
      --dump-root "$VLNCE_DUMP_ROOT" \
      --episodes-json "$VLNCE_EPISODES_JSON" \
      --scenes-dir "$VLNCE_SCENES_DIR" \
      --navmesh-cache-dir "$VLNCE_NAVMESH_CACHE_DIR" \
    >"$LOG_DIR/vlnce.log" 2>&1 &
  echo $! >"$STATE_DIR/vlnce.pid"
  wait_http "${VLNCE_URL%/}/health" "VLNCE" 180
fi

# --- mcp_vlnce ---
if port_open "$MCP_HOST" "$MCP_PORT"; then
  echo "[skip] MCP port already open: $MCP_HOST:$MCP_PORT"
else
  echo "[start] mcp_vlnce"
  nohup env \
    PYTHONPATH="$ROOT/mcps:$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    VLNCE_SERVER_URL="$VLNCE_URL" \
    NAV_ROBOT_MAP_ROOT="$MAP_ROOT" \
    NAV_ROBOT_ENABLE_VLM_MEMORY="$ENABLE_VLM_MEMORY" \
    NAV_ROBOT_AGENT_MODE="$AGENT_MODE" \
    "$AGENT_PYTHON" -m mcp_vlnce \
      --transport streamable-http \
      --host "$MCP_HOST" \
      --port "$MCP_PORT" \
      --vlnce-url "$VLNCE_URL" \
      --map-root "$MAP_ROOT" \
      --debug-host "$MAP_DEBUG_HOST" \
      --debug-port "$MAP_DEBUG_PORT" \
      "${MCP_VLM_MEMORY_FLAG[@]}" \
      "${MCP_CODING_FLAGS[@]}" \
    >"$LOG_DIR/mcp_vlnce.log" 2>&1 &
  echo $! >"$STATE_DIR/mcp_vlnce.pid"
  # MCP has no /health; wait for TCP
  i=0
  while (( i < 60 )); do
    if port_open "$MCP_HOST" "$MCP_PORT"; then
      echo "[ok] mcp_vlnce listening http://$MCP_HOST:$MCP_PORT/mcp"
      break
    fi
    sleep 1
    i=$((i + 1))
  done
  if ! port_open "$MCP_HOST" "$MCP_PORT"; then
    echo "[err] mcp_vlnce failed; see $LOG_DIR/mcp_vlnce.log" >&2
    exit 1
  fi
fi

cat >"$STATE_DIR/env.sh" <<EOF
export VLNCE_SERVER_URL="$VLNCE_URL"
export NAV_ROBOT_MCP_URL="http://$MCP_HOST:$MCP_PORT/mcp"
export NAV_ROBOT_MAP_ROOT="$MAP_ROOT"
export NAV_ROBOT_MAP_DEBUG_URL="http://$MAP_DEBUG_HOST:$MAP_DEBUG_PORT"
export NAV_ROBOT_AGENT_MODE="$AGENT_MODE"
EOF

echo
echo "[nav_stack] ready"
echo "  source $STATE_DIR/env.sh"
echo "  nav-robot-agent agent-server -m <model> --provider-url <url>"
echo "  logs: $LOG_DIR"
echo "  stop: $ROOT/scripts/stop_nav_stack.sh"
