#!/usr/bin/env bash
# Container entrypoint for the nav-robot-agent runtime.
set -euo pipefail

ROOT="${NAV_ROBOT_ROOT:-/opt/nav-robot-agent}"
cd "$ROOT"
mkdir -p maps runs .nav_stack/logs vlnce_dumps

export VLNCE_PYTHON="${VLNCE_PYTHON:-/opt/conda/envs/vlnce/bin/python}"
export AGENT_PYTHON="${AGENT_PYTHON:-/opt/conda/envs/agent/bin/python}"
export VLNCE_NAVMESH_CACHE_DIR="${VLNCE_NAVMESH_CACHE_DIR:-${ROOT}/.nav_stack/navmeshes}"
export PATH="/opt/conda/envs/agent/bin:${PATH}"
export PYTHONPATH="${ROOT}/mcps:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ "${1:-}" == "stack" ]]; then
  shift
  ./scripts/start_nav_stack.sh
  if [[ -n "${NAV_ROBOT_MODEL:-}" && -n "${NAV_ROBOT_PROVIDER_URL:-}" ]]; then
    exec nav-robot-agent agent-server \
      --host "${NAV_ROBOT_AGENT_HOST:-0.0.0.0}" \
      --port "${NAV_ROBOT_AGENT_PORT:-8765}" \
      --model "$NAV_ROBOT_MODEL" \
      --provider-url "$NAV_ROBOT_PROVIDER_URL" \
      "$@"
  fi
  echo "[docker] VLNCE and MCP are up."
  echo "[docker] Set NAV_ROBOT_MODEL and NAV_ROBOT_PROVIDER_URL to also start the lab UI."
  echo "[docker] Lab UI: nav-robot-agent agent-server --host 0.0.0.0 --model <name> --provider-url <url>"
  exec sleep infinity
fi

if [[ $# -eq 0 ]]; then
  exec bash
fi

exec "$@"
