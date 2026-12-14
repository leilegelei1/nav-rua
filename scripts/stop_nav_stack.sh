#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="${NAV_STACK_STATE_DIR:-$ROOT/.nav_stack}"

stop_pidfile() {
  local name="$1"
  local file="$STATE_DIR/$name.pid"
  if [[ ! -f "$file" ]]; then
    echo "[skip] no pidfile for $name"
    return 0
  fi
  local pid
  pid="$(cat "$file")"
  if kill -0 "$pid" 2>/dev/null; then
    echo "[stop] $name pid=$pid"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$pid" 2>/dev/null; then
        break
      fi
      sleep 0.25
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "[kill] $name pid=$pid"
      kill -9 "$pid" 2>/dev/null || true
    fi
  else
    echo "[skip] $name pid=$pid not running"
  fi
  rm -f "$file"
}

stop_pidfile vlnce
stop_pidfile mcp_vlnce
echo "[nav_stack] stopped"
