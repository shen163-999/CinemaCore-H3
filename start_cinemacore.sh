#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1

PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3 || command -v python)"
fi
echo "Starting CinemaCore H3 Unified Web Studio on http://127.0.0.1:${CINEMACORE_H3_STUDIO_PORT:-8197}/ ..."
exec "$PY" -B -u "$ROOT/web_h3/studio_h3_server.py"
