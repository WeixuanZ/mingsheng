#!/usr/bin/env bash
set -euo pipefail

# Local preview of the browser large screen.
# On iPhone, the app serves this same page when 大屏 → 浏览器 is turned on.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HTTP_PORT="${HTTP_PORT:-8080}"
WS_PORT="${WS_PORT:-8765}"

echo "明声 browser display → http://127.0.0.1:${HTTP_PORT}"
if [[ "$(uname -s)" == "Darwin" ]]; then
  (sleep 1.2 && open "http://127.0.0.1:${HTTP_PORT}") &
fi
PYTHONPATH="${ROOT_DIR}/backend" python3 -m mingsheng_backend.server \
  --mode demo \
  --host 0.0.0.0 \
  --http-port "${HTTP_PORT}" \
  --ws-port "${WS_PORT}"
