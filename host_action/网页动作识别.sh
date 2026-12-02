#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /home/violet/miniconda3/bin/python "$TASK_DIR/action_web_server.py" "$@"
