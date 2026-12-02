#!/usr/bin/env bash
set -eu
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /home/violet/miniconda3/bin/python "$SCRIPT_DIR/watch_training_progress.py" "$@"
