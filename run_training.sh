#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
printf '%s\n' 'This is the historical record-split training workflow, not patient-level validation.'
exec python3 scripts/06_monte_carlo_training.py "$@"
