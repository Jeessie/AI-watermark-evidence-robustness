#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${ATTACK_PYTHON:-python3}" B/adaptive_attack.py "$@"
