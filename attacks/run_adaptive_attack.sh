#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${ATTACK_PYTHON:-python3}" attacks/adaptive_attack.py "$@"
