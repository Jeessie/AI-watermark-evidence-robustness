#!/bin/bash
# Evaluate saved controls. TASK1_GENERATE=1 enables generation for a new experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
pwd

TASK1_PYTHON=${TASK1_PYTHON:-.venv/bin/python}
TASK1_DEVICE=${TASK1_DEVICE:-mps}
export HF_HOME=${HF_HOME:-$PWD/.cache/huggingface}
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

if [[ "${TASK1_GENERATE:-0}" == 1 ]]; then
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$TASK1_PYTHON" generate.py \
  --no_watermark --device "$TASK1_DEVICE" --model models/Qwen2.5-1.5B \
  --model_revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --prompts data/task1/prompts.jsonl --out data/task1/nowm.jsonl \
  --run_manifest data/task1/nowm_manifest.json --batch_size 16 --limit 300
fi

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$TASK1_PYTHON" detection/run_calibration.py \
  --extract --nowm data/task1/nowm.jsonl --wm data/wm.jsonl \
  --methods betmix,bet --n_boot 5000 --workers 4 --out results/task1

MPLCONFIGDIR=.cache/matplotlib "$TASK1_PYTHON" detection/plot_calibration.py --dir results/task1
"$TASK1_PYTHON" detection/summarize_calibration.py --dir results/task1 --require_complete
