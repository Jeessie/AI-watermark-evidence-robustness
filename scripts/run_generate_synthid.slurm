#!/bin/bash
# A3 on USC CARC (Discovery): SynthID-Text generation (skeleton).
# Submit from the repository root:
#   sbatch scripts/run_generate_synthid.slurm --config configs/SynthID_m30_n5.json --dry-run
#   sbatch scripts/run_generate_synthid.slurm --config configs/SynthID_m30_n2.json
#
# This wrapper only fixes the environment; generate_synthid.py currently stops with a
# clear "not implemented" message until Member 2 lands the upstream adapter.
#SBATCH --job-name=synthid-gen
#SBATCH --account=xiangren_1987      # CSCI 544 course account (not your lab default)
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-synthid-%j.out

set -euo pipefail
umask 002   # keep outputs writable by the rest of group4

export HF_HOME=${HF_HOME:-/project2/xiangren_1987/group4/hf_cache}
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Shared group env from scripts/setup_env.sh.
PY=${PY:-/project2/xiangren_1987/group4/envs/wm/bin/python}
nvidia-smi --query-gpu=name,memory.total --format=csv

if [[ ! -f generate_synthid.py ]]; then
    echo "run this from the repository root" >&2
    exit 2
fi
$PY generate_synthid.py "$@"
