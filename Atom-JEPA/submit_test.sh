#!/bin/bash
#BSUB -q gpuv100
#BSUB -J cyp_test
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 01:00
#BSUB -o outputs/test_%J.out
#BSUB -e outputs/test_%J.err

set -euo pipefail

# Activate the project environment
cd "${LS_SUBCWD:?}"
source .venv/bin/activate

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

CHECKPOINT="${CHECKPOINT:?Checkpoint not specified}"

echo "Checkpoint: $CHECKPOINT"

nvidia-smi

# Evaluate the saved checkpoint
python -u test.py \
    --checkpoint "$CHECKPOINT" \
    --device cuda
