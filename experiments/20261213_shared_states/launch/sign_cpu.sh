#!/usr/bin/env bash
set -euo pipefail
cd /home/jehc223/Hate-follow-up
DS=$1
ARM=${2:-full}
OUT=$3
NUMERICS=${4:-initial}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/time -p /home/jehc223/miniconda3/envs/HateVideo/bin/python -u experiments/20261213_shared_states/run_inference.py "$DS" "$OUT" --arm "$ARM" --k 40 --numerics "$NUMERICS" --initialization native_signs
