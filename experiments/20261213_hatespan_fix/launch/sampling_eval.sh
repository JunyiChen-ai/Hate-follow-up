#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for ds in "${@:2}"; do
    d=runs/20261219_sampling/scores/$1/$ds
    mkdir -p "$d"
    "$HOME/miniconda3/envs/HateVideo/bin/python" -u experiments/20261213_hatespan_fix/sampling_eval.py "$ds" "$1" 2>&1 | tee "$d/run.log"
done
