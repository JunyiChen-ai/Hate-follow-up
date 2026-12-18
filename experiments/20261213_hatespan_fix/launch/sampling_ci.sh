#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=$PWD/runs/20261219_sampling
arm=$1
shift
for ds in "$@"; do
    out=$root/ci/$arm/$ds
    mkdir -p "$out"
    "$HOME/miniconda3/envs/HateVideo/bin/python" -u experiments/20261213_hatespan_fix/paired_arms.py "$root/scores/default/$ds" "$out" "$root/scores/$arm/$ds/results/full" full 2>&1 | tee "$out/run.log"
done
