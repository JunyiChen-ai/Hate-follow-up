#!/usr/bin/env bash
set -euo pipefail
hostname
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=$HOME/miniconda3/envs/HateVideo/bin/python
D=experiments/20261213_hatespan_fix
out=runs/20261214_supplement
"$P" -u experiments/20261008_baselines/oracle_test_selection/recover_supplement.py "$1"
"$P" -u "$D/evaluate_arms.py" "$out/weak/$1"
mkdir -p "$out/coverage/$1"
"$P" -u "$D/audit_refs.py" "$1" | tee "$out/coverage/$1/run.log"
