#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
D=experiments/20261213_hatespan_fix
P=$HOME/miniconda3/envs/HateVideo/bin/python
root=runs/20261216_freeze/$1
for ds in HateMM HateClipSeg DeHate; do
  dest=$root/$ds
  test "$(find "$dest/results" -name predictions.jsonl|wc -l)" = 9
  cp "$root/config.json" "$dest/config.json"
  echo $$ > "$dest/run.pid"
  { hostname; "$P" -u "$D/evaluate_arms.py" "$dest"; } | tee "$dest/run.log"
done
