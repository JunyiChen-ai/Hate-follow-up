#!/usr/bin/env bash
# Local CPU work only on a completed and retrieved corpus.
set -euo pipefail
hostname
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=experiments/20261213_hatespan_fix
R=runs/20261214_supplement
P=$HOME/miniconda3/envs/HateVideo/bin/python
ds=$2
case $1 in
windows)
  mkdir -p "$R/window_scores/$ds" "$R/window_ci/$ds" "$R/window_diagnostics/$ds"
  bash "$D/launch/cpu.sh" "$ds" windows window_scores windows | tee "$R/window_scores/$ds/run.log"
  "$P" -u "$D/diagnostics.py" "$ds" window_diagnostics --windows | tee "$R/window_diagnostics/$ds/run.log"
  "$P" -u "$D/paired_arms.py" "$R/window_scores/$ds" "$R/window_ci/$ds" w8 w2 w4 w16 | tee "$R/window_ci/$ds/run.log"
  ;;
bb)
  mkdir -p "$R/backbone/$ds"
  bash "$D/launch/cpu.sh" "$ds" backbone backbone bb | tee "$R/backbone/$ds/run.log"
  ;;
plain)
  mkdir -p "$R/direct/$ds"
  { "$P" -u "$D/direct_raster.py" "$ds" && "$P" -u "$D/evaluate_arms.py" "$R/direct/$ds"; } | tee "$R/direct/$ds/run.log"
  ;;
timing)
  for ds in HateMM HateClipSeg DeHate;do test -s "$R/timing/$ds/end" && test -s "$R/timing/$ds/infer.json" || exit 1;done
  ;;
*) exit 2;;
esac
if [[ $1 == plain ]]; then
  for tag in q3vl-2b q3vl-4b q3vl-8b q25vl-7b internvl35-8b llava-ov-7b gemma3-12b; do
    out=$R/backbone_ci/$ds/$tag
    mkdir -p "$out"
    "$P" -u "$D/paired_arms.py" "$R/direct/$ds" "$out" "$PWD/$R/backbone/$ds/results/$tag" "$tag" | tee "$out/run.log"
  done
fi
echo RETURN_COMPLETE
