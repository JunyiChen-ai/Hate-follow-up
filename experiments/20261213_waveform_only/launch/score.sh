#!/usr/bin/env bash
set -euo pipefail
cd /home/jehc223/Hate-follow-up
hostname
for ds in HateMM HateClipSeg; do
 /home/jehc223/miniconda3/envs/HateVideo/bin/python experiments/20261213_waveform_only/score.py "$ds" "runs/20261213_waveform_only/scored_r1/$ds/results"
done
echo DONE
