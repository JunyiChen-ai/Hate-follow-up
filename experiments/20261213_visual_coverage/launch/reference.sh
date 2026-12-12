#!/usr/bin/env bash
set -euo pipefail
cd /home/jehc223/Hate-follow-up
hostname
for ds in HateMM HateClipSeg; do
 /home/jehc223/miniconda3/envs/HateVideo/bin/python experiments/20261213_visual_coverage/score.py "$ds" runs/20261213_visual_coverage/reference_source "runs/20261213_visual_coverage/reference_scored/$ds/results"
done
echo DONE
