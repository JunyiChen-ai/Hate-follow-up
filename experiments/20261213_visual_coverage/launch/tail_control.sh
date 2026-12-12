#!/usr/bin/env bash
set -euo pipefail
cd /home/jehc223/Hate-follow-up
hostname
for ds in HateMM HateClipSeg; do
 /home/jehc223/miniconda3/envs/HateVideo/bin/python experiments/20261213_visual_coverage/tail_control.py "$ds" "runs/20261213_visual_coverage/tail_control/$ds/results"
done
echo DONE
