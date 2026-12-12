#!/usr/bin/env bash
set -euo pipefail
cd /home/junyi/Hate-follow-up
hostname
if [[ ! -d .cache/envs/waveform ]]; then
 /home/junyi/miniconda3/envs/HateVideo/bin/python -m venv --system-site-packages .cache/envs/waveform
fi
.cache/envs/waveform/bin/python -m pip install transformers==5.15.1 accelerate==1.14.0 librosa==0.11.0 soundfile==0.13.1
.cache/envs/waveform/bin/python -c 'from importlib.metadata import version; print({p:version(p) for p in ["torch","transformers","accelerate","numpy","scipy","librosa","soundfile"]})'
echo DONE
