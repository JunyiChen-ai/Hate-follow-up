#!/usr/bin/env bash
#SBATCH --job-name=hs-sample
#SBATCH --partition=local-sc474397
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261219_sampling/slurm_%j.out
set -euo pipefail
cd "$HOME/Hate-follow-up"
hostname
export HF_HOME="$PWD/.cache/hf" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
p=$HOME/miniconda3/envs/HateVLM/bin/python
if [[ $(hostname -s) == sc474397 ]]; then p=$PWD/.cache/envs/HateVLM/bin/python; fi
d=runs/20261219_sampling/$1/$2
mkdir -p "$d"
{ hostname; nvidia-smi; "$p" -u experiments/20261213_hatespan_fix/sampling.py "$@"; } 2>&1 | tee -a "$d/run.log"
