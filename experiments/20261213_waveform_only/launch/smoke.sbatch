#!/usr/bin/env bash
#SBATCH --job-name=waveform-smoke
#SBATCH --partition=local-sc474397
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261213_waveform_only/smoke/slurm_%j.out
set -euo pipefail
cd /home/jehc223/Hate-follow-up
hostname
export HF_HOME=/home/jehc223/Hate-follow-up/.cache/hf
export OMP_NUM_THREADS=4
nvidia-smi
.cache/envs/HateVLM/bin/python experiments/20261213_waveform_only/read_audio.py --dataset both --smoke --out runs/20261213_waveform_only/smoke/results
