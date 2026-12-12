#!/usr/bin/env bash
#SBATCH --job-name=waveform-smoke
#SBATCH --partition=local-sc448960
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261213_waveform_only/smoke/slurm_%j.out
set -euo pipefail
cd /home/junyi/Hate-follow-up
hostname
export HF_HOME=/home/junyi/Hate-follow-up/.cache/hf
export OMP_NUM_THREADS=4
nvidia-smi
.cache/envs/waveform/bin/python experiments/20261213_waveform_only/read_audio.py --dataset both --smoke --out runs/20261213_waveform_only/smoke/results
