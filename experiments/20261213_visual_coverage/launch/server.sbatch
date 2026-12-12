#!/usr/bin/env bash
#SBATCH --job-name=visual-coverage
#SBATCH --partition=local-sc448960
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261213_visual_coverage/slurm_%j.out
set -euo pipefail
cd /home/junyi/Hate-follow-up
hostname
export HF_HOME=/home/junyi/Hate-follow-up/.cache/hf
export OMP_NUM_THREADS=4
nvidia-smi
trap 'test ! -d "$2" || cp "runs/20261213_visual_coverage/slurm_${SLURM_JOB_ID}.out" "$2/run.log"' EXIT
extra=()
if [ "${4:-}" = "verify" ]; then extra+=(--verify-isolation); fi
/home/junyi/miniconda3/envs/HateVLM/bin/python experiments/20261213_visual_coverage/read.py --dataset "$1" --out "$2" --limit "${3:-0}" "${extra[@]}"
