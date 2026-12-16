#!/usr/bin/env bash
#SBATCH --job-name=hs-sage-check
#SBATCH --partition=local-sc474397
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261216_freeze/sage/slurm_%j.out
set -euo pipefail
cd /home/jehc223/Hate-follow-up
hostname
trap 'cp "runs/20261216_freeze/sage/slurm_${SLURM_JOB_ID}.out" runs/20261216_freeze/sage/run.log' EXIT
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
export EXPORT_TRANSFER=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$HOME/miniconda3/envs/HateVideo/bin/python" -u experiments/20261209_unified_elegant/cross_corpus_sage.py --device cuda --batch 32
echo DONE
