#!/bin/bash
#SBATCH --job-name=asr-onebest
#SBATCH --partition=local-sc448960
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261213_local_asr_onebest/slurm_%j.out
set -euo pipefail
cd /home/junyi/Hate-follow-up
hostname
out="$2"
trap 'status=$?; if [ -d "$out" ]; then cp "runs/20261213_local_asr_onebest/slurm_${SLURM_JOB_ID}.out" "$out/run.log"; fi; exit "$status"' EXIT
export HF_HOME="$PWD/.cache/hf"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
nvidia-smi
/home/junyi/miniconda3/envs/HateVLM/bin/python -c 'import torch; print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0)); print(torch.cuda.mem_get_info())'
flags=()
if [ "${3:-0}" != "0" ]; then flags=(--limit "$3" --verify); fi
/home/junyi/miniconda3/envs/HateVLM/bin/python -u experiments/20261213_local_asr_onebest/read.py --dataset "$1" --manifest runs/20261213_local_asr_onebest/preflight/manifest.jsonl --out "$out" "${flags[@]}"
