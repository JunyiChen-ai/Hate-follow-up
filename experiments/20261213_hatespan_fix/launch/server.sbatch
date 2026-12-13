#!/usr/bin/env bash
#SBATCH --job-name=hs-windows
#SBATCH --partition=local-sc448960
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261214_supplement/slurm_%j.out
set -euo pipefail
cd /home/junyi/Hate-follow-up
hostname
export HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
dest="runs/20261214_supplement/$2/$1"
trap 'if [[ -d "$dest" ]];then cp "runs/20261214_supplement/slurm_${SLURM_JOB_ID}.out" "$dest/run.log";fi' EXIT
nvidia-smi
ds=$1
shift 2
/home/junyi/miniconda3/envs/HateVLM/bin/python -u experiments/20261213_hatespan_fix/windows.py "$ds" "$dest" "$@"
