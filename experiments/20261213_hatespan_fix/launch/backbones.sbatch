#!/usr/bin/env bash
#SBATCH --job-name=hs-backbones
#SBATCH --partition=local-sc448960
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261214_supplement/slurm_%j.out
set -euo pipefail
cd /home/junyi/Hate-follow-up
hostname
export HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=$PWD/.cache/triton CUDA_CACHE_PATH=$PWD/.cache/cuda
ds=$1
mode=$2
dest="runs/20261214_supplement/$3/$ds"
mkdir -p "$dest"
echo $$ >"$dest/run.pid"
trap 'cp "runs/20261214_supplement/slurm_${SLURM_JOB_ID}.out" "$dest/slurm_${SLURM_JOB_ID}.log"' EXIT
nvidia-smi
failed=0
for tag in ${TAGS:-q3vl-2b q3vl-4b q25vl-7b internvl35-8b llava-ov-7b gemma3-12b}; do
    if ! /home/junyi/miniconda3/envs/HateVLM/bin/python -u experiments/20261213_hatespan_fix/backbones.py "$ds" "$mode" "$tag" "$dest" --limit "${4:-0}"; then
        echo FAILED "$tag"
        failed=1
    fi
done
if [[ $failed -ne 0 ]]; then exit 1; fi
echo DONE
