#!/bin/bash
#SBATCH --job-name=q35-base-smoke
#SBATCH --partition=local-sc448960
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261213_q35_baselines/slurm_%j.out
set -euo pipefail
cd /home/junyi/Hate-follow-up
hostname
out="$1"
mkdir -p "$out"
test ! -e "$out/contract"
test ! -e "$out/results"
trap 'status=$?; cp "runs/20261213_q35_baselines/slurm_${SLURM_JOB_ID}.out" "$out/run.log"; exit "$status"' EXIT
export HF_HOME="$PWD/.cache/hf"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LF_ALT_COHORT_DIR="$PWD/runs/20261213_q35_baselines/inputs"
export LF_RUN_ROOT="$PWD/$out/results"
python_bin=/home/junyi/miniconda3/envs/HateVLM/bin/python
nvidia-smi
"$python_bin" -c 'import torch; print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0)); print(torch.cuda.mem_get_info())'
unset Q35_BASELINE_PROOF
"$python_bin" -u experiments/20261113_lf_baselines/q35_gpu_check.py "$out/contract"
for baseline in corevad anyanomaly mars; do
  export Q35_BASELINE_PROOF="$PWD/$out/proof/${baseline}_infer"
  "$python_bin" -u experiments/20261113_lf_baselines/run_q35.py "$baseline" infer --dataset HateMM --limit 1 --chunk 1 --workers 1
  export Q35_BASELINE_PROOF="$PWD/$out/proof/${baseline}_readout"
  "$python_bin" -u experiments/20261113_lf_baselines/run_q35.py "$baseline" readout --dataset HateMM --workers 1
done
for arm in vlm vlm_text; do
  export Q35_BASELINE_PROOF="$PWD/$out/proof/naive_${arm}"
  "$python_bin" -u experiments/20261113_lf_baselines/run_q35.py naive infer --arm "$arm" --dataset HateMM --limit 1 --chunk 1 --workers 1
done
echo DONE
