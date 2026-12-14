#!/usr/bin/env bash
#SBATCH --job-name=hs-cached
#SBATCH --partition=local-sc448960
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261214_supplement/cost/slurm_%j.out
set -euo pipefail
cd /home/junyi/Hate-follow-up
hostname
nvidia-smi
C=$PWD/.cache
export LF_RUN_ROOT=$PWD/runs/20261214_supplement/cost/$SLURM_JOB_ID
export LF_BASELINES_RUNS=$PWD/runs/20261214_supplement/cost/inputs
mkdir "$LF_RUN_ROOT"
echo $$ > "$LF_RUN_ROOT/run.pid"
trap 'cp "runs/20261214_supplement/cost/slurm_${SLURM_JOB_ID}.out" "$LF_RUN_ROOT/run.log"' EXIT
export HF_HOME=$C/hf HF_HUB_OFFLINE=1 TMPDIR=$C/tmp XDG_CACHE_HOME=$C/xdg VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/torchinductor TRITON_CACHE_DIR=$C/triton MPLCONFIGDIR=$C/mpl VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$MPLCONFIGDIR"
HF=$HOME/miniconda3/envs/HateVLM/bin/python
VL=$C/envs/hs_vllm/bin/python
X=experiments/20261113_lf_baselines/cache_benchmark.py
echo '{"panel":"preflight/timing/HateMM.jsonl","gpu":"RTX 5090","code":"cache_benchmark.py 2026-12-14"}' > "$LF_RUN_ROOT/config.json"
rc=0
for m in ${METHODS:-naive corevad mars eventvad probevad anyanomaly};do
  case "$m" in
    naive|probevad) "$HF" "$X" "$m" infer || { rc=1;continue; };;
    *) "$VL" "$X" "$m" infer && "$HF" "$X" "$m" readout || { rc=1;continue; };;
  esac
  "$HF" "$X" "$m" raster || rc=1
done
if ((rc));then echo FAILED;exit 1;fi
echo DONE
