#!/usr/bin/env bash
#SBATCH --job-name=hs-timing
#SBATCH --partition=local-sc448960
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261214_supplement/slurm_%j.out
set -euo pipefail
cd /home/junyi/Hate-follow-up
hostname
export HF_HOME=$PWD/.cache/hf TORCH_HOME=$PWD/.cache/torch HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
nvidia-smi
P=/home/junyi/miniconda3/envs
D=experiments/20261213_hatespan_fix
for ds in HateMM HateClipSeg DeHate; do
  out=runs/20261214_supplement/${1:-timing}/$ds
  mkdir -p "$(dirname "$out")"
  mkdir "$out"
  echo $$ > "$out/run.pid"
  echo '{"code":"timing.py 2026-12-14","n":12,"gt_read":false}' > "$out/config.json"
  date +%s.%N > "$out/start"
  for step in extract align infer; do
    env=HateVLM
    if [[ $step == align ]];then env=HateVideo;fi
      "$P/$env/bin/python" -u "$D/timing.py" "$step" "$ds" "$out"
  done
  date +%s.%N > "$out/end"
  cp "runs/20261214_supplement/slurm_${SLURM_JOB_ID}.out" "$out/run.log"
done
echo DONE
