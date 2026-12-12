#!/usr/bin/env bash
#SBATCH --job-name=visual-cuda-probe
#SBATCH --partition=local-sc448960
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=runs/20261213_visual_coverage/cuda_probe_%j.out
set -euo pipefail
cd /home/junyi/Hate-follow-up
hostname
nvidia-smi
/home/junyi/miniconda3/envs/HateVLM/bin/python -u - <<'PY'
import os,stat
from pathlib import Path
import torch
print('torch',torch.__version__)
for key in ['CUDA_VISIBLE_DEVICES','SLURM_JOB_ID','SLURM_JOB_GPUS','SLURM_STEP_GPUS','LD_LIBRARY_PATH']:print(key,os.environ.get(key))
print('cgroup',Path('/proc/self/cgroup').read_text())
for p in Path('/dev').glob('nvidia*'):
 try:
  s=p.stat();print(str(p),stat.filemode(s.st_mode),s.st_rdev,os.access(p,os.R_OK|os.W_OK))
 except OSError as e:print(type(e).__name__,str(e))
print('available',torch.cuda.is_available());torch.manual_seed(0);x=torch.randn(8,device='cuda');print('tensor',x.tolist());print('device',torch.cuda.get_device_name());print('memory',torch.cuda.mem_get_info());print('DONE')
PY
