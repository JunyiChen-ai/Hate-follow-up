"""Run an existing baseline protocol through its explicit same-folder Q35 runtime."""
import argparse
import functools
import importlib
import json
import os
from pathlib import Path
import socket
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('baseline',choices=['corevad','anyanomaly','mars','naive']);a,rest=ap.parse_known_args()
    assert '--dataset' in rest and rest[rest.index('--dataset')+1] in ['HateMM','HateClipSeg']
    out=Path(os.environ['LF_RUN_ROOT']).resolve();assert out.is_relative_to(ROOT/'runs') and out!=ROOT/'runs/20261113_lf_baselines'
    import torch
    import transformers
    import vllm_common as Q
    from q35_runtime import MODEL,Q35Judge,Engine,costs
    import src.mllm_judge as judge_module
    Q.MODEL=MODEL;Q.Engine=Engine;Q.Scorer=functools.partial(Q.Scorer,model=MODEL);judge_module.Judge=Q35Judge
    Q.L.git_version=lambda:'experiments/20261113_lf_baselines original protocols + run_q35/q35_runtime 2026-12-13'
    name={'corevad':'corevad_q3vl','anyanomaly':'anyanomaly_q3vl','mars':'mars_q3vl','naive':'naive_prompt'}[a.baseline];module=importlib.import_module(name)
    if a.baseline=='naive':
        assert '--arm' in rest and rest[rest.index('--arm')+1] in ['vlm','vlm_text']
        module.MODELS['vlm']=MODEL;module.MODELS['vlm_text']=MODEL
    meta=out/'runtime';meta.mkdir(parents=True,exist_ok=True);i=0
    while (meta/f'{a.baseline}_{i:04d}.json').exists():i+=1
    p=meta/f'{a.baseline}_{i:04d}.json';cfg=dict(host=socket.gethostname(),model=MODEL,weight_path='data/assets/Qwen3.5-9B',thinking=False,generation='serial greedy; within-request cache only',readout='complete forward; reset rope; fp32 constrained head',baseline_module=name,command=sys.argv,torch=torch.__version__,transformers=transformers.__version__,seed=0,legacy_method_aliases_retained=True,code='experiments/20261113_lf_baselines/{run_q35,q35_runtime}.py 2026-12-13',GT_used_for_inference=False)
    cfg['cohort_directory']=Q.L.ALT_COHORT_DIR or Q.L.COHORT_DIR
    cfg['alternative_cohort_evaluation_disabled']=bool(Q.L.ALT_COHORT_DIR)
    p.write_text(json.dumps(cfg,indent=2));torch.manual_seed(0);sys.argv=[str(Path(module.__file__)),*rest];start=time.perf_counter()
    cfg['completed']=False
    try:
        module.main()
        cfg['completed']=True
    finally:
        cfg.update(elapsed_seconds=time.perf_counter()-start,model_costs=costs());p.write_text(json.dumps(cfg,indent=2,default=str))
if __name__=='__main__':main()
