"""Persist old transfer predictions for the canonical CLI, checking fixed test IDs."""
import json, socket, os, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/20261216_freeze'
def directory(method):
    dest=BASE/method
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'run.pid').write_text(str(os.getpid()))
    (dest/'config.json').write_text(json.dumps(dict(host=socket.gethostname(),command=sys.argv,code='export_transfer.py 2026-12-16',seeds=[234,2025,3407],checkpoint_root='runs/20261008_baselines',method=method),indent=2))
    return dest

def save(method,src,tgt,seed,preds):
    ids=set((ROOT/f'runs/20261008_baselines/cohort/{tgt}.txt').read_text().splitlines())
    assert preds.keys()==ids,(tgt,len(preds),ids-preds.keys())
    durations={r['video_id']:r['duration'] for r in map(json.loads,(ROOT/f'runs/20261008_baselines/sage/{tgt}/seed234/predictions.jsonl').open())}
    p=BASE/method/tgt/'results'/f'{src}_{seed}'
    p.mkdir(parents=True,exist_ok=False)
    with (p/'predictions.jsonl').open('x') as f:
        for v in sorted(ids):
            y=preds[v]
            assert len(y)>0 and np.isfinite(y).all()
            print(json.dumps(dict(dataset=tgt,video_id=v,duration=durations[v],method=method,score_curve=y.tolist(),intervals=[]),allow_nan=False),file=f)
