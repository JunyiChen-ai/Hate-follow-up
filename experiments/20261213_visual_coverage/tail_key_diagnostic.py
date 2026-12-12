"""No-GT measure diagnostic: equal-window mean versus elapsed-time mean, no scores emitted."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];source=ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl';records=list(map(json.loads,source.open()));out={}
for ds in ['HateMM','HateClipSeg']:
 seq=[]
 for r in records:
  if r['dataset']!=ds or r.get('error'):continue
  w=r['extra']['windows'];x=np.array([max(z[k] for k in ['z_visual','z_speech'] if z.get(k) is not None) for z in w]);length=np.array([z['end']-z['start'] for z in w]);assert (length>0).all() and abs(length.sum()-r['duration'])<1e-8
  seq.append(dict(video_id=r['video_id'],windows=len(w),duration=r['duration'],tail_seconds=float(length[-1]),equal_mean=float(x.mean()),elapsed_mean=float(np.average(x,weights=length)),difference=float(np.average(x,weights=length)-x.mean())))
 sd=np.std([r['equal_mean'] for r in seq]);d=np.array([r['difference'] for r in seq])/sd
 out[ds]=dict(videos=len(seq),equal_mean_std=float(sd),median_abs_difference_std=float(np.median(abs(d))),max_abs_difference_std=float(max(abs(d))),quantiles_abs_difference_std=np.percentile(abs(d),[50,90,95,100]).tolist(),tail_under_one=sum(r['tail_seconds']<1 for r in seq),largest_absolute=[r for r in sorted(seq,key=lambda r:abs(r['difference']),reverse=True)[:10]],all_videos=seq)
out.update(source=str(source),GT_read=False,scoring_performed=False,code='experiments/20261213_visual_coverage/tail_key_diagnostic.py 2026-12-13');dest=ROOT/'runs/20261213_visual_coverage/coverage/tail_key_diagnostic.json';dest.write_text(json.dumps(out,indent=2));print(json.dumps({ds:{k:v for k,v in out[ds].items() if k not in ['all_videos','largest_absolute']} for ds in ['HateMM','HateClipSeg']},indent=2))
