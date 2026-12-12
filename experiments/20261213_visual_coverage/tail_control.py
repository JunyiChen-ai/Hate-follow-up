"""Registered old-source tail-measure control; no GT before canonical evaluation."""
import argparse,json,math,os,socket,sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('out',type=Path);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(args.out/'run.pid').write_text(str(os.getpid()));source=ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl';rows={r['video_id']:r for r in map(json.loads,source.open()) if r['dataset']==args.dataset and not r.get('error')};assert len(rows)==(215 if args.dataset=='HateMM' else 118)
 means={};g={}
 for v,r in rows.items():
  wins=r['extra']['windows'];x=[max(w[k] for k in ['z_visual','z_speech'] if w.get(k) is not None) for w in wins];weights=[w['end']-w['start'] for w in wins];assert min(weights)>0 and abs(sum(weights)-r['duration'])<1e-8;means[v]=float(np.average(x,weights=weights));g[v]=r['extra']['z_video']
 sd=np.std(list(means.values()));sg=np.std(list(g.values()));assert sd>0 and sg>0;keys={'elapsed_no_global':{v:means[v]/sd for v in rows},'elapsed_signed_global':{v:means[v]/sd+g[v]/sg for v in rows}};reference=ROOT/'runs/20261213_visual_coverage/reference_scored'/args.dataset/'results/native';(args.out/'config.json').write_text(json.dumps(dict(source=str(source),reference=str(reference),weight='actual window end-start seconds',scale='own crossvideo standard deviation',global_term='original signed margin / own crossvideo std, or omitted',posterior='unchanged fixed80 HMM or phase2 HSMM reference',rank_amplitude=1,GT_read_before_evaluation=False,code='experiments/20261213_visual_coverage/tail_control.py 2026-12-13',development_selected=True),indent=2))
 for mode in ['hmm_fixed','hsmm_fixed']:
  preds={r['video_id']:r for r in map(json.loads,(reference/mode/'raw_posterior/predictions.jsonl').open())};assert preds.keys()==rows.keys();handles={}
  for arm in keys:
   p=args.out/mode/arm;p.mkdir(parents=True);handles[arm]=(p/'predictions.jsonl').open('x')
  for v,r in rows.items():
   raw=np.asarray(preds[v]['score_curve']);assert preds[v]['duration']==r['duration'] and len(raw)==max(1,math.floor(r['duration']*4)) and np.isfinite(raw).all();rank=(rankdata(raw)-.5)/len(raw)-.5
   for arm,values in keys.items():handles[arm].write(json.dumps(dict(method=mode+'_'+arm,dataset=args.dataset,video_id=v,duration=r['duration'],score_curve=(values[v]+rank).tolist(),intervals=[]))+'\n')
  for f in handles.values():f.close()
 for arm,values in keys.items():
  p=args.out/'key_only'/arm;p.mkdir(parents=True)
  with (p/'predictions.jsonl').open('x') as f:
   for v,r in rows.items():f.write(json.dumps(dict(method='key_'+arm,dataset=args.dataset,video_id=v,duration=r['duration'],score_curve=[values[v]]*max(1,math.floor(r['duration']*4)),intervals=[]))+'\n')
 from src.eval.evaluate_four_datasets import main as evaluate
 for p in args.out.glob('*/*/predictions.jsonl'):
  sys.argv=['evaluate','--predictions',str(p),'--gt-dir',str(ROOT/'data/gt_4fps'),'--out',str(p.parent/'metrics.json'),'--datasets',args.dataset];evaluate()
 print('DONE',flush=True)
if __name__=='__main__':main()
