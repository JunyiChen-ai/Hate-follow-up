"""Posthoc errors only: canonical within scores and video GT classes; never imported by inference."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.eval.evaluate import within_video_macro
KEY='within_video_macro_ROC_AUC'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset');ap.add_argument('--root',type=Path,default=ROOT/'runs/20261213_reader_q35/scored');args=ap.parse_args();ds=args.dataset
 source=args.root/ds/'results/q35';old=ROOT/'runs/20261213_concerns/final'/ds/'results/full';out=args.root/ds/'diagnosis.json';assert not out.exists(),out
 paths={'main':source/'hmm_fixed/no_global','signed':source/'hmm_fixed/signed_global','raw':source/'hmm_fixed/raw_posterior','key':source/'key_only/no_global','locked':old}
 scores={name:{r['video_id']:np.asarray(r['score_curve']) for r in map(json.loads,(p/'predictions.jsonl').open()) if r['dataset']==ds and not r.get('error')} for name,p in paths.items()}
 assert all(x.keys()==scores['main'].keys() for x in scores.values())
 with np.load(ROOT/'data/gt_4fps'/f'{ds}.npz',allow_pickle=True) as g:gt={str(v):y for v,y,s in zip(g['video_ids'],g['y4'],g['split'],strict=True) if s=='test'}
 videos=[]
 for vid in sorted(gt.keys()&scores['main'].keys()):
  y=np.asarray(gt[vid]);assert np.isin(y,[0,1]).all();category='negative' if not y.any() else 'positive' if y.all() else 'mixed'
  w={name:within_video_macro({vid:y},{vid:pred[vid]})[KEY] for name,pred in scores.items()};assert w['main']==w['signed'] and w['main']==w['raw']
  videos.append(dict(video_id=vid,category=category,frames=len(y),positive_fraction=float(y.mean()),within=w,delta_W_pp=None if w['main'] is None else 100*(w['main']-w['locked']),mean_score={name:float(pred[vid].mean()) for name,pred in scores.items()}))
 mixed=[r for r in videos if r['delta_W_pp'] is not None];ranked=sorted(mixed,key=lambda r:r['delta_W_pp']);groups={k:dict(n=sum(r['category']==k for r in videos),mean_score={name:float(np.mean([r['mean_score'][name] for r in videos if r['category']==k])) for name in paths}) for k in ['negative','mixed','positive'] if any(r['category']==k for r in videos)}
 result=dict(dataset=ds,development_selected=True,purpose='posthoc diagnosis, no fitting or thresholds, no change to frozen R1',sources={k:str(v) for k,v in paths.items()},gt=str(ROOT/'data/gt_4fps'/f'{ds}.npz'),groups=groups,worst=ranked[:5],best=ranked[-5:],videos=videos)
 out.write_text(json.dumps(result,indent=2));print(json.dumps(dict(groups=groups,worst=ranked[:2],best=ranked[-2:]),indent=2));print('DONE')
if __name__=='__main__':main()
