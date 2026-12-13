"""Cached global-question semantic control; GT only in canonical evaluator after outputs close."""
import argparse,json,os,socket,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
LOCAL=ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl'
BROAD=ROOT/'runs/20261014_m1_audio_bound/vl_aligned/vl_text_aligned/predictions.jsonl'
POST=ROOT/'runs/20261213_contrast_chain/r1'
KEYS=['frame_ROC_AUC','frame_PR_AUC','within_video_macro_ROC_AUC']
def load(p,ds):
 rows=[r for r in map(json.loads,p.open()) if r['dataset']==ds and not r.get('error')];d={r['video_id']:r for r in rows};assert len(d)==len(rows)==(215 if ds=='HateMM' else 118);return d

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('out',type=Path);args=ap.parse_args();ds=args.dataset;args.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(args.out/'run.pid').write_text(str(os.getpid()));start=time.perf_counter()
 a,b=load(LOCAL,ds),load(BROAD,ds);ids=list(a);assert a.keys()==b.keys()
 for v in ids:assert a[v]['duration']==b[v]['duration'] and a[v]['extra']['prefix_tokens']==b[v]['extra']['prefix_tokens']
 m=np.array([np.mean([max(w[k] for k in ['z_visual','z_speech'] if w.get(k) is not None) for w in a[v]['extra']['windows']]) for v in ids]);g=np.array([b[v]['extra']['z_video'] for v in ids]);s=np.array([a[v]['extra']['z_video'] for v in ids]);assert all(np.isfinite(x).all() and x.std()>0 for x in [m,g,s]);ks={'broad':m/m.std()+g/g.std(),'scope':m/m.std()+s/s.std(),'no_global':m/m.std()}
 cfg=dict(host=socket.gethostname(),dataset=ds,code='experiments/20261213_global_semantics/score.py 2026-12-13',development_selected=True,local_source=str(LOCAL),global_source=str(BROAD),posterior_source=str(POST/ds),main='fixed_hsmm/broad',rank_amplitude=1,new_diagnostic_model_calls=0,extra_deployment_global_queries_per_video=1,controls=['broad','scope','no_global','raw_posterior'],prefix_tokens_all_equal=True)
 (args.out/'config.json').write_text(json.dumps(cfg,indent=2));(args.out/'inputs.json').write_text(json.dumps([dict(video_id=v,window_mean=m[i],broad=g[i],scope=s[i]) for i,v in enumerate(ids)],indent=2));reference={}
 for mode in ['fixed_hmm','fixed_hsmm']:
  post=load(POST/ds/'results/original'/mode/'raw_posterior/predictions.jsonl',ds);assert post.keys()==a.keys()
  for name in [*ks,'raw_posterior']:
   folder=args.out/mode/name;folder.mkdir(parents=True)
   with (folder/'predictions.jsonl').open('x') as f:
    for i,v in enumerate(ids):
     r=post[v];raw=np.asarray(r['score_curve']);assert np.isfinite(raw).all() and r['duration']==a[v]['duration'];curve=raw if name=='raw_posterior' else ks[name][i]+((rankdata(raw)-.5)/len(raw)-.5)
     f.write(json.dumps(dict(method='global_semantics_'+mode+'_'+name,dataset=ds,video_id=v,duration=r['duration'],score_curve=curve.tolist(),intervals=[]))+'\n')
   if name!='broad':reference[str(folder.relative_to(args.out))]=POST/ds/'results/original'/mode/('signed_global' if name=='scope' else name)/'metrics.json'
  if mode=='fixed_hmm':lengths={v:len(post[v]['score_curve']) for v in ids}
 for name,k in {**ks,'global_broad':g,'global_scope':s}.items():
  folder=args.out/'key_only'/name;folder.mkdir(parents=True)
  with (folder/'predictions.jsonl').open('x') as f:
   for i,v in enumerate(ids):f.write(json.dumps(dict(method='global_semantics_key_'+name,dataset=ds,video_id=v,duration=a[v]['duration'],score_curve=[float(k[i])]*lengths[v],intervals=[]))+'\n')
 (args.out/'cost.json').write_text(json.dumps(dict(generation_seconds=time.perf_counter()-start,new_model_calls=0,new_GPU_seconds=0,base_reader_cost_retained=True,extra_global_questions_per_video_at_deployment=1),indent=2))
 from src.eval.evaluate_four_datasets import main as evaluate
 paths=list(args.out.glob('*/*/predictions.jsonl'));assert len(paths)==13
 for p in paths:sys.argv=['evaluate','--predictions',str(p),'--gt-dir',str(ROOT/'data/gt_4fps'),'--out',str(p.parent/'metrics.json'),'--datasets',ds];evaluate()
 checks={}
 for key,path in reference.items():
  x=next(r for r in json.loads((args.out/key/'metrics.json').read_text())['per_dataset'] if r['dataset']==ds);y=next(r for r in json.loads(path.read_text())['per_dataset'] if r['dataset']==ds);checks[key]=all(x[k]==y[k] for k in KEYS);assert checks[key],key
 (args.out/'reproduction.json').write_text(json.dumps(checks,indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
