"""Registered known smoothing controls. Labels are read only by the canonical evaluator."""
import argparse,json,math,os,socket,sys,time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm,rankdata
from scipy.ndimage import uniform_filter1d,gaussian_filter1d,median_filter
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.temporal import fixed_binary_logodds
from model import BETA0,edge_penalties,controlled_penalties,chain_logodds
MODES=['contrast','mean','shifted','fixed_hmm','fixed_hsmm','independent','moving_pre','gaussian_pre','median_pre','moving_post','gaussian_post','median_post']

def upsample(r,z):
 t=(np.arange(max(1,math.floor(r['duration']*4)))+.5)/4;out=np.zeros(len(t));counts=np.zeros(len(t),int)
 for w,x in zip(r['extra']['windows'],z,strict=True):
  mask=(t>=w['start'])&(t<w['end']);out[mask]=x;counts[mask]+=1
 assert (counts==1).all() and np.isfinite(out).all();return out

def smooth(x,name):
 if name=='moving':return uniform_filter1d(x,size=3,mode='nearest')
 if name=='gaussian':return gaussian_filter1d(x,sigma=1,radius=3,mode='nearest')
 assert name=='median';return median_filter(x,size=3,mode='nearest')

def decode(x,edges,mode):
 if mode in ['contrast','mean','shifted']:
  parts=[chain_logodds(x[:,j],controlled_penalties(edges[j][0],edges[j][1],mode)) for j in range(2)]
 elif mode in ['fixed_hmm','fixed_hsmm']:
  parts=[fixed_binary_logodds(x[:,j],1 if mode=='fixed_hmm' else 2) for j in range(2)]
 else:
  parts=[x[:,j] for j in range(2)]
  if mode.endswith('_pre'):parts=[smooth(p,mode.split('_')[0]) for p in parts]
 z=logsumexp(np.stack([parts[0],parts[1],parts[0]+parts[1]]),axis=0)
 if mode.endswith('_post'):z=smooth(z,mode.split('_')[0])
 assert np.isfinite(z).all();return z

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('out',type=Path);ap.add_argument('--source',type=Path,default=ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(args.out/'run.pid').write_text(str(os.getpid()));start=time.perf_counter()
 cfg=dict(dataset=args.dataset,source=str(args.source),code='experiments/20261213_contrast_chain/{model,score}.py 2026-12-13',known_smoothing_control=True,novelty_claim=False,development_selected=True,modes=MODES,unary_normal_rank_amplitude=2,beta0=BETA0,scale='within-video mean squared difference over doubly observed edges; zero scale gives unit weights',missing_edge_weight=1,rank_amplitude=1,fixed_mean_windows=10,fixed_k=[1,2],moving_size=3,gaussian_sigma=1,gaussian_radius=3,median_size=3,boundary='nearest');(args.out/'config.json').write_text(json.dumps(cfg,indent=2))
 rows=[r for r in map(json.loads,args.source.open()) if r['dataset']==args.dataset and not r.get('error')];assert len(rows)==(215 if args.dataset=='HateMM' else 118) and len({r['video_id'] for r in rows})==len(rows)
 evidence={r['video_id']:np.zeros((len(r['extra']['windows']),2)) for r in rows};observed={v:np.zeros_like(x,dtype=bool) for v,x in evidence.items()}
 for j,key in enumerate(['z_visual','z_speech']):
  entries=[(r['video_id'],i,w[key]) for r in rows for i,w in enumerate(r['extra']['windows']) if w.get(key) is not None];values=np.array([t[2] for t in entries]);assert np.isfinite(values).all();u=2*norm.ppf((rankdata(values)-.5)/len(entries))
  for (v,i,_),a in zip(entries,u,strict=True):evidence[v][i,j]=a;observed[v][i,j]=True
 assert all(o[:,0].all() for o in observed.values());common_transform_seconds=time.perf_counter()-start;timer=time.perf_counter();edges={};edge_records=[]
 for r in rows:
  v=r['video_id'];edges[v]=[edge_penalties(evidence[v][:,j],observed[v][:,j]) for j in range(2)]
  for j,(beta,valid,scale) in enumerate(edges[v]):
   shifted=controlled_penalties(beta,valid,'shifted');edge_records.append(dict(video_id=v,modality=['V','S'][j],n_edges=len(beta),valid_edges=int(valid.sum()),scale_squared=scale,beta=beta.tolist(),valid=valid.tolist(),shifted_changed_edges=int(np.count_nonzero(beta!=shifted))))
 edge_seconds=time.perf_counter()-timer;(args.out/'edges.json').write_text(json.dumps(edge_records,indent=2));means={r['video_id']:float(np.mean([max(w[k] for k in ['z_visual','z_speech'] if w.get(k) is not None) for w in r['extra']['windows']])) for r in rows};glob={r['video_id']:r['extra']['z_video'] for r in rows};sd=np.std(list(means.values()));sg=np.std(list(glob.values()));assert sd>0 and sg>0;keys={'no_global':{v:a/sd for v,a in means.items()},'signed_global':{v:means[v]/sd+glob[v]/sg for v in means}};cost={}
 for mode in MODES:
  handles={}
  for name in [*keys,'raw_posterior']:
   path=args.out/'original'/mode/name;path.mkdir(parents=True);handles[name]=(path/'predictions.jsonl').open('x')
  seconds=0
  for r in rows:
   v=r['video_id'];timer=time.perf_counter();z=decode(evidence[v],edges[v],mode);seconds+=time.perf_counter()-timer;raw=upsample(r,z);rank=(rankdata(raw)-.5)/len(raw)-.5;curves={name:k[v]+rank for name,k in keys.items()};curves['raw_posterior']=raw
   for name,curve in curves.items():handles[name].write(json.dumps(dict(method='known_contrast_control_'+mode+'_'+name,dataset=args.dataset,video_id=v,duration=r['duration'],score_curve=curve.tolist(),intervals=[]))+'\n')
  for f in handles.values():f.close()
  cost[mode]=seconds
 for name,k in {**keys,'global':glob}.items():
  path=args.out/'original'/'key_only'/name;path.mkdir(parents=True)
  with (path/'predictions.jsonl').open('x') as f:
   for r in rows:f.write(json.dumps(dict(method='known_control_key_'+name,dataset=args.dataset,video_id=r['video_id'],duration=r['duration'],score_curve=[k[r['video_id']]]*max(1,math.floor(r['duration']*4)),intervals=[]))+'\n')
 (args.out/'cost.json').write_text(json.dumps(dict(common_transform_seconds=common_transform_seconds,edge_construction_seconds=edge_seconds,decoder_seconds=cost,all_generation_wall_seconds=time.perf_counter()-start,new_model_calls=0,new_GPU_seconds=0,old_Reader_cost_not_removed=True),indent=2))
 from src.eval.evaluate_four_datasets import main as evaluate
 paths=list(args.out.glob('original/*/*/predictions.jsonl'));assert len(paths)==39
 for p in paths:
  sys.argv=['evaluate','--predictions',str(p),'--gt-dir',str(ROOT/'data/gt_4fps'),'--out',str(p.parent/'metrics.json'),'--datasets',args.dataset];evaluate()
 metric_keys=['frame_ROC_AUC','frame_PR_AUC','within_video_macro_ROC_AUC'];reference=ROOT/'runs/20261213_concerns/final'/args.dataset/'results/hmm_fixed/metrics.json';actual=args.out/'original/fixed_hmm/signed_global/metrics.json';a=next(r for r in json.loads(actual.read_text())['per_dataset'] if r['dataset']==args.dataset);b=next(r for r in json.loads(reference.read_text())['per_dataset'] if r['dataset']==args.dataset)
 for k in metric_keys:np.testing.assert_allclose(a[k],b[k],atol=1e-12,rtol=0)
 (args.out/'reproduction.json').write_text(json.dumps(dict(reference=str(reference),actual=str(actual),metrics={k:a[k] for k in metric_keys},all_exact=all(a[k]==b[k] for k in metric_keys)),indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
