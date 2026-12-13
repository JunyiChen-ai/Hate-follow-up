"""Frozen simple temporal/readout controls for the original8B/local-ASR Reader; GT only evaluator."""
import argparse,json,math,os,socket,sys,time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm,rankdata
from scipy.ndimage import uniform_filter1d,gaussian_filter1d,median_filter
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.temporal import fixed_binary_logodds

def upsample(r,values):
 t=(np.arange(max(1,math.floor(r['duration']*4)))+.5)/4;y=np.zeros(len(t));counts=np.zeros(len(t),int)
 for w,v in zip(r['extra']['windows'],values,strict=True):
  sel=(t>=w['start'])&(t<w['end']);y[sel]=v;counts[sel]+=1
 assert (counts==1).all() and np.isfinite(y).all();return y

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset');ap.add_argument('source',type=Path);ap.add_argument('out',type=Path);ap.add_argument('--shift-speech',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(args.out/'run.pid').write_text(str(os.getpid()));start=time.perf_counter();sourcecfg=json.loads((args.source/'config.json').read_text());assert sourcecfg['model']=='Qwen/Qwen3-VL-8B-Instruct'
 modes=['independent','hmm_fixed','hsmm_fixed','moving_3','gaussian_3','median_3'];keys=['no_global','signed_global'];cfg=dict(code='experiments/20261213_local_asr_onebest/score.py 2026-12-13',source=str(args.source),dataset=args.dataset,shift_speech=args.shift_speech,video_key='unshifted actual raw readings in every arm',modes=modes,mean_windows=10,k=[1,2],smoothing=dict(moving_size=3,gaussian_sigma=1,gaussian_radius=3,median_size=3,boundary='nearest'),readouts=keys+['raw_posterior'],rank_amplitude=1,development_selected=True);(args.out/'config.json').write_text(json.dumps(cfg,indent=2))
 for arm in ['reader']:
  rows=[r for r in map(json.loads,(args.source/'predictions.jsonl').open()) if r['dataset']==args.dataset and not r.get('error')];assert len(rows)==(215 if args.dataset=='HateMM' else 118);assert len({r['video_id'] for r in rows})==len(rows);assert all(r['extra'].get('model','Qwen/Qwen3-VL-8B-Instruct')=='Qwen/Qwen3-VL-8B-Instruct' for r in rows)
  evidence={r['video_id']:np.zeros((len(r['extra']['windows']),2)) for r in rows};means={r['video_id']:np.mean([max(w[m] for m in ['z_visual','z_speech'] if w.get(m) is not None) for w in r['extra']['windows']]) for r in rows};globalvals={r['video_id']:r['extra']['z_video'] for r in rows}
  for m,key in enumerate(['z_visual','z_speech']):
   entries=[(r['video_id'],i,w[key]) for r in rows for i,w in enumerate(r['extra']['windows']) if w.get(key) is not None];u=2*norm.ppf((rankdata([x[2] for x in entries])-.5)/len(entries))
   for (v,i,_),value in zip(entries,u):evidence[v][i,m]=value
  shifted=[]
  if args.shift_speech:
   for r in rows:
    v=r['video_id'];indices=[i for i,w in enumerate(r['extra']['windows']) if w.get('z_speech') is not None];old=evidence[v][indices,1].copy();evidence[v][indices,1]=np.roll(old,1);shifted.append(dict(video_id=v,observed_speech=len(indices),changed=int(np.count_nonzero(old!=evidence[v][indices,1]))))
  (args.out/'alignment_control.json').write_text(json.dumps(dict(shift_speech=args.shift_speech,records=shifted,missingness_and_unshifted_key_preserved=True),indent=2))
  sd=np.std(list(means.values()));sg=np.std(list(globalvals.values()));assert sd>0 and sg>0;keyvalues={'no_global':{v:x/sd for v,x in means.items()},'signed_global':{v:means[v]/sd+globalvals[v]/sg for v in means}}
  for mode in modes:
   handles={}
   for readout in keys+['raw_posterior']:
    folder=args.out/arm/mode/readout;folder.mkdir(parents=True);handles[readout]=(folder/'predictions.jsonl').open('x')
   for r in rows:
    v=r['video_id'];x=evidence[v];parts=[fixed_binary_logodds(x[:,m],1 if mode=='hmm_fixed' else 2) for m in range(2)] if mode in ['hmm_fixed','hsmm_fixed'] else [x[:,m] for m in range(2)];z=logsumexp(np.stack([parts[0],parts[1],parts[0]+parts[1]]),axis=0)
    if mode=='moving_3':z=uniform_filter1d(z,size=3,mode='nearest')
    if mode=='gaussian_3':z=gaussian_filter1d(z,sigma=1,radius=3,mode='nearest')
    if mode=='median_3':z=median_filter(z,size=3,mode='nearest')
    raw=upsample(r,z);rank=(rankdata(raw)-.5)/len(raw)-.5;curves={name:vals[v]+rank for name,vals in keyvalues.items()};curves['raw_posterior']=raw
    for name,c in curves.items():handles[name].write(json.dumps(dict(method=arm+'_'+mode+'_'+name,dataset=args.dataset,video_id=v,duration=r['duration'],score_curve=c.tolist(),intervals=[]))+'\n')
   for f in handles.values():f.close()
  for name,vals in keyvalues.items():
   folder=args.out/arm/'key_only'/name;folder.mkdir(parents=True)
   with (folder/'predictions.jsonl').open('x') as f:
    for r in rows:f.write(json.dumps(dict(method=arm+'_key_'+name,dataset=args.dataset,video_id=r['video_id'],duration=r['duration'],score_curve=[vals[r['video_id']]]*max(1,math.floor(r['duration']*4)),intervals=[]))+'\n')
  folder=args.out/arm/'key_only'/'global';folder.mkdir(parents=True)
  with (folder/'predictions.jsonl').open('x') as f:
   for r in rows:f.write(json.dumps(dict(method=arm+'_global_only',dataset=args.dataset,video_id=r['video_id'],duration=r['duration'],score_curve=[globalvals[r['video_id']]]*max(1,math.floor(r['duration']*4)),intervals=[]))+'\n')
 (args.out/'cost.json').write_text(json.dumps(dict(generation_seconds=time.perf_counter()-start,new_model_calls=0,new_GPU_seconds=0,collection_and_deployment_costs_separate=True),indent=2))
 from src.eval.evaluate_four_datasets import main as evaluate
 for p in args.out.glob('*/*/*/predictions.jsonl'):
  sys.argv=['evaluate','--predictions',str(p),'--gt-dir',str(ROOT/'data/gt_4fps'),'--out',str(p.parent/'metrics.json'),'--datasets',args.dataset];evaluate()
 print('DONE',flush=True)
if __name__=='__main__':main()
