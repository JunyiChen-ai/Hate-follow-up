"""Registered waveform-input CPU screen. No labels before canonical evaluation."""
import argparse,json,math,os,socket,sys,time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm,rankdata
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.temporal import fixed_binary_logodds
NATIVE=ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl'

def read(path,ds):
    rr=[r for r in map(json.loads,path.open()) if r['dataset']==ds and not r.get('error')];out={r['video_id']:r for r in rr};assert len(out)==len(rr);return out

def or_odds(parts):
    out=parts[0]
    for p in parts[1:]:out=logsumexp(np.stack([out,p,out+p]),axis=0)
    return out

def observations(u,mode):
    x=np.where(np.isfinite(u),2*u,0);v=x[:,0]
    if mode=='no_audio':return [v,x[:,1]]
    if mode=='separate':return [v,x[:,1],x[:,2]]
    if mode=='product':return [v,x[:,1]+x[:,2]]
    x=u[:,1:];ok=np.isfinite(x);neg=np.where(ok,-.5*(x+1)**2,-np.inf);pos=np.where(ok,-.5*(x-1)**2,-np.inf);s=np.zeros(len(x));valid=ok.any(1);s[valid]=logsumexp(pos[valid],axis=1)-logsumexp(neg[valid],axis=1);return [v,s]

def frames(r,values):
    n=max(1,math.floor(r['duration']*4));t=(np.arange(n)+.5)/4;out=np.zeros(n);cover=np.zeros(n,int)
    for w,value in zip(r['extra']['windows'],values):
        mask=(t>=w['start'])&(t<w['end']);out[mask]=value;cover[mask]+=1
    assert (cover==1).all() and np.isfinite(out).all();return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('out',type=Path);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(args.out/'run.pid').write_text(str(os.getpid()));start=time.perf_counter()
    source=ROOT/'runs/20261213_waveform_only'/args.dataset/'results/predictions.jsonl';rows=read(NATIVE,args.dataset);audio=read(source,args.dataset);assert rows.keys()==audio.keys();entries=[[],[],[]];u={};keys={name:{} for name in ['raw_three','native_window','positive_native','native_signed']};globals={}
    for v,r in rows.items():
        a=audio[v];assert a['extra']['model']=='Qwen/Qwen2-Audio-7B-Instruct';assert r['duration']==a['duration'];wins=r['extra']['windows'];aws=a['extra']['windows'];assert [(w['start'],w['end']) for w in wins]==[(w['start'],w['end']) for w in aws];u[v]=np.full((len(wins),3),np.nan);three=[];native=[];positive=[];globals[v]=float(r['extra']['z_video'])
        for i,(w,aw) in enumerate(zip(wins,aws)):
            values=[w.get('z_visual'),w.get('z_speech'),aw['z_audio']];assert np.isfinite(values[2])
            for m,val in enumerate(values):
                if val is not None:entries[m].append((v,i,float(val)))
            nv=[float(x) for x in values[:2] if x is not None];native.append(max(nv));positive.append(max([0.]+nv));three.append(max(nv+[float(values[2])]))
        keys['raw_three'][v]=float(np.mean(three));keys['native_window'][v]=float(np.mean(native));keys['positive_native'][v]=float(np.mean(positive))
    for m,seq in enumerate(entries):
        x=np.array([z[2] for z in seq]);assert np.isfinite(x).all();y=norm.ppf((rankdata(x)-.5)/len(x))
        for (v,i,_),val in zip(seq,y):u[v][i,m]=val
    for mode in ['raw_three','native_window','positive_native']:
        sd=np.std(list(keys[mode].values()));assert sd>0;keys[mode]={v:x/sd for v,x in keys[mode].items()}
    sg=np.std(list(globals.values()));assert sg>0;keys['native_signed']={v:keys['native_window'][v]+globals[v]/sg for v in rows}
    modes=['product','mixture','separate','no_audio'];arms=list(keys)+['raw_logodds'];cfg=dict(code='experiments/20261213_waveform_only/score.py + src/temporal.py fixed_binary_logodds 2026-12-13',dataset=args.dataset,native=str(NATIVE),audio=str(source),modes=modes,k=[1,2],mean_windows=10,rank_amplitude=1,frame_rate=4,fit='unlabeled per-channel average-rank normal scores',status='development-selected input/simplification screen, not novelty claim',source_counts=[len(x) for x in entries]);(args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    for mode in modes:
        obs={v:observations(x,mode) for v,x in u.items()}
        for k in [1,2]:
            handles={};folder=args.out/(mode+'_k'+str(k))
            for arm in arms:
                d=folder/arm;d.mkdir(parents=True);handles[arm]=(d/'predictions.jsonl').open('x')
            for v,r in rows.items():
                p=frames(r,or_odds([fixed_binary_logodds(x,k) for x in obs[v]]));rank=(rankdata(p)-.5)/len(p)-.5;curves={name:vals[v]+rank for name,vals in keys.items()};curves['raw_logodds']=p
                for arm,c in curves.items():handles[arm].write(json.dumps(dict(method=mode+'_k'+str(k)+'_'+arm,dataset=args.dataset,video_id=v,duration=r['duration'],score_curve=c.tolist(),intervals=[]))+'\n')
            for f in handles.values():f.close()
            print('SCORES_DONE',mode,k,flush=True)
    for name,vals in keys.items():
        d=args.out/'key_only'/name;d.mkdir(parents=True)
        with (d/'predictions.jsonl').open('x') as f:
            for v,r in rows.items():f.write(json.dumps(dict(method='key_only_'+name,dataset=args.dataset,video_id=v,duration=r['duration'],score_curve=np.full(max(1,math.floor(r['duration']*4)),vals[v]).tolist(),intervals=[]))+'\n')
    (args.out/'time.json').write_text(json.dumps(dict(scoring_seconds=time.perf_counter()-start,new_calls=0,gpu_seconds=0)))
    from src.eval.evaluate_four_datasets import main as evaluate
    for p in args.out.glob('*/*/predictions.jsonl'):
        sys.argv=['evaluate','--predictions',str(p),'--gt-dir',str(ROOT/'data/gt_4fps'),'--out',str(p.parent/'metrics.json'),'--datasets',args.dataset];evaluate()
    print('DONE',flush=True)
if __name__=='__main__':main()
