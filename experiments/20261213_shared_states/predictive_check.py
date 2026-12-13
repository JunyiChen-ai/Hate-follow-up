"""No-GT conditional model checks; not a method-performance evaluation."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from model import pack,categorical
ROOT=Path(__file__).resolve().parents[2]

def stats(x):
    values={}
    for m,name in enumerate(['visual','speech']):
        a=x[:,:,m];counts=np.isfinite(a).sum(0);means=np.nansum(a,axis=0)/np.maximum(counts,1);good=counts>0
        within=np.nansum((a-means[None])**2,axis=0)/np.maximum(counts,1)
        diff=np.diff(a,axis=0);diff=diff[np.isfinite(diff)]
        values[name+'_global_variance']=float(np.nanvar(a));values[name+'_between_video_mean_variance']=float(np.var(means[good]));values[name+'_mean_within_video_variance']=float(np.mean(within[good]));values[name+'_median_abs_adjacent_diff']=float(np.median(abs(diff)))
    return values

def main():
    p=argparse.ArgumentParser();p.add_argument('fit_root',type=Path);p.add_argument('out',type=Path);args=p.parse_args();result={};rows=list(map(json.loads,(ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl').open()))
    for ds in ['HateMM','HateClipSeg']:
        rr=sorted([r for r in rows if r['dataset']==ds and not r.get('error')],key=lambda r:r['video_id']);seqs=[np.array([[w.get('z_visual'),w.get('z_speech')] for w in r['extra']['windows']],float) for r in rr];x,lengths=pack(seqs);present=np.isfinite(x);d=dict(np.load(args.fit_root/ds/'full/draws.npz'));rng=np.random.default_rng(20261213);sim=[]
        for j in np.linspace(0,len(d['mu'])-1,128,dtype=int):
            mu,var,A,pi=[d[q][j] for q in ['mu','var','A','pi']];state=rng.choice(len(pi),size=len(rr),p=pi);rep=np.full_like(x,np.nan)
            for t in range(len(x)):
                ids=np.flatnonzero(lengths>t)
                if t:state[ids]=categorical(A[state[ids]],rng)
                rep[t,ids]=mu[state[ids]]+np.sqrt(var[state[ids]])*rng.normal(size=(len(ids),2))
            rep[~present]=np.nan;sim.append(stats(rep))
        actual=stats(x);result[ds]=dict(fit=str(args.fit_root/ds/'full'),GT_read=False,draws=128,seed=20261213,warning='Conditional model-check diagnostics from stored numerical chains, not validated task probabilities or performance. No method parameters changed.',statistics={k:dict(observed=v,simulated_p10_p50_p90=np.quantile([r[k] for r in sim],[.1,.5,.9]).tolist()) for k,v in actual.items()})
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
