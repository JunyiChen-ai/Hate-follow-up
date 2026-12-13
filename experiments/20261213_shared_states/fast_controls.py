"""Same registered matched controls, vectorized video batch and scaled FB."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.temporal import build_chain,CELL
from model import pack,emit
from fast_posterior import group_marginals


def viterbi(binary,lengths):
    n,b,_=binary.shape;delta=np.zeros_like(binary);back=np.zeros_like(binary,dtype=int);trans=np.log([[.9,.1],[.1,.9]])
    delta[0]=binary[0]-np.log(2)
    for t in range(1,n):
        ids=np.flatnonzero(lengths>t);val=delta[t-1,ids,:,None]+trans
        back[t,ids]=val.argmax(1);delta[t,ids]=binary[t,ids]+val.max(1)
    path=np.zeros((n,b),int)
    for t in range(n-1,-1,-1):
        last=np.flatnonzero(lengths==t+1);path[t,last]=delta[t,last].argmax(-1)
        ongoing=np.flatnonzero(lengths>t+1)
        if len(ongoing):path[t,ongoing]=back[t+1,ongoing,path[t+1,ongoing]]
    return path


def matched_fast(seqs,draws,scale2,progress=None):
    x,lengths=pack(seqs);obs=np.isfinite(x);prior=np.where(obs,student_t.logpdf(np.nan_to_num(x),df=4,loc=0,scale=np.sqrt(scale2)),0).sum(-1)
    logs={name:[[],[]] for name in ['fixed_hmm','fixed_hsmm']};fallback=0;numeric_fallback=0;map_sum=np.zeros(x.shape[:2])
    for idx,(mu,var,beta) in enumerate(zip(*(draws[q] for q in ['mu','var','beta']),strict=True)):
        E=emit(x,mu,var);positive=(mu>0).any(-1);parts=[]
        for yes in [False,True]:
            choose=positive==yes
            if choose.any():parts.append(logsumexp(E[:,:,choose]+np.log(beta[choose]),axis=-1)-np.log(beta[choose].sum()))
            else:parts.append(prior);fallback+=1
        binary=np.stack(parts,axis=-1);map_sum+=viterbi(binary,lengths)
        for name,k in [('fixed_hmm',1),('fixed_hsmm',2)]:
            chain=build_chain(k,CELL*10,CELL*10,.5)
            le,ln,f=group_marginals(np.repeat(binary,k,axis=-1),lengths,chain['A'],chain['pi0'][:2*k],chain['hb']==1);numeric_fallback+=f
            logs[name][0].append(ln);logs[name][1].append(le)
        if progress and idx%100==0:progress(idx,len(draws['mu']),numeric_fallback)
    scores={}
    for name,values in logs.items():
        z=logsumexp(values[1],axis=0)-logsumexp(values[0],axis=0);scores[name]=[z[:l,i] for i,l in enumerate(lengths)];assert all(np.isfinite(a).all() for a in scores[name])
    scores['map_fixed_hmm']=[map_sum[:l,i]/len(draws['mu']) for i,l in enumerate(lengths)]
    return scores,dict(absent_semantic_class_draws=fallback,log_domain_fallback_video_draws=numeric_fallback)
