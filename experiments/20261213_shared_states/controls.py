"""Matched emitters and posterior readout, no GT."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.temporal import build_chain,CELL
from model import pack,emit,posterior


def matched(seqs,draws,scale2):
    x,lengths=pack(seqs);obs=np.isfinite(x);prior=np.where(obs,student_t.logpdf(np.nan_to_num(x),df=4,loc=0,scale=np.sqrt(scale2)),0).sum(-1)
    logs={name:[[],[]] for name in ['fixed_hmm','fixed_hsmm']};fallback=0;map_sum=np.zeros(x.shape[:2])
    for mu,var,beta in zip(*(draws[q] for q in ['mu','var','beta']),strict=True):
        E=emit(x,mu,var);positive=(mu>0).any(-1);parts=[]
        for yes in [False,True]:
            choose=positive==yes
            if choose.any():parts.append(logsumexp(E[:,:,choose]+np.log(beta[choose]),axis=-1)-np.log(beta[choose].sum()))
            else:parts.append(prior);fallback+=1
        binary=np.stack(parts,axis=-1)
        transition=np.log(np.array([[.9,.1],[.1,.9]]))
        for i,n in enumerate(lengths):
            delta=np.empty((n,2));back=np.zeros((n,2),int);delta[0]=binary[0,i]-np.log(2)
            for j in range(1,n):
                v=delta[j-1,:,None]+transition;back[j]=np.argmax(v,axis=0);delta[j]=binary[j,i]+v.max(0)
            path=np.zeros(n,int);path[-1]=np.argmax(delta[-1])
            for j in range(n-2,-1,-1):path[j]=back[j+1,path[j+1]]
            map_sum[:n,i]+=path
        for name,k in [('fixed_hmm',1),('fixed_hsmm',2)]:
            chain=build_chain(k,CELL*10,CELL*10,.5);A=chain['A'];pi=chain['pi0'][:2*k]
            # Structural zero probabilities are expected in the phase chain.
            with np.errstate(divide='ignore'):lg=posterior(np.repeat(binary,k,axis=-1),lengths,A,pi)
            for yes in [0,1]:logs[name][yes].append(logsumexp(lg[:,:,chain['hb']==yes],axis=-1))
    scores={}
    for name,values in logs.items():
        z=logsumexp(values[1],axis=0)-logsumexp(values[0],axis=0)
        scores[name]=[z[:l,i] for i,l in enumerate(lengths)]
        assert all(np.isfinite(a).all() for a in scores[name])
    scores['map_fixed_hmm']=[map_sum[:l,i]/len(draws['mu']) for i,l in enumerate(lengths)]
    return scores,{'absent_semantic_class_draws':fallback}
