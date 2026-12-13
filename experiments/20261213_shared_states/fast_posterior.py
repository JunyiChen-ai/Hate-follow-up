"""Scaled group marginals with exact log-domain fallback; same posterior model."""
import numpy as np
from scipy.special import logsumexp
from model import forward,posterior,pack,emit


def group_marginals(E,lengths,A,pi,positive):
    n,b,k=E.shape;valid=np.arange(n)[:,None]<lengths[None]
    try:
        al,_,G,_=forward(E,lengths,A,pi);be=np.ones_like(E)
        with np.errstate(under='ignore',over='ignore',invalid='ignore',divide='ignore'):
            for t in range(n-2,-1,-1):
                ids=np.flatnonzero(lengths>t+1);z=(G[t+1,ids]*be[t+1,ids])@A.T
                be[t,ids]=z/z.sum(-1,keepdims=True)
            g=al*be;g/=g.sum(-1,keepdims=True)
            yes=g[:,:,positive].sum(-1);no=g[:,:,~positive].sum(-1)
            le=np.log(yes);ln=np.log(no)
        bad=valid&((yes<=1e-250)|(no<=1e-250)|~np.isfinite(yes)|~np.isfinite(no))
        videos=np.flatnonzero(bad.any(0))
    except AssertionError:
        le=np.zeros((n,b));ln=np.zeros((n,b));videos=np.arange(b)
    for i in videos:
        length=lengths[i]
        with np.errstate(divide='ignore'):lg=posterior(E[:length,i:i+1],np.array([length]),A,pi)[:,0]
        le[:length,i]=logsumexp(lg[:,positive],axis=-1);ln[:length,i]=logsumexp(lg[:,~positive],axis=-1)
    le[~valid]=0;ln[~valid]=0
    return le,ln,int(len(videos))


def semantic_scores_fast(seqs,draws,mode='full',progress=None):
    x,lengths=pack(seqs);event=[];nonevent=[];fallback=0
    for j,(mu,var,beta,A,pi) in enumerate(zip(*(draws[q] for q in ['mu','var','beta','A','pi']),strict=True)):
        E=emit(x,mu,var);positive=(mu>0).any(-1)
        if mode=='raw':
            lg=E+np.log(beta);lg-=logsumexp(lg,axis=-1)[:,:,None]
            le=logsumexp(lg[:,:,positive],axis=-1);ln=logsumexp(lg[:,:,~positive],axis=-1)
        else:le,ln,f=group_marginals(E,lengths,A,pi,positive);fallback+=f
        event.append(le);nonevent.append(ln)
        if progress and j%100==0:progress(j,len(draws['mu']),fallback)
    le=logsumexp(event,axis=0)-np.log(len(event));ln=logsumexp(nonevent,axis=0)-np.log(len(nonevent))
    result=[le[:n,i]-ln[:n,i] for i,n in enumerate(lengths)];assert all(np.isfinite(s).all() for s in result)
    return result,dict(log_event=le,log_nonevent=ln,event_draw=np.array(event),nonevent_draw=np.array(nonevent),log_domain_fallback_video_draws=fallback)
