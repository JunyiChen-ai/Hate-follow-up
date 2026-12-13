"""Weak-limit shared-state HDP-HMM; no data, GT, media or evaluator imports."""
import time
import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans


def pack(seqs):
    lengths=np.array([len(x) for x in seqs]); assert np.all(lengths>0)
    x=np.full((max(lengths),len(seqs),2),np.nan)
    for i,s in enumerate(seqs): x[:len(s),i]=s
    return x,lengths


def emit(x,mu,var):
    valid=np.isfinite(x)
    z=np.where(valid,x,0)
    e=-.5*(np.log(2*np.pi*var)[None,None]+(z[:,:,None]-mu)**2/var)
    return np.where(valid[:,:,None],e,0).sum(-1)


def forward(E,lengths,A,pi):
    n,b,k=E.shape; al=np.zeros_like(E); cs=np.ones((n,b)); mx=E.max(-1)
    G=np.exp(E-mx[:,:,None])
    for t in range(n):
        ids=np.flatnonzero(lengths>t)
        z=(np.broadcast_to(pi,(len(ids),k)) if t==0 else al[t-1,ids]@A)*G[t,ids]
        cs[t,ids]=z.sum(-1); assert np.all(cs[t,ids]>0)
        al[t,ids]=z/cs[t,ids,None]
    ll=sum(np.log(cs[:l,i]).sum()+mx[:l,i].sum() for i,l in enumerate(lengths))
    return al,cs,G,float(ll)


def posterior(E,lengths,A,pi):
    # Log backward values avoid underflow of rare semantic classes.
    n,b,k=E.shape; la=np.full_like(E,-np.inf); lb=np.zeros_like(E)
    logA=np.log(A); logpi=np.log(pi)
    for t in range(n):
        ids=np.flatnonzero(lengths>t)
        la[t,ids]=E[t,ids]+(logpi if t==0 else logsumexp(la[t-1,ids,:,None]+logA,axis=1))
        la[t,ids]-=logsumexp(la[t,ids],axis=-1)[:,None]
    for t in range(n-2,-1,-1):
        ids=np.flatnonzero(lengths>t+1)
        lb[t,ids]=logsumexp(logA[None]+E[t+1,ids,None,:]+lb[t+1,ids,None,:],axis=-1)
        lb[t,ids]-=logsumexp(lb[t,ids],axis=-1)[:,None]
    logg=la+lb
    valid=np.arange(n)[:,None]<lengths[None]
    logg[~valid]=0
    logg-=logsumexp(logg,axis=-1)[:,:,None]
    return logg


def categorical(p,rng):
    p=p/p.sum(-1,keepdims=True)
    return np.minimum((rng.random(len(p))[:,None]>np.cumsum(p,axis=-1)).sum(-1),p.shape[-1]-1)


def sample_paths(al,lengths,A,rng):
    n,b,k=al.shape; z=np.full((n,b),-1,int)
    for t in range(n-1,-1,-1):
        last=np.flatnonzero(lengths==t+1)
        if len(last): z[t,last]=categorical(al[t,last],rng)
        ongoing=np.flatnonzero(lengths>t+1)
        if len(ongoing):
            p=al[t,ongoing]*A[:,z[t+1,ongoing]].T
            z[t,ongoing]=categorical(p,rng)
    return z


def counts(z,lengths,k):
    pairs=[]
    for t in range(len(z)-1):
        ids=np.flatnonzero(lengths>t+1); pairs.extend((z[t,ids]*k+z[t+1,ids]).tolist())
    trans=np.bincount(pairs,minlength=k*k).reshape(k,k)
    starts=np.bincount(z[0],minlength=k)
    return np.vstack([trans,starts])


def dirichlet(params,rng):
    a=rng.gamma(params,1); floor=int((a<1e-300).sum()); a=np.maximum(a,1e-300)
    return a/a.sum(-1,keepdims=True),floor


def sample_parameters(x,z,lengths,beta,scale2,rng,iid=False):
    k=len(beta); mu=np.zeros((k,2));var=np.zeros((k,2)); floors=0
    for m in range(2):
        ok=(z>=0)&np.isfinite(x[:,:,m]); zz=z[ok];xx=x[:,:,m][ok]
        n=np.bincount(zz,minlength=k);sx=np.bincount(zz,weights=xx,minlength=k);sx2=np.bincount(zz,weights=xx*xx,minlength=k)
        kap=1+n; mn=sx/kap; shape=2+n/2
        rate=scale2[m]+.5*np.maximum(sx2-sx*sx/kap,0)
        var[:,m]=1/rng.gamma(shape,1/rate);mu[:,m]=mn+rng.normal(size=k)*np.sqrt(var[:,m]/kap)
    if iid:
        n=np.bincount(z[z>=0],minlength=k)
        beta,f=dirichlet(n+1/k,rng);floors+=f
        A=np.broadcast_to(beta,(k,k)).copy();pi=beta.copy()
    else:
        c=counts(z,lengths,k);tables=np.zeros_like(c)
        for i,j in zip(*np.nonzero(c)):
            n=c[i,j];prob=beta[j]/(beta[j]+np.arange(n))
            tables[i,j]=np.count_nonzero(rng.random(n)<prob)
        beta,f=dirichlet(tables.sum(0)+1/k,rng);floors+=f
        rows,f=dirichlet(c+beta[None],rng);floors+=f;A=rows[:-1];pi=rows[-1]
    return mu,var,beta,A,pi,floors


def fit(seqs,seed=20261213,k=20,sweeps=1500,burn=500,thin=5,iid=False,scale2=None,progress=None):
    started=time.perf_counter();rng=np.random.default_rng(seed);x,lengths=pack(seqs)
    if scale2 is None:scale2=np.maximum(np.nanvar(x,axis=(0,1)),1e-12)
    valid=np.arange(len(x))[:,None]<lengths[None]
    flat=x[valid];init=np.nan_to_num(flat/np.sqrt(scale2),nan=0)
    nclusters=min(k,len(flat));km=KMeans(n_clusters=nclusters,n_init=1,max_iter=100,random_state=seed).fit(init)
    z=np.full(valid.shape,-1,int);z[valid]=km.labels_;beta=np.ones(k)/k
    draws={q:[] for q in ['mu','var','beta','A','pi']};trace=[];floors=0
    for it in range(sweeps):
        mu,var,beta,A,pi,nfloor=sample_parameters(x,z,lengths,beta,scale2,rng,iid);floors+=nfloor
        E=emit(x,mu,var);al,cs,G,ll=forward(E,lengths,A,pi);z=sample_paths(al,lengths,A,rng)
        occ=len(np.unique(z[z>=0]));trace.append([it,ll,occ])
        if it>=burn and (it-burn)%thin==0:
            for name,val in zip(draws,[mu,var,beta,A,pi],strict=True):draws[name].append(val.copy())
        if progress and (it%100==0 or it==sweeps-1):progress(it,ll,occ,time.perf_counter()-started)
    draws={q:np.array(v) for q,v in draws.items()}
    return draws,dict(trace=trace,scale2=np.array(scale2).tolist(),dirichlet_numerical_floor_entries=floors,seconds=time.perf_counter()-started,seed=seed,k=k,sweeps=sweeps,burn=burn,thin=thin,iid=iid)


def semantic_scores(seqs,draws,mode='full'):
    x,lengths=pack(seqs);event=[];nonevent=[]
    for mu,var,beta,A,pi in zip(*(draws[q] for q in ['mu','var','beta','A','pi']),strict=True):
        E=emit(x,mu,var);positive=(mu>0).any(-1)
        if mode=='raw':
            logg=E+np.log(beta);logg-=logsumexp(logg,axis=-1)[:,:,None]
        else: logg=posterior(E,lengths,A,pi)
        event.append(logsumexp(logg[:,:,positive],axis=-1));nonevent.append(logsumexp(logg[:,:,~positive],axis=-1))
    le=logsumexp(event,axis=0)-np.log(len(event));ln=logsumexp(nonevent,axis=0)-np.log(len(nonevent))
    result=[(le[:n,i]-ln[:n,i]) for i,n in enumerate(lengths)]
    assert all(np.isfinite(s).all() for s in result)
    return result,dict(log_event=le,log_nonevent=ln,event_draw=np.array(event),nonevent_draw=np.array(nonevent))
