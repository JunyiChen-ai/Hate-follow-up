"""Original blocked Gibbs interleaved with exact collapsed whole-video MH."""
import time
import numpy as np
from sklearn.cluster import KMeans
from model import pack,sample_parameters,emit,forward,sample_paths
from collapsed import sweep


def fit(seqs,seed=20261213,k=40,sweeps=1500,burn=500,thin=5,iid=False,scale2=None,progress=None,initialization='kmeans'):
    assert initialization in ['kmeans','native_signs']
    if iid and initialization=='kmeans':
        from model import fit as original_fit
        return original_fit(seqs,seed=seed,k=k,sweeps=sweeps,burn=burn,thin=thin,iid=True,scale2=scale2,progress=progress)
    started=time.perf_counter();rng=np.random.default_rng(seed);x,lengths=pack(seqs)
    if scale2 is None:scale2=np.maximum(np.nanvar(x,axis=(0,1)),1e-12)
    valid=np.arange(len(x))[:,None]<lengths[None];flat=x[valid];init=np.nan_to_num(flat/np.sqrt(scale2),nan=0)
    if initialization=='kmeans':labels=KMeans(n_clusters=min(k,len(flat)),n_init=1,max_iter=100,random_state=seed).fit(init).labels_
    else:
        assert k>=4
        labels=2*(flat[:,0]>0).astype(int)+(flat[:,1]>0).astype(int)
    z=np.full(valid.shape,-1,int);z[valid]=labels;beta=np.ones(k)/k
    draws={q:[] for q in ['mu','var','beta','A','pi']};trace=[];floors=0;mh=[]
    for it in range(sweeps):
        if not iid and it%10==0:
            z,mi=sweep(x,lengths,z,beta,scale2,rng);mi['iteration']=it;mh.append(mi)
        mu,var,beta,A,pi,nfloor=sample_parameters(x,z,lengths,beta,scale2,rng,iid);floors+=nfloor
        E=emit(x,mu,var);al,_,_,ll=forward(E,lengths,A,pi);z=sample_paths(al,lengths,A,rng)
        occ=len(np.unique(z[z>=0]));trace.append([it,ll,occ])
        if it>=burn and (it-burn)%thin==0:
            for name,val in zip(draws,[mu,var,beta,A,pi],strict=True):draws[name].append(val.copy())
        if progress and (it%100==0 or it==sweeps-1):progress(it,ll,occ,time.perf_counter()-started)
    draws={q:np.array(v) for q,v in draws.items()}
    return draws,dict(trace=trace,scale2=np.array(scale2).tolist(),dirichlet_numerical_floor_entries=floors,seconds=time.perf_counter()-started,seed=seed,k=k,sweeps=sweeps,burn=burn,thin=thin,iid=iid,initialization=initialization,collapsed_mh_every=None if iid else 10,mh=mh)
