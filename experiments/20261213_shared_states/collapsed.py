"""Exact collapsed path MH conditional on beta for the existing weak-limit HDP-HMM."""
import numpy as np
from scipy.special import gammaln
from scipy.stats import t as student_t
from model import forward,sample_paths


def sufficient(seq,path,k):
    c=np.zeros((k+1,k),int);c[-1,path[0]]=1
    if len(path)>1:c[:-1]=np.bincount(path[:-1]*k+path[1:],minlength=k*k).reshape(k,k)
    n=np.zeros((k,2),int);sx=np.zeros((k,2));sx2=np.zeros((k,2))
    for m in range(2):
        keep=np.isfinite(seq[:,m]);z=path[keep];x=seq[keep,m]
        n[:,m]=np.bincount(z,minlength=k);sx[:,m]=np.bincount(z,weights=x,minlength=k);sx2[:,m]=np.bincount(z,weights=x*x,minlength=k)
    return c,n,sx,sx2


def posterior_emission(stats,scale2):
    _,n,sx,sx2=stats;kap=1+n;mean=sx/kap;a=2+n/2;b=scale2[None]+.5*np.maximum(sx2-sx*sx/kap,0)
    return kap,mean,a,b


def log_joint(stats,beta,scale2):
    c,n,_,_=stats;kap,mean,a,b=posterior_emission(stats,scale2)
    # No multinomial coefficients: these are ordered state paths and observations.
    cell=np.zeros_like(c,float);nz=c>0;prior=np.broadcast_to(beta,c.shape)
    cell[nz]=gammaln(prior[nz]+c[nz])-gammaln(prior[nz])
    trans=cell.sum()-gammaln(1+c.sum(1)).sum()
    emission=gammaln(a)-gammaln(2)+2*np.log(scale2[None])-a*np.log(b)-.5*np.log(kap)-n/2*np.log(2*np.pi)
    return float(trans+emission.sum())


def proposal(seq,other,beta,scale2):
    c=other[0];rows=(c+beta[None])/(c.sum(1,keepdims=True)+1);A=rows[:-1];pi=rows[-1]
    kap,mean,a,b=posterior_emission(other,scale2);scale=np.sqrt(b*(kap+1)/(a*kap));valid=np.isfinite(seq)
    val=student_t.logpdf(np.nan_to_num(seq)[:,None,:],df=2*a[None],loc=mean[None],scale=scale[None])
    E=np.where(valid[:,None,:],val,0).sum(-1)
    return E,A,pi


def path_logproposal(path,E,A,pi):
    return float(np.log(pi[path[0]])+E[np.arange(len(path)),path].sum()+np.log(A[path[:-1],path[1:]]).sum())


def sweep(x,lengths,z,beta,scale2,rng):
    k=len(beta);per=[sufficient(x[:l,i],z[:l,i],k) for i,l in enumerate(lengths)]
    total=tuple(sum(s[j] for s in per) for j in range(4));accepted=0;changed=0
    for i,l in enumerate(lengths):
        seq=x[:l,i];oldpath=z[:l,i].copy();oldstats=per[i];other=tuple(a-b for a,b in zip(total,oldstats,strict=True))
        # Floating sums may have tiny cancellation; count arrays remain exactly integral.
        assert (other[0]>=0).all() and (other[1]>=0).all()
        E,A,pi=proposal(seq,other,beta,scale2);al,_,_,_=forward(E[:,None],np.array([l]),A,pi);newpath=sample_paths(al,np.array([l]),A,rng)[:,0]
        newstats=sufficient(seq,newpath,k);newtotal=tuple(a+b for a,b in zip(other,newstats,strict=True))
        ratio=log_joint(newtotal,beta,scale2)-log_joint(total,beta,scale2)+path_logproposal(oldpath,E,A,pi)-path_logproposal(newpath,E,A,pi)
        assert np.isfinite(ratio)
        if np.log(rng.random())<min(0.,ratio):
            accepted+=1;changed+=int(np.any(newpath!=oldpath));z[:l,i]=newpath;total=newtotal;per[i]=newstats
    return z,dict(attempted=len(lengths),accepted=accepted,changed_accepted=changed)
