"""Label-free availability support and exact nonhomogeneous binary inference."""
import numpy as np
from scipy.special import logsumexp

def clock_logodds(llr, elapsed):
    llr=np.asarray(llr,float);elapsed=np.asarray(elapsed,float)
    assert llr.ndim==1 and len(llr)>0 and elapsed.shape==(len(llr)-1,)
    assert np.isfinite(llr).all() and np.isfinite(elapsed).all() and (elapsed>=0).all()
    eigen=np.exp(np.log(.8)*elapsed)
    off=-np.expm1(np.log(.8)*elapsed)/2
    t=np.empty((len(elapsed),2,2));t[:,0,0]=t[:,1,1]=(1+eigen)/2;t[:,0,1]=t[:,1,0]=off
    with np.errstate(divide='ignore'):lt=np.log(t)
    e=np.column_stack([np.zeros(len(llr)),llr]);f=np.empty_like(e);f[0]=e[0]-np.log(2)
    for i in range(1,len(llr)):f[i]=e[i]+logsumexp(f[i-1,:,None]+lt[i-1],axis=0)
    b=np.zeros_like(e)
    for i in range(len(llr)-2,-1,-1):b[i]=logsumexp(lt[i]+e[i+1,None,:]+b[i+1,None,:],axis=1)
    z=f+b
    return z[:,1]-z[:,0]

def gated_or(v,s,a):
    """logit[1-(1-sigmoid(v))*(1-a*sigmoid(s))], without saturation."""
    v,s,a=np.broadcast_arrays(v,s,a)
    assert np.isfinite(v).all() and np.isfinite(s).all() and ((a>=0)&(a<=1)).all()
    with np.errstate(divide='ignore'):
        la=np.log(a);ln=np.log1p(-a)
    return logsumexp(np.stack([v,la+s,v+s]),axis=0)-np.logaddexp(0,ln+s)

class Availability:
    def __init__(self,values,audio_end):
        self.values=np.asarray(values,float);self.end=float(audio_end)
        assert len(self.values)==int(np.ceil(self.end/2)) and self.end>0
        assert np.isfinite(self.values).all() and ((self.values>=0)&(self.values<=1)).all()
        self.edges=np.minimum(np.arange(len(self.values)+1)*2,self.end)
        self.cumulative=np.r_[0,np.cumsum(self.values*np.diff(self.edges))]
    def integral(self,t):
        t=np.clip(np.asarray(t,float),0,self.end);idx=np.minimum((t/2).astype(int),len(self.values)-1)
        return self.cumulative[idx]+(t-self.edges[idx])*self.values[idx]
    def at(self,t):
        t=np.asarray(t,float);idx=np.clip((t/2).astype(int),0,len(self.values)-1)
        return np.where((t>=0)&(t<self.end),self.values[idx],0)
