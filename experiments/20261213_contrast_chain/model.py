"""Known contrast-sensitive binary-chain smoothing; no GT or fitted constants."""
import numpy as np
BETA0=float(np.log(9.0))

def edge_penalties(u,observed):
 u=np.asarray(u,dtype=float);observed=np.asarray(observed,dtype=bool);assert u.ndim==1 and len(u) and u.shape==observed.shape and np.isfinite(u).all()
 valid=observed[:-1]&observed[1:];d=np.diff(u);scale=float(np.mean(d[valid]**2)) if valid.any() else 0.0;beta=np.full(len(u)-1,BETA0)
 if scale>0:beta[valid]*=np.exp(-d[valid]**2/(2*scale))
 assert np.isfinite(beta).all();return beta,valid,scale

def transfer(r,beta):
 # Exact symmetric binary-pair log-odds message. Stable even for strong unary scores.
 a=abs(float(r));return np.sign(r)*(beta+np.logaddexp(0.0,-a-beta)-np.logaddexp(0.0,-a+beta))

def chain_logodds(u,beta):
 u=np.asarray(u,dtype=float);beta=np.asarray(beta,dtype=float);assert u.ndim==1 and len(u) and beta.shape==(len(u)-1,) and np.isfinite(u).all() and np.isfinite(beta).all() and (beta>=0).all()
 f=u.copy();b=np.zeros(len(u))
 for i in range(1,len(u)):f[i]+=transfer(f[i-1],beta[i-1])
 for i in range(len(u)-2,-1,-1):b[i]=transfer(u[i+1]+b[i+1],beta[i])
 z=f+b;assert np.isfinite(z).all();return z

def controlled_penalties(beta,valid,mode):
 out=np.asarray(beta,dtype=float).copy();valid=np.asarray(valid,dtype=bool)
 if mode=='mean' and valid.any():
  values=out[valid]
  if not np.all(values==values[0]):out[valid]=values.mean()
 elif mode=='shifted' and valid.sum()>1:out[valid]=np.roll(out[valid],max(1,int(valid.sum())//2))
 else:assert mode in ['contrast','mean','shifted']
 return out
