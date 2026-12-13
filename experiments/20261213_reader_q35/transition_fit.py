"""One shared symmetric transition estimated only from fixed observation LLRs."""
import numpy as np
STARTS=[.1,.5,.9]
MAX_ITER=200
TOL=1e-8
EPS=1e-12

def pack(sequences):
 lengths=np.array([len(x) for x in sequences]);assert len(lengths) and (lengths>0).all()
 x=np.zeros((len(lengths),int(lengths.max())))
 for i,s in enumerate(sequences):x[i,:len(s)]=s
 assert np.isfinite(x).all()
 offset=np.maximum(x,0);emission=np.stack([np.exp(-offset),np.exp(x-offset)],axis=2)
 return emission,lengths,float(offset.sum())

def expectation(packed,q):
 e,lengths,offset=packed;n,L,_=e.shape;assert 0<q<1
 T=np.array([[1-q,q],[q,1-q]]);a=np.empty_like(e);c=np.empty((n,L));a[:,0]=.5*e[:,0];c[:,0]=a[:,0].sum(1);a[:,0]/=c[:,0,None]
 for t in range(1,L):
  a[:,t]=(a[:,t-1]@T)*e[:,t];c[:,t]=a[:,t].sum(1);a[:,t]/=c[:,t,None]
 b=np.ones((n,2));switch=0.
 for t in range(L-2,-1,-1):
  future=e[:,t+1]*b;xi=a[:,t,:,None]*T[None,:,:]*future[:,None,:]/c[:,t+1,None,None]
  valid=t+1<lengths;switch+=float((xi[:,0,1]+xi[:,1,0])[valid].sum());b=(future@T.T)/c[:,t+1,None]
 return float(np.log(c).sum()+offset),switch

def fit(sequences):
 packed=pack(sequences);transitions=int(np.sum(packed[1]-1));assert transitions>0;fits=[]
 for initial in STARTS:
  q=initial;ll,switch=expectation(packed,q);trace=[dict(iteration=0,q=q,log_evidence=ll)];converged=False
  for i in range(1,MAX_ITER+1):
   new=float(np.clip(switch/transitions,EPS,1-EPS));next_ll,next_switch=expectation(packed,new);assert next_ll>=ll-1e-10*max(1,abs(ll))
   trace.append(dict(iteration=i,q=new,log_evidence=next_ll));converged=abs(new-q)<TOL;q,ll,switch=new,next_ll,next_switch
   if converged:break
  fits.append(dict(initial=initial,q=q,mean_windows=1/q,converged=converged,iterations=i,trace=trace))
 best=max(range(len(fits)),key=lambda i:fits[i]['trace'][-1]['log_evidence']);assert fits[best]['converged'],'Best unlabeled fit did not converge; no scoring'
 return dict(q=fits[best]['q'],mean_windows=1/fits[best]['q'],selected_initial_index=best,selection='maximum unlabeled marginal evidence; ties declared start order',starts=STARTS,max_iter=MAX_ITER,tolerance=TOL,numerical_clip=EPS,transitions=transitions,sequences=len(sequences),fits=fits,GT_read=False)
