"""Independent integrated-density and detailed-balance arithmetic; no GT."""
import itertools,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp,betaln
from scipy.stats import multivariate_t
from model import pack
from collapsed import sufficient,log_joint,proposal,path_logproposal,sweep
beta=np.array([.35,.65]);scale2=np.array([2.,3.]);seqs=[np.array([[-1.,np.nan],[1.,2.]]),np.array([[.5,-2.],[-1.,1.]])];otherpath=np.array([0,1]);other=sufficient(seqs[1],otherpath,2);paths=[np.array(z) for z in itertools.product(range(2),repeat=2)];lps=[];qs=[];errors=[]
E,A,pi=proposal(seqs[0],other,beta,scale2)
for path in paths:
 own=sufficient(seqs[0],path,2);total=tuple(a+b for a,b in zip(other,own));lp=log_joint(total,beta,scale2);c=total[0]
 independent=sum(betaln(beta[0]+row[0],beta[1]+row[1])-betaln(*beta) for row in c)
 for state in range(2):
  for m in range(2):
   obs=np.concatenate([s[z==state,m] for s,z in zip(seqs,[path,otherpath])]);obs=obs[np.isfinite(obs)];n=len(obs)
   if n:independent+=multivariate_t.logpdf(obs,loc=np.zeros(n),shape=scale2[m]/2*(np.eye(n)+np.ones((n,n))),df=4)
 errors.append(abs(lp-independent));lps.append(lp);qs.append(path_logproposal(path,E,A,pi))
assert max(errors)<1e-11
p=np.exp(lps-logsumexp(lps));q=np.exp(qs-logsumexp(qs));P=np.zeros((4,4))
for i in range(4):
 for j in range(4):
  if i!=j:P[i,j]=q[j]*min(1,p[j]*q[i]/(p[i]*q[j]))
 P[i,i]=1-P[i].sum()
flow=p[:,None]*P;assert np.max(abs(flow-flow.T))<1e-12;np.testing.assert_allclose(p@P,p,atol=1e-12)
x,lens=pack(seqs);z=np.column_stack([paths[0],otherpath]);rng=np.random.default_rng(82)
for _ in range(100):
 z,counts=sweep(x,lens,z,beta,scale2,rng);assert ((z>=0)&(z<2)).all() and counts['attempted']==2
out={'independent_integrated_density_max_error':max(errors),'MH_detailed_balance_max_error':float(np.max(abs(flow-flow.T))),'actual_sweep_shape_counts':True,'GT_read':False};Path('runs/20261213_shared_states/check/collapsed.json').write_text(json.dumps(out,indent=2));print(out)
