"""Independent short-sequence enumeration and conjugate conditional checks."""
import itertools,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from model import emit,pack,forward,posterior,sample_paths,counts,sample_parameters,fit,semantic_scores

rng=np.random.default_rng(923);errs=[]
for n in [1,2,4]:
 for k in [2,3]:
  seq=rng.normal(size=(n,2));seq[-1,1]=np.nan;x,lens=pack([seq]);mu=rng.normal(size=(k,2));var=np.exp(rng.normal(size=(k,2)));A=rng.dirichlet(np.ones(k),size=k);pi=rng.dirichlet(np.ones(k));E=emit(x,mu,var)
  for t in range(n):
   for j in range(k):np.testing.assert_allclose(E[t,0,j],sum(norm.logpdf(seq[t,m],mu[j,m],np.sqrt(var[j,m])) for m in range(2) if np.isfinite(seq[t,m])),atol=1e-12)
  paths=list(itertools.product(range(k),repeat=n));ll=np.array([np.log(pi[z[0]])+sum(E[t,0,z[t]] for t in range(n))+sum(np.log(A[z[t],z[t+1]]) for t in range(n-1)) for z in paths]);w=np.exp(ll-logsumexp(ll));g=np.array([[sum(w[i] for i,z in enumerate(paths) if z[t]==j) for j in range(k)] for t in range(n)])
  al,cs,G,lik=forward(E,lens,A,pi);lg=posterior(E,lens,A,pi)[:,0];errs.append(float(np.max(abs(np.exp(lg)-g))));np.testing.assert_allclose(lik,logsumexp(ll),atol=1e-12);np.testing.assert_allclose(np.exp(lg),g,atol=1e-12)
  if n==4 and k==2:
   hist=np.zeros_like(g)
   for _ in range(10000):
    z=sample_paths(al,lens,A,rng)[:,0];hist[np.arange(n),z]+=1
   np.testing.assert_allclose(hist/10000,g,atol=.025)
# Ragged batch equals independent runs exactly; no transitions cross videos.
seqs=[rng.normal(size=(n,2)) for n in [1,2,5]];seqs[-1][1,1]=np.nan;x,lens=pack(seqs);E=emit(x,mu,var);lg=posterior(E,lens,A,pi);al,cs,G,lik=forward(E,lens,A,pi);llsum=0
for i,s in enumerate(seqs):
 xx,ll=pack([s]);ee=emit(xx,mu,var);one=posterior(ee,ll,A,pi);np.testing.assert_allclose(lg[:len(s),i],one[:,0],atol=1e-12);llsum+=forward(ee,ll,A,pi)[-1]
np.testing.assert_allclose(lik,llsum,atol=1e-12)
z=np.array([[0,1,2],[-1,0,1],[-1,-1,1],[-1,-1,2],[-1,-1,0]]);c=counts(z,lens,3);expected=np.array([[0,0,0],[1,1,1],[1,1,0],[1,1,1]]);np.testing.assert_array_equal(c,expected)
# Short software smoke only; not a configured scientific run.
draws,info=fit(seqs,k=3,sweeps=25,burn=5,thin=2);ss,_=semantic_scores(seqs,draws);raw,_=semantic_scores(seqs,draws,'raw');assert all(np.isfinite(s).all() for s in ss+raw)
out={'enumeration_max_error':max(errs),'ragged_exact':True,'path_sampler_10000':True,'transition_counts_exact':True,'smoke_draws':len(draws['mu']),'GT_read':False,'performance':False}
p=Path('runs/20261213_shared_states/check');p.mkdir(parents=True,exist_ok=True);(p/'result.json').write_text(json.dumps(out,indent=2));print(out)
