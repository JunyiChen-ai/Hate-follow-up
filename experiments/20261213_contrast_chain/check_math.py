"""Independent path enumeration and limiting cases for the known chain control."""
import itertools,json,sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.temporal import fixed_binary_logodds
from model import BETA0,chain_logodds,edge_penalties,controlled_penalties

def enumerate_paths(u,beta):
 paths=np.array(list(itertools.product([0,1],repeat=len(u))));lp=paths@u-((paths[:,1:]!=paths[:,:-1])*beta).sum(axis=1)
 return np.array([logsumexp(lp[paths[:,i]==1])-logsumexp(lp[paths[:,i]==0]) for i in range(len(u))])

def main():
 out=ROOT/'runs/20261213_contrast_chain/math';out.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(20261213);error=0;cases=0
 for n in range(1,7):
  for _ in range(12):
   u=rng.normal(size=n)*3;beta=rng.uniform(0,BETA0,size=n-1);z=chain_logodds(u,beta);ref=enumerate_paths(u,beta);np.testing.assert_allclose(z,ref,rtol=0,atol=1e-12);error=max(error,float(np.max(abs(z-ref))));cases+=1
   np.testing.assert_array_equal(chain_logodds(u,np.zeros(n-1)),u);np.testing.assert_allclose(chain_logodds(u,np.full(n-1,BETA0)),fixed_binary_logodds(u),rtol=0,atol=1e-12)
 u=np.array([0.,1.,0.,-2.,4.]);observed=np.array([True,True,False,True,True]);beta,valid,scale=edge_penalties(u,observed);assert scale==18.5;assert np.all(beta[~valid]==BETA0);shift=controlled_penalties(beta,valid,'shifted');np.testing.assert_array_equal(np.sort(shift[valid]),np.sort(beta[valid]));np.testing.assert_array_equal(shift[~valid],beta[~valid]);mean=controlled_penalties(beta,valid,'mean');np.testing.assert_allclose(mean[valid].sum(),beta[valid].sum(),atol=1e-12);np.testing.assert_array_equal(mean[~valid],beta[~valid])
 for u in [np.zeros(1),np.zeros(5),np.array([1e300,-1e300,1e300])]:
  z=chain_logodds(u,np.full(len(u)-1,BETA0));assert np.isfinite(z).all()
 np.testing.assert_array_equal(chain_logodds(np.zeros(5),np.full(4,BETA0)),np.zeros(5))
 result=dict(enumeration_cases=cases,max_error=error,independent_exact=True,fixed80_identity=True,missingness_and_multiset=True,finite_limits=True,GT_read=False);(out/'checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));print('DONE')
if __name__=='__main__':main()
