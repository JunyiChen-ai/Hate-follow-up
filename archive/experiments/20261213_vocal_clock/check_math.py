"""Independent path enumeration and boundary checks; no corpus labels."""
import itertools,json,sys
from pathlib import Path
import numpy as np
from scipy.special import expit,logsumexp
from model import Availability,clock_logodds,gated_or
ROOT=next(p for p in Path(__file__).resolve().parents if (p/"AGENTS.md").exists());sys.path.insert(0,str(ROOT))
from src.temporal import fixed_binary_logodds
x=np.array([-.8,2.3,-1.1,.6]);d=np.array([0,.35,1.7]);paths=np.array(list(itertools.product([0,1],repeat=4)));weights=[]
for p in paths:
    w=-np.log(2)+sum(x*p)
    for i,dt in enumerate(d):
        prob=(1+.8**dt)/2 if p[i]==p[i+1] else (1-.8**dt)/2
        w+=np.log(prob) if prob else -np.inf
    weights.append(w)
weights=np.array(weights);expected=np.array([logsumexp(weights[paths[:,i]==1])-logsumexp(weights[paths[:,i]==0]) for i in range(4)])
np.testing.assert_allclose(clock_logodds(x,d),expected,atol=1e-12)
np.testing.assert_allclose(clock_logodds(x,np.ones(3)),fixed_binary_logodds(x),atol=1e-12)
np.testing.assert_allclose(clock_logodds(x,np.zeros(3)),np.full(4,x.sum()),atol=1e-12)
v=np.array([-3.,0,4]);s=np.array([2.,-1,3]);a=np.array([0.,.3,1]);p=1-(1-expit(v))*(1-a*expit(s));np.testing.assert_allclose(expit(gated_or(v,s,a)),p,atol=1e-14)
for q in [0,.2,1]:assert np.isfinite(gated_or(np.array([-1000.,1000]),np.array([1000.,-1000]),q)).all()
f=Availability([.2,.8,.4],4.5);np.testing.assert_allclose(f.integral([0,1,2,3,4,4.5,9]),[0,.2,.4,1.2,2,2.2,2.2]);np.testing.assert_allclose(f.at([0,2,4,4.49,4.5,8]),[.2,.8,.4,.4,0,0])
out=ROOT/'runs/20261213_vocal_clock/math';out.mkdir(exist_ok=False);(out/'checks.json').write_text(json.dumps(dict(path_enumeration=True,constant_clock_identity=True,zero_clock_identity=True,gated_or=True,extreme_llr=True,audio_boundary=True,GT_read=False),indent=2));print('PASS')
