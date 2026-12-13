"""Matched historical duration comparators; labels only in the canonical evaluator."""
import argparse,json,math,os,socket,sys,time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm,rankdata
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.temporal import CELL,build_chain,fb
from score import upsample
MODS=['z_visual','z_speech']
MODES=['fixed_hmm','fixed_hsmm','bma_k2','map_k2','uniform_k2','bma_k1','bma_k1_grid2']
METRICS=['frame_ROC_AUC','frame_PR_AUC','within_video_macro_ROC_AUC']

def grid(n,lo):
 a=lo*2.**np.arange(max(1,int(np.floor(np.log2(max(lo,n)/lo)))+1))
 return np.unique(np.append(a,max(lo,n)))

def kernel(k,d0,d1):
 c=build_chain(k,CELL*d0,CELL*d1,.5)
 return dict(T=c['A'],pi0=c['pi0'][:2*k]),c['hb']

def decode(x):
 n=len(x);out={}
 for k,lo,name in [(1,1,'bma_k1'),(1,2,'bma_k1_grid2'),(2,2,'bma_k2'),(1,None,'fixed_hmm'),(2,None,'fixed_hsmm')]:
  means=np.array([10.]) if lo is None else grid(n,lo)
  E=np.repeat(np.column_stack([-.5*(x+1)**2,-.5*(x-1)**2]),k,axis=1)-.5*math.log(2*math.pi)
  ll=[];p=[]
  for d0 in means:
   for d1 in means:
    chain,h=kernel(k,d0,d1);l,g=fb(E,chain);ll.append(l);p.append(g[:,h==1].sum(axis=1))
  ll=np.asarray(ll);p=np.stack(p);out[name]=np.exp(ll-logsumexp(ll))@p
  if name=='bma_k2':out['map_k2']=p[int(np.argmax(ll))];out['uniform_k2']=p.mean(0)
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('source',type=Path);ap.add_argument('out',type=Path);ap.add_argument('--reference',choices=['native','r4'],required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(a.out/'run.pid').write_text(str(os.getpid()));start=time.perf_counter()
 cfg=json.loads((a.source/'config.json').read_text());assert cfg['model']==('Qwen/Qwen3-VL-8B-Instruct' if a.reference=='native' else 'Qwen/Qwen3.5-9B')
 rows=[r for r in map(json.loads,(a.source/'predictions.jsonl').open()) if r['dataset']==a.dataset and not r.get('error')];assert len(rows)==len({r['video_id'] for r in rows})==(215 if a.dataset=='HateMM' else 118)
 config=dict(host=socket.gethostname(),dataset=a.dataset,source=str(a.source),source_model=cfg['model'],reference=a.reference,code='experiments/20261213_reader_q35/duration_controls.py + src/temporal.py 2026-12-13',modes=MODES,grid='dyadic lower bound plus exact N endpoint; independent pair grid',mu=1,sigma=1,iota=.5,mean_windows_fixed=10,window_seconds=8,rank_amplitude=1,development_selected=True,comparison_only=True)
 (a.out/'config.json').write_text(json.dumps(config,indent=2));u={r['video_id']:np.zeros((len(r['extra']['windows']),2)) for r in rows}
 for j,m in enumerate(MODS):
  entries=[(r['video_id'],i,w[m]) for r in rows for i,w in enumerate(r['extra']['windows']) if w.get(m) is not None];z=norm.ppf((rankdata([t[2] for t in entries])-.5)/len(entries))
  for (v,i,_),x in zip(entries,z,strict=True):u[v][i,j]=x
 means={r['video_id']:np.mean([max(w[m] for m in MODS if w.get(m) is not None) for w in r['extra']['windows']]) for r in rows};globals_={r['video_id']:r['extra']['z_video'] for r in rows};sw=np.std(list(means.values()));sg=np.std(list(globals_.values()));assert sw>0 and sg>0
 handles={}
 for mode in MODES:
  for readout in ['no_global','signed_global','raw_posterior']:
   path=a.out/mode/readout;path.mkdir(parents=True);handles[(mode,readout)]=(path/'predictions.jsonl').open('x')
 for ix,r in enumerate(rows):
  v=r['video_id'];parts=[decode(u[v][:,j]) for j in range(2)]
  for mode in MODES:
   p=1-(1-parts[0][mode])*(1-parts[1][mode]);assert np.isfinite(p).all();raw=upsample(r,p);rk=(rankdata(raw)-.5)/len(raw)-.5
   curves=dict(raw_posterior=raw,no_global=means[v]/sw+rk,signed_global=means[v]/sw+globals_[v]/sg+rk)
   for name,x in curves.items():handles[(mode,name)].write(json.dumps(dict(method='matched_duration_'+mode+'_'+name,dataset=a.dataset,video_id=v,duration=r['duration'],score_curve=x.tolist(),intervals=[]))+'\n')
  if ix%50==0:print(ix,v,flush=True)
 for f in handles.values():f.close()
 (a.out/'cost.json').write_text(json.dumps(dict(generation_seconds=time.perf_counter()-start,new_model_calls=0,new_GPU_seconds=0,original_reader_cost_retained=True)))
 from src.eval.evaluate_four_datasets import main as evaluate
 for p in a.out.glob('*/*/predictions.jsonl'):
  sys.argv=['evaluate','--predictions',str(p),'--gt-dir',str(ROOT/'data/gt_4fps'),'--out',str(p.parent/'metrics.json'),'--datasets',a.dataset];evaluate()
 refs={}
 if a.reference=='native':
  source=ROOT/'runs/20261213_concerns/final'/a.dataset/'results'
  for mode,label in dict(fixed_hmm='hmm_fixed',fixed_hsmm='fixed',bma_k2='full',map_k2='map',uniform_k2='uniform',bma_k1='k1',bma_k1_grid2='k1_grid2').items():refs[(mode,'signed_global')]=source/label/'metrics.json'
  refs[('bma_k2','no_global')]=source/'window_rank/metrics.json';refs[('bma_k2','raw_posterior')]=source/'raw_p/metrics.json'
 else:
  source=ROOT/'runs/20261213_reader_q35/scored_r4'/a.dataset/'results/q35'
  for mode,label in [('fixed_hmm','hmm_fixed'),('fixed_hsmm','hsmm_fixed')]:
   for readout in ['no_global','signed_global','raw_posterior']:refs[(mode,readout)]=source/label/readout/'metrics.json'
 checks={}
 for (mode,readout),p in refs.items():
  actual=next(x for x in json.loads((a.out/mode/readout/'metrics.json').read_text())['per_dataset'] if x['dataset']==a.dataset);expected=next(x for x in json.loads(p.read_text())['per_dataset'] if x['dataset']==a.dataset)
  checks[mode+'/'+readout]=dict(reference=str(p),delta={k:actual[k]-expected[k] for k in METRICS})
  np.testing.assert_allclose([actual[k] for k in METRICS],[expected[k] for k in METRICS],atol=1e-12,rtol=0)
 (a.out/'reproduction.json').write_text(json.dumps(checks,indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
