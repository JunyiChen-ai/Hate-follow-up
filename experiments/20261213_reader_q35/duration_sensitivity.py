"""Predeclared duration sensitivity; no selection or GT in prediction construction."""
import argparse,json,os,socket,sys,time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm,rankdata
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.temporal import fixed_binary_logodds
from score import upsample
SECONDS=[16,32,40,64,80,96,128,160]
READOUTS=['no_global','signed_global','raw_posterior']
METRICS=['frame_ROC_AUC','frame_PR_AUC','within_video_macro_ROC_AUC']

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('source',type=Path);ap.add_argument('out',type=Path);ap.add_argument('--reference',choices=['native','r4'],required=True);ap.add_argument('--fit-transition',action='store_true');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(a.out/'run.pid').write_text(str(os.getpid()))
 cfg=json.loads((a.source/'config.json').read_text());assert cfg['model']==('Qwen/Qwen3-VL-8B-Instruct' if a.reference=='native' else 'Qwen/Qwen3.5-9B')
 rows=[r for r in map(json.loads,(a.source/'predictions.jsonl').open()) if r['dataset']==a.dataset and not r.get('error')];assert len(rows)==len({r['video_id'] for r in rows})==(215 if a.dataset=='HateMM' else 118)
 modes={f'seconds_{s}':s/8 for s in SECONDS};modes['video_length']=None
 config=dict(host=socket.gethostname(),dataset=a.dataset,source=str(a.source),reference=a.reference,model=cfg['model'],code='experiments/20261213_reader_q35/duration_sensitivity.py + src/temporal.py 2026-12-13',seconds=SECONDS,video_length='mean_windows=N; q=1/N; N=1 has no transition',shape=1,prior=.5,readouts=READOUTS,main_unchanged='seconds_80/no_global',GT_in_scoring=False,development_selected=True,diagnostic_only=True)
 config['fit_transition']=a.fit_transition
 (a.out/'config.json').write_text(json.dumps(config,indent=2));start=time.perf_counter()
 u={r['video_id']:np.zeros((len(r['extra']['windows']),2)) for r in rows}
 for j,m in enumerate(['z_visual','z_speech']):
  entries=[(r['video_id'],i,w[m]) for r in rows for i,w in enumerate(r['extra']['windows']) if w.get(m) is not None];z=2*norm.ppf((rankdata([t[2] for t in entries])-.5)/len(entries))
  for (v,i,_),x in zip(entries,z,strict=True):u[v][i,j]=x
 if a.fit_transition:
  from transition_fit import fit
  tick=time.perf_counter();fitted=fit([x[:,j] for x in u.values() for j in range(2)]);fitted['fit_seconds']=time.perf_counter()-tick;(a.out/'transition_fit.json').write_text(json.dumps(fitted,indent=2));modes['learned_q']=fitted['mean_windows'];print('unlabeled transition fit',fitted['q'],flush=True)
 means={r['video_id']:np.mean([max(w[m] for m in ['z_visual','z_speech'] if w.get(m) is not None) for w in r['extra']['windows']]) for r in rows};globals_={r['video_id']:r['extra']['z_video'] for r in rows};sw=np.std(list(means.values()));sg=np.std(list(globals_.values()));assert sw>0 and sg>0
 costs={}
 for mode,mean in modes.items():
  tick=time.perf_counter();handles={}
  for name in READOUTS:
   p=a.out/mode/name;p.mkdir(parents=True);handles[name]=(p/'predictions.jsonl').open('x')
  for r in rows:
   v=r['video_id'];x=u[v];d=len(x) if mean is None else mean
   # Preserve the exact independent limit and its ties before within-video rank.
   parts=[x[:,j] if d==2 else fixed_binary_logodds(x[:,j],1,d) for j in range(2)];z=logsumexp(np.stack([parts[0],parts[1],parts[0]+parts[1]]),axis=0);raw=upsample(r,z);rk=(rankdata(raw)-.5)/len(raw)-.5
   curves=dict(raw_posterior=raw,no_global=means[v]/sw+rk,signed_global=means[v]/sw+globals_[v]/sg+rk)
   for name,y in curves.items():
    assert np.isfinite(y).all();handles[name].write(json.dumps(dict(method='duration_sensitivity_'+mode+'_'+name,dataset=a.dataset,video_id=v,duration=r['duration'],score_curve=y.tolist(),intervals=[]))+'\n')
  for f in handles.values():f.close()
  costs[mode]=time.perf_counter()-tick;print(mode,'predictions DONE',flush=True)
 (a.out/'cost.json').write_text(json.dumps(dict(prediction_seconds=time.perf_counter()-start,per_mode_seconds=costs,new_model_calls=0,new_GPU_seconds=0,original_reader_cost_retained=True),indent=2))
 from src.eval.evaluate_four_datasets import main as evaluate
 for p in a.out.glob('*/*/predictions.jsonl'):
  sys.argv=['evaluate','--predictions',str(p),'--gt-dir',str(ROOT/'data/gt_4fps'),'--out',str(p.parent/'metrics.json'),'--datasets',a.dataset];evaluate()
 source=ROOT/'runs/20261213_reader_q35'/('matched_duration_native' if a.reference=='native' else 'matched_duration_r4')/a.dataset/'results/fixed_hmm'
 checks={}
 for name in READOUTS:
  actual=next(r for r in json.loads((a.out/'seconds_80'/name/'metrics.json').read_text())['per_dataset'] if r['dataset']==a.dataset);p=source/name/'metrics.json';expected=next(r for r in json.loads(p.read_text())['per_dataset'] if r['dataset']==a.dataset)
  checks[name]=dict(reference=str(p),delta={k:actual[k]-expected[k] for k in METRICS});np.testing.assert_allclose([actual[k] for k in METRICS],[expected[k] for k in METRICS],atol=1e-12,rtol=0)
 (a.out/'reproduction.json').write_text(json.dumps(checks,indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
