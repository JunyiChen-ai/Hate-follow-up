"""Rescore matched readings and run the canonical 4 fps evaluation."""
import json,sys,socket,os,time
from pathlib import Path
import numpy as np
from supplement import ROOT, read, write, score, load_source
import subprocess

ds,arm=sys.argv[1:]
k,rate={'g10':(10,.5),'g40':(40,.5),'l025':(20,.25),'l1':(20,1.),'default':(20,.5)}[arm]
base,source,_=load_source(ds)
root=ROOT/'runs/20261219_sampling'
dest=root/'scores'/arm/ds
print(socket.gethostname(),flush=True)
dest.mkdir(exist_ok=True,parents=True)
(dest/'run.pid').write_text(str(os.getpid()))
if arm=='default':
    src=source/'predictions.jsonl'
elif arm=='l1' and ds!='DeHate':
    src=ROOT/'runs/20261213_visual_coverage'/ds/('retry1_results' if ds=='HateMM' else 'results')/'dense/predictions.jsonl'
else:
    src=root/ds/arm/'readings.jsonl'
    config=json.loads((src.parent/'config.json').read_text())
    assert (config['dataset'],config['global_frames'],config['local_fps'],config['width'])==(ds,k,rate,8)
    assert 'DONE '+ds+' '+arm in (src.parent/'run.log').read_text()
rows=read(src,base,ds)
checks=dict(global_changes=0,speech_changes=0,visual_changes=0,windows=0)
for r,b in zip(rows,base,strict=True):
    a,b=r['extra'],b['extra']
    checks['global_changes']+=int(a['z_video']!=b['z_video'])
    for x,y in zip(a['windows'],b['windows'],strict=True):
        checks['windows']+=1
        for name in ['speech','visual']:
            checks[name+'_changes']+=int(x.get('z_'+name)!=y.get('z_'+name))
print(checks,flush=True)
if k==20:
    assert not checks['global_changes'] and not checks['speech_changes']
if arm!='default':
    assert checks['visual_changes']
    if k!=20: assert checks['global_changes']
vals,params=score(rows,global_frames=k,local_fps=rate)
if arm!='default':
    vals['fixed_weights']=score(rows)[0]['full']
    vals['weights_only']=score(base,global_frames=k,local_fps=rate)[0]['full']
cfg=dict(host=socket.gethostname(),source=str(src),reference=str(source),global_frames=k,local_fps=rate,width=8,params=params,changes=checks,code='sampling_eval.py 2026-12-19',command=sys.argv,development_selected=True)
(dest/'config.json').write_text(json.dumps(cfg,indent=2))
write(dest,rows,vals)
subprocess.run([sys.executable,str(Path(__file__).with_name('evaluate_arms.py')),str(dest)],check=True)
if arm=='default':
    def metrics(d):
        return json.loads((d/'results/full/metrics.json').read_text())['per_dataset'][0]
    m0=metrics(ROOT/'runs/20261213_hatespan_fix'/ds)
    m=metrics(dest)
    for metric in ['frame_ROC_AUC','frame_PR_AUC','within_video_macro_ROC_AUC']:
        assert abs(m[metric]-m0[metric])<1e-12
    print('MATCH frozen')
print('DONE',ds,arm)
