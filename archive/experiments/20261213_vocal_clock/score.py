"""Frozen candidate4 and matched controls. GT is read only by canonical evaluator."""
import argparse,json,math,os,socket,sys,time,wave
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm,rankdata
from scipy.ndimage import uniform_filter1d,gaussian_filter1d,median_filter
from model import Availability,clock_logodds,gated_or
ROOT=next(p for p in Path(__file__).resolve().parents if (p/"AGENTS.md").exists());sys.path.insert(0,str(ROOT))
from src.temporal import fixed_binary_logodds
SOURCE=ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl'
MODES=['full','no_clock','no_emission_weight','no_availability','independent','shifted']+[f'{m}_{w}' for m in ['hmm','hsmm','moving','gaussian','median'] for w in ['weighted','unweighted']]

def decode(x,mean_a,d,mode):
    if mode=='no_availability':mean_a=np.ones_like(mean_a);d=np.ones_like(d)
    if mode in ['full','shifted','no_clock','no_emission_weight','no_availability']:
        v=fixed_binary_logodds(x[:,0]);s=clock_logodds(x[:,1]*(1 if mode=='no_emission_weight' else mean_a),np.ones_like(d) if mode in ['no_clock','no_availability'] else d)
    elif mode=='independent':v=x[:,0];s=x[:,1]*mean_a
    else:
        name,weight=mode.split('_');s=x[:,1]*(mean_a if weight=='weighted' else 1);v=x[:,0]
        if name in ['hmm','hsmm']:v=fixed_binary_logodds(v,1 if name=='hmm' else 2);s=fixed_binary_logodds(s,1 if name=='hmm' else 2)
        elif name=='moving':v=uniform_filter1d(v,3,mode='nearest');s=uniform_filter1d(s,3,mode='nearest')
        elif name=='gaussian':v=gaussian_filter1d(v,1,radius=3,mode='nearest');s=gaussian_filter1d(s,1,radius=3,mode='nearest')
        elif name=='median':v=median_filter(v,3,mode='nearest');s=median_filter(s,3,mode='nearest')
        else:raise ValueError(mode)
    return v,s

def main():
    ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('out',type=Path);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(args.out/'run.pid').write_text(str(os.getpid()));start=time.perf_counter()
    rows=[r for r in map(json.loads,SOURCE.open()) if r['dataset']==args.dataset and not r.get('error')];assert len(rows)==(215 if args.dataset=='HateMM' else 118) and len({r['video_id'] for r in rows})==len(rows)
    prot=np.load(ROOT/'data/vocal_activity_imagebind/text_prototypes.npy').astype(np.float64);assert prot.shape==(4,1024)
    evidence={r['video_id']:np.zeros((len(r['extra']['windows']),2)) for r in rows}
    for m,key in enumerate(['z_visual','z_speech']):
        entries=[(r['video_id'],i,w[key]) for r in rows for i,w in enumerate(r['extra']['windows']) if w.get(key) is not None];z=2*norm.ppf((rankdata([e[2] for e in entries])-.5)/len(entries))
        for (v,i,_),u in zip(entries,z):evidence[v][i,m]=u
    data={};native={};glob={};activity_summary=[]
    for r in rows:
        vid=r['video_id'];windows=r['extra']['windows'];n=max(1,math.floor(r['duration']*4));t=(np.arange(n)+.5)/4;idx=np.full(n,-1,int);count=np.zeros(n,int)
        starts=np.array([w['start'] for w in windows]);ends=np.array([w['end'] for w in windows]);centres=(starts+ends)/2
        for i,w in enumerate(windows):sel=(t>=w['start'])&(t<w['end']);idx[sel]=i;count[sel]+=1
        assert (count==1).all()
        feat=np.load(ROOT/'data/retrieval_hate_repro/imagebind_audio'/args.dataset/(vid+'.npy')).astype(np.float64);assert feat.ndim==2 and feat.shape[1]==1024 and np.isfinite(feat).all();norms=np.linalg.norm(feat,axis=1);assert (norms>0).all();logits=(feat/norms[:,None])@prot.T;av=np.exp(logsumexp(logits[:,:2],axis=1)-logsumexp(logits,axis=1))
        with wave.open(str(ROOT/'data/audio16k'/args.dataset/(vid+'.wav'))) as f:assert f.getframerate()==16000 and f.getnchannels()==1;audio_end=f.getnframes()/f.getframerate()
        a=Availability(av,audio_end);shift=Availability(np.roll(av,-max(1,len(av)//2)),audio_end)
        raw=np.array([[w['z_visual'],w['z_speech'] if w.get('z_speech') is not None else 0] for w in windows]);native[vid]=float(np.mean([max(w[m] for m in ['z_visual','z_speech'] if w.get(m) is not None) for w in windows]));glob[vid]=r['extra']['z_video']
        data[vid]=(t,idx,starts,ends,centres,a,shift,raw)
        activity_summary.append(dict(video_id=vid,audio_end=audio_end,bins=len(av),mean=float(av.mean()),minimum=float(av.min()),maximum=float(av.max())))
    cfg=dict(host=socket.gethostname(),code='experiments/20261213_vocal_clock/{score,model,text_inputs}.py 2026-12-13',dataset=args.dataset,source=str(SOURCE),audio='data/retrieval_hate_repro/imagebind_audio',audio_support='data/audio16k',prototypes='data/vocal_activity_imagebind/text_prototypes.npy',modes=MODES,mean_windows=10,clock_eigenvalue=.8,window_seconds=8,rank_amplitude=1,readouts=['activity_key','native_key','signed_key','raw_posterior','key_only'],development_selected=True,GT_method_input=False)
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2));(args.out/'activity.json').write_text(json.dumps(activity_summary,indent=2));sn=np.std(list(native.values()));sg=np.std(list(glob.values()));assert sn>0 and sg>0
    for mode in MODES:
        curves={};keys={}
        for r in rows:
            vid=r['video_id'];t,idx,starts,ends,centres,a,shift,raw=data[vid];a=shift if mode=='shifted' else a
            frame_a=a.at(t);mean_a=(a.integral(ends)-a.integral(starts))/(ends-starts);d=np.diff(a.integral(centres))/8
            if mode=='no_availability':frame_a=np.ones_like(t)
            v,s=decode(evidence[vid],mean_a,d,mode);curve=gated_or(v[idx],s[idx],frame_a);assert np.isfinite(curve).all();curves[vid]=curve
            keys[vid]=float(np.mean(gated_or(raw[idx,0],raw[idx,1],frame_a)))
        sd=np.std(list(keys.values()));assert sd>0
        handles={}
        for readout in cfg['readouts']:
            out=args.out/mode/readout;out.mkdir(parents=True);handles[readout]=(out/'predictions.jsonl').open('x')
        for r in rows:
            vid=r['video_id'];curve=curves[vid];rank=(rankdata(curve)-.5)/len(curve)-.5;values=dict(activity_key=keys[vid]/sd+rank,native_key=native[vid]/sn+rank,signed_key=native[vid]/sn+glob[vid]/sg+rank,raw_posterior=curve,key_only=np.full(len(curve),keys[vid]/sd))
            for name,y in values.items():handles[name].write(json.dumps(dict(method=mode+'_'+name,dataset=args.dataset,video_id=vid,duration=r['duration'],score_curve=y.tolist(),intervals=[]))+'\n')
        for f in handles.values():f.close()
    (args.out/'generation.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,new_audio_forwards=0,new_video_forwards=0),indent=2))
    from src.eval.evaluate_four_datasets import main as evaluate
    for p in args.out.glob('*/*/predictions.jsonl'):
        sys.argv=['evaluate','--predictions',str(p),'--gt-dir',str(ROOT/'data/gt_4fps'),'--out',str(p.parent/'metrics.json'),'--datasets',args.dataset];evaluate()
    print('DONE',flush=True)
if __name__=='__main__':main()
