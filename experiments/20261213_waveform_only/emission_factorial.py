"""R4 registered channel-emission factorial; same-directory input utilities, no label fitting."""
import argparse,itertools,json,os,socket,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,norm
from score import ROOT,NATIVE,read,or_odds,frames
from src.temporal import fixed_binary_logodds

def main():
    ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('out',type=Path);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(args.out/'run.pid').write_text(str(os.getpid()));start=time.perf_counter()
    rows=read(NATIVE,args.dataset);audio=read(ROOT/'runs/20261213_waveform_only'/args.dataset/'results/predictions.jsonl',args.dataset);assert rows.keys()==audio.keys() and len(rows)==(215 if args.dataset=='HateMM' else 118)
    raw={};raw_three={};native={};positive={};glob={};entries=[[],[],[]];normal={}
    for v,r in rows.items():
        a=audio[v];assert a['extra']['model']=='Qwen/Qwen2-Audio-7B-Instruct' and r['duration']==a['duration'];w=r['extra']['windows'];aw=a['extra']['windows'];assert [(x['start'],x['end']) for x in w]==[(x['start'],x['end']) for x in aw]
        x=np.array([[z['z_visual'],z['z_speech'] if z.get('z_speech') is not None else 0,b['z_audio']] for z,b in zip(w,aw,strict=True)]);assert np.isfinite(x).all();raw[v]=x;normal[v]=np.zeros_like(x)
        for i,(z,b) in enumerate(zip(w,aw,strict=True)):
            for m,val in enumerate([z["z_visual"],z.get("z_speech"),b["z_audio"]]):
                if val is not None:entries[m].append((v,i,val))
        positive[v]=float(np.mean([max([0]+[z[m] for m in ["z_visual","z_speech"] if z.get(m) is not None]) for z in w]))
        native[v]=float(np.mean([max(z[m] for m in ['z_visual','z_speech'] if z.get(m) is not None) for z in w]));raw_three[v]=float(np.mean([max([z[m] for m in ['z_visual','z_speech'] if z.get(m) is not None]+[b['z_audio']]) for z,b in zip(w,aw,strict=True)]));glob[v]=r['extra']['z_video']
    for m,seq in enumerate(entries):
        transformed=2*norm.ppf((rankdata([e[2] for e in seq])-.5)/len(seq))
        for (v,i,_),z in zip(seq,transformed,strict=True):normal[v][i,m]=z
    scale=lambda d:{v:x/np.std(list(d.values())) for v,x in d.items()};native=scale(native);raw_three=scale(raw_three);g=scale(glob);base=dict(positive_native=scale(positive),raw_three=raw_three,native_window=native,native_signed={v:native[v]+g[v] for v in rows})
    cfg=dict(host=socket.gethostname(),code='experiments/20261213_waveform_only/emission_factorial.py 2026-12-13',source=str(NATIVE),waveform_source=str(ROOT/'runs/20261213_waveform_only'/args.dataset/'results/predictions.jsonl'),emission='R=rawLLR coefficient1, N=2normalrank; missingS0',modes=[''.join(x) for x in itertools.product('RN',repeat=3)]+[''.join(x)+'X' for x in itertools.product('RN',repeat=2)],k=[1,2],mean_windows=10,rank_amplitude=1,keys=list(base)+['consistent_raw_OR'],development_selected=True,new_model_calls=0)
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    for mode in cfg['modes']:
        observations={v:[(raw[v] if char=='R' else normal[v])[:,m] for m,char in enumerate(mode) if char!='X'] for v in raw}
        key=scale({v:float(np.mean(or_odds([x[:,m] for m,char in enumerate(mode) if char!='X']))) for v,x in raw.items()});keys={**base,'consistent_raw_OR':key}
        for k in cfg['k']:
            handles={};modepath=args.out/(mode+'_k'+str(k))
            for name in list(keys)+['raw_posterior']+[x+'_key_only' for x in keys]:
                folder=modepath/name;folder.mkdir(parents=True);handles[name]=(folder/'predictions.jsonl').open('x')
            for v,r in rows.items():
                curve=frames(r,or_odds([fixed_binary_logodds(x,k) for x in observations[v]]));rank=(rankdata(curve)-.5)/len(curve)-.5;values={name:vals[v]+rank for name,vals in keys.items()};values['raw_posterior']=curve;values.update({name+'_key_only':np.full(len(curve),vals[v]) for name,vals in keys.items()})
                for name,y in values.items():assert np.isfinite(y).all();handles[name].write(json.dumps(dict(method=mode+'_k'+str(k)+'_'+name,dataset=args.dataset,video_id=v,duration=r['duration'],score_curve=y.tolist(),intervals=[]))+'\n')
            for f in handles.values():f.close()
    (args.out/'time.json').write_text(json.dumps(dict(generation_seconds=time.perf_counter()-start,new_calls=0,gpu_seconds=0)))
    from src.eval.evaluate_four_datasets import main as evaluate
    for p in args.out.glob('*/*/predictions.jsonl'):
        sys.argv=['evaluate','--predictions',str(p),'--gt-dir',str(ROOT/'data/gt_4fps'),'--out',str(p.parent/'metrics.json'),'--datasets',args.dataset];evaluate()
    print('DONE',flush=True)
if __name__=='__main__':main()
