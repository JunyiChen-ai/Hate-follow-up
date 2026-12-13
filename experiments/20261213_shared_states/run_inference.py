"""One complete corpus; score generation does not load GT. Evaluation is a separate CLI."""
import argparse,json,os,socket,time,math,shutil,atexit
from pathlib import Path
import numpy as np
from scipy.special import logsumexp,expit
from scipy.ndimage import uniform_filter1d,gaussian_filter1d,median_filter
from collapsed_fit import fit
from fast_posterior import semantic_scores_fast as semantic_scores
from fast_controls import matched_fast as matched
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main'


def upsample(r,values):
    t=(np.arange(max(1,math.floor(r['duration']*4)))+.5)/4;y=np.zeros(len(t));counts=np.zeros(len(t),int)
    for w,v in zip(r['extra']['windows'],values,strict=True):
        sel=(t>=w['start'])&(t<w['end']);y[sel]=v;counts[sel]+=1
    assert (counts==1).all() and np.isfinite(y).all();return y


def ess(x):
    x=np.array(x,float);x-=x.mean();v=x@x
    if v==0:return None
    ac=np.correlate(x,x,'full')[len(x)-1:]/v;s=0.
    for j in range(1,len(x)-1,2):
        a=ac[j]+ac[j+1]
        if a<=0:break
        s+=a
    return float(min(len(x),len(x)/(1+2*s)))


def diagnose(info,detail,seqs):
    kept=np.array(info['trace'])[info['burn']::info['thin']];n=len(detail['event_draw']);half=n//2
    probs=np.exp(detail['event_draw']);valid=np.arange(probs.shape[1])[:,None]<np.array([len(s) for s in seqs])[None]
    halfdiff=np.abs(probs[:half].mean(0)-probs[half:].mean(0))[valid]
    return dict(occupied_ESS=ess(kept[:,2]),conditional_loglik_ESS=ess(kept[:,1]),occupied_quantiles=np.quantile(kept[:,2],[0,.5,1]).tolist(),fraction_at_capacity=float(np.mean(kept[:,2]==info['k'])),probability_half_difference_quantiles=np.quantile(halfdiff,[0,.5,.9,1]).tolist(),probability_half_difference_mean=float(halfdiff.mean()),draws=n)


def require_adequate(diag):
    assert diag['fraction_at_capacity']<=.05, 'Inadequate capacity'
    assert diag['probability_half_difference_mean']<=.005, 'Inadequate posterior mean precision'
    assert diag['probability_half_difference_quantiles'][2]<=.02, 'Inadequate posterior p90 precision'
    assert diag['conditional_loglik_ESS'] is not None and diag['conditional_loglik_ESS']>=20, 'Inadequate likelihood ESS'


def write_scores(rows,all_scores,out,arm):
    for name,ss in all_scores.items():
        dest=out/'results'/name;dest.mkdir(parents=True,exist_ok=False)
        with (dest/'predictions.jsonl').open('x') as f:
            for r,s in zip(rows,ss,strict=True):
                curve=upsample(r,s)
                f.write(json.dumps(dict(method='shared_states_'+arm+'_'+name,dataset=r['dataset'],video_id=r['video_id'],duration=r['duration'],score_curve=curve.tolist(),intervals=[]))+'\n')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('out',type=Path);ap.add_argument('--k',type=int,default=20);ap.add_argument('--initialization',choices=['kmeans','native_signs'],default='kmeans');ap.add_argument('--numerics',choices=['initial','long'],default='initial');ap.add_argument('--arm',choices=['full','iid_shared','order_permuted','no_sharing'],default='full');args=ap.parse_args()
    assert args.k in [20,40], 'Only registered capacities'
    numerics=dict(sweeps=1500,burn=500,thin=5) if args.numerics=='initial' else dict(sweeps=15000,burn=5000,thin=5)
    out=args.out;out.mkdir(parents=True,exist_ok=True);assert set(p.name for p in out.iterdir()) <= {'run.log','launcher.pid'}, 'Refuse existing output';print(socket.gethostname(),flush=True);(out/'run.pid').write_text(str(os.getpid()));started=time.perf_counter()
    atexit.register(lambda: (out/'execution.json').write_text(json.dumps(dict(seconds=time.perf_counter()-started,scoring_complete=(out/'cost.json').exists(),new_GPU_seconds=0,new_model_calls=0))))
    source_cfg=json.loads((SOURCE/'config.json').read_text());assert source_cfg['model']=='Qwen/Qwen3-VL-8B-Instruct'
    rows=sorted([r for r in map(json.loads,(SOURCE/'predictions.jsonl').open()) if r['dataset']==args.dataset and not r.get('error')],key=lambda r:r['video_id']);assert len(rows)==len({r['video_id'] for r in rows})==(215 if args.dataset=='HateMM' else 118)
    seqs=[np.array([[w.get('z_visual'),w.get('z_speech')] for w in r['extra']['windows']],float) for r in rows];assert all(np.isfinite(s[:,0]).all() for s in seqs)
    scale2=np.maximum(np.nanvar(np.concatenate(seqs),axis=0),1e-12)
    cfg=dict(host=socket.gethostname(),source=str(SOURCE),model=source_cfg['model'],dataset=args.dataset,arm=args.arm,code='experiments/20261213_shared_states/{run_inference,collapsed_fit,collapsed,fast_posterior,fast_controls,model}.py 2026-12-13',sampler='collapsed_path_MH_interleaved_every10; iid_original_Gibbs',precision=dict(mean=.005,p90=.02,loglik_ESS=20),seed=20261213,k=args.k,initialization=args.initialization,numerical_profile=args.numerics,**numerics,alpha=1,gamma=1,kappa0=1,a0=2,scale2=scale2.tolist(),dirichlet_floor=1e-300,scale_floor=1e-12,development_selected=True,GT_in_scoring=False,reader_frozen=True)
    (out/'config.json').write_text(json.dumps(cfg,indent=2));(out/'code_snapshot').mkdir()
    for name in ['model.py','controls.py','run.py','run_inference.py','collapsed_fit.py','collapsed.py','fast_posterior.py','fast_controls.py','README.md']:shutil.copy2(Path(__file__).parent/name,out/'code_snapshot'/name)
    perms=None
    if args.arm=='order_permuted':
        rng=np.random.default_rng(20261213);perms=[rng.permutation(len(s)) for s in seqs];seqs=[s[p] for s,p in zip(seqs,perms,strict=True)];(out/'permutations.json').write_text(json.dumps([p.tolist() for p in perms]))
    def progress(it,ll,occ,sec):print(json.dumps(dict(iteration=it,conditional_loglik=ll,occupied=occ,seconds=sec)),flush=True)
    if args.arm=='no_sharing':
        result=[];infos=[];diagnostics=[]
        for i,seq in enumerate(seqs):
            draws,info=fit([seq],k=args.k,scale2=scale2,initialization=args.initialization,**numerics);s,detail=semantic_scores([seq],draws);result+=s;infos.append(info);np.savez_compressed(out/f'draws_{i:03d}.npz',**draws)
            diag=diagnose(info,detail,[seq]);diag['video_id']=rows[i]['video_id'];diagnostics.append(diag)
            (out/'fit.json').write_text(json.dumps(infos));(out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
            require_adequate(diag)
            print(i,rows[i]['video_id'],info['seconds'],flush=True)
        (out/'fit.json').write_text(json.dumps(infos));all_scores={args.arm:result}
    else:
        draws,info=fit(seqs,k=args.k,iid=args.arm=='iid_shared',scale2=scale2,progress=progress,initialization=args.initialization,**numerics);np.savez_compressed(out/'draws.npz',**draws);(out/'fit.json').write_text(json.dumps(info));score,detail=semantic_scores(seqs,draws)
        diag=diagnose(info,detail,seqs)
        (out/'diagnostics.json').write_text(json.dumps(diag,indent=2));require_adequate(diag)
        all_scores={args.arm:score}
        if args.arm=='full':
            raw,_=semantic_scores(seqs,draws,'raw');all_scores['raw']=raw
            # Constant-video equivalent uses frame durations, not unweighted window means.
            const=[]
            for i,(r,s) in enumerate(zip(rows,score,strict=True)):
                le=upsample(r,detail['log_event'][:len(s),i]);ln=upsample(r,detail['log_nonevent'][:len(s),i]);c=logsumexp(le)-logsumexp(ln);const.append(np.full(len(s),c))
            all_scores['constant_video']=const
            all_scores['moving_3']=[uniform_filter1d(s,size=3,mode='nearest') for s in raw]
            all_scores['gaussian_3']=[gaussian_filter1d(s,sigma=1,radius=3,mode='nearest') for s in raw]
            all_scores['median_3']=[median_filter(s,size=3,mode='nearest') for s in raw]
            controls,control_info=matched(seqs,draws,scale2);all_scores.update(controls);(out/'controls.json').write_text(json.dumps(control_info))
        if perms is not None:all_scores={name:[s[np.argsort(p)] for s,p in zip(ss,perms,strict=True)] for name,ss in all_scores.items()}
    write_scores(rows,all_scores,out,args.arm)
    (out/'cost.json').write_text(json.dumps(dict(host=socket.gethostname(),seconds=time.perf_counter()-started,new_GPU_seconds=0,new_model_calls=0,original_reader_cost_retained=True)))
    print('SCORING_DONE',flush=True)
if __name__=='__main__':main()
