"""Single Qwen3.5 Reader acquisition, native inputs and independent branches; no GT."""
import argparse,json,math,os,socket,sys,time
from pathlib import Path
import torch
from engine import ROOT,MODEL,SCOPE_QUESTION,Q35Judge,build,local_margin,full_reference,tensors,serialize_set
from src.mllm_judge import yesno_question
from src.video_inputs import frame_paths,load_manifest,load_asr,fixed_windows,window_text
from src.window_evidence import aligned_words,aligned_slice,local_frames,in_window,window_prediction

@torch.no_grad()
def read_video(j,row,segments,rec,verify):
    torch.cuda.synchronize();start=time.perf_counter();torch.cuda.reset_peak_memory_stats();cache,ctx=build(j,frame_paths(row['dataset'],row['video_id'],20),segments,verify);torch.cuda.synchronize();prefix_seconds=time.perf_counter()-start;v=[];s=[];checks=[];vision_seconds=0;speech_seconds=0;verification_seconds=0;calls=0
    snapshots=[x.clone() for x in tensors(cache)] if verify else None
    if verify:
        torch.cuda.synchronize();timer=time.perf_counter();j.model.model.rope_deltas=None;reference=j.plain_margin(ctx['msgs'],ctx['files'],SCOPE_QUESTION);j.model.model.rope_deltas=ctx['rope'].clone();error=abs(reference-ctx['global_margin']);assert error<=.1,('global cached/full discrepancy',error);checks.append(dict(kind='global',cached=ctx['global_margin'],full=reference,error=error));torch.cuda.synchronize();verification_seconds+=time.perf_counter()-timer
    frames=local_frames(row);windows=fixed_windows(row['duration'],8)
    for i,(a,b) in enumerate(windows):
        body=window_text(segments,a,b);speech=aligned_slice(rec,a,b,body);inside=in_window(frames,a,b);vq=yesno_question(i,len(windows),a,b,body,'visual');sq=yesno_question(i,len(windows),a,b,speech,'speech') if speech and speech.strip() else None
        torch.cuda.synchronize();timer=time.perf_counter();zv=local_margin(j,cache,ctx,inside,vq,verify);torch.cuda.synchronize();vision_seconds+=time.perf_counter()-timer;v.append(zv);calls+=1
        torch.cuda.synchronize();timer=time.perf_counter();zs=local_margin(j,cache,ctx,[],sq,verify) if sq is not None else None;torch.cuda.synchronize();speech_seconds+=time.perf_counter()-timer;s.append(zs);calls+=int(zs is not None)
        if verify:
            torch.cuda.synchronize();timer=time.perf_counter()
            for kind,ff,qq,z in [('visual',inside,vq,zv),('speech',[],sq,zs)]:
                if qq is None:continue
                again=local_margin(j,cache,ctx,ff,qq,True);assert again==z,('branch isolation',kind,i,again,z)
                reference,n=full_reference(j,ctx,ff,qq);error=abs(reference-z);assert error<=.1,('cached/full discrepancy',kind,i,error);checks.append(dict(kind=kind,window=i,cached=z,full=reference,error=error,full_tokens=n,local_frames=len(ff)))
            current=list(tensors(cache));assert len(current)==len(snapshots) and all(torch.equal(a,b) for a,b in zip(current,snapshots,strict=True));torch.cuda.synchronize();verification_seconds+=time.perf_counter()-timer
    assert all(math.isfinite(x) for x in v+s if x is not None)
    torch.cuda.synchronize();seconds=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()/2**30;result=window_prediction(row,ctx,v,s,'qwen35_native',seconds,'experiments/20261213_reader_q35/read.py 2026-12-13');result['extra'].update(model=MODEL,non_thinking=True,cache_policy='deep-copy complete recurrent and full-attention cache; no crop',cost=dict(prefix_seconds=prefix_seconds,visual_seconds=vision_seconds,speech_seconds=speech_seconds,verification_seconds=verification_seconds,local_calls=calls,prefix_forwards=3,peak_gib=peak),verification=checks);return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True,choices=['HateMM','HateClipSeg']);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--verify',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(args.out/'run.pid').write_text(str(os.getpid()));torch.manual_seed(0)
    import transformers
    cfg=dict(host=socket.gethostname(),dataset=args.dataset,model=MODEL,weight_path='data/assets/Qwen3.5-9B',dtype='bfloat16',torch=torch.__version__,transformers=transformers.__version__,seed=0,thinking=False,frame_fps=.5,global_frames=20,window_seconds=8,scope_question=SCOPE_QUESTION,verify=args.verify,bf16_full_cached_margin_tolerance=.1,GT_read=False,code='experiments/20261213_reader_q35/{read,engine}.py 2026-12-13',command=sys.argv)
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2));rows=load_manifest(ROOT/'data/omsl_v6_inputs/manifests/all_test.jsonl',[args.dataset]);rows=rows[:args.limit] if args.limit else rows;asr=load_asr(args.dataset);words=aligned_words(args.dataset);start=time.perf_counter();j=Q35Judge(ROOT/'data/assets/Qwen3.5-9B');load_seconds=time.perf_counter()-start;(args.out/'loading_info.json').write_text(json.dumps(j.loading_info,indent=2,default=serialize_set));assert set(j.yes_ids).isdisjoint(j.no_ids)
    with (args.out/'predictions.jsonl').open('x') as f:
        for i,row in enumerate(rows):
            r=read_video(j,row,asr.get(row['video_id'],[]),words.get(row['video_id']),args.verify);f.write(json.dumps(r)+'\n');f.flush();print(i+1,len(rows),row['video_id'],r['extra']['cost'],flush=True)
    (args.out/'completion.json').write_text(json.dumps(dict(videos=len(rows),model_load_seconds=load_seconds,whole_process_seconds=time.perf_counter()-start),indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
