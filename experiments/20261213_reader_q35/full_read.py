"""Canonical complete-forward Qwen3.5 Reader; no prefix/recurrent cache reuse."""
import argparse,json,math,os,socket,sys,time
from pathlib import Path
import torch
from engine import ROOT,MODEL,SCOPE_QUESTION,Q35Judge,serialize_set,encode_files,query_messages
from src.mllm_judge import yesno_question,MAX_PIXELS,VIDEO_QUESTION
from src.video_inputs import frame_paths,load_manifest,load_asr,fixed_windows,window_text
from src.window_evidence import aligned_words,aligned_slice,local_frames,in_window,window_prediction

@torch.no_grad()
def forward(j,messages,files,proof=False):
    text=j.render(messages,True);enc=encode_files(j,text,files);ids=enc['input_ids'];grid=enc['image_grid_thw'];assert len(grid)==len(files);merge=j.processor.image_processor.merge_size;patch=j.processor.image_processor.patch_size
    assert all(int(g[1]*g[2])*patch**2<=MAX_PIXELS for g in grid)
    assert int((ids==j.image_token_id).sum())==sum(int(torch.prod(g))//merge**2 for g in grid)
    j.model.model.rope_deltas=None
    out=j.model.model(**j.model_inputs(enc),use_cache=False);assert out.past_key_values is None
    z=j.margins_fp32(out.last_hidden_state[0,-1:])[0];del out;assert math.isfinite(z)
    record=dict(tokens=int(ids.shape[1]),images=len(files),image_tokens=int((ids==j.image_token_id).sum()))
    if proof:record.update(input_ids=ids[0].tolist(),image_grid_thw=grid.tolist(),files=[str(p) for p in files],rendered_text=text)
    return z,record

@torch.no_grad()
def read_video(j,row,segments,rec,verify,scope_history="own",global_question="scope"):
    assert scope_history in ["own","none"]
    assert global_question in ["scope","moderation"];question_text=SCOPE_QUESTION if global_question=="scope" else VIDEO_QUESTION
    torch.cuda.synchronize();start=time.perf_counter();torch.cuda.reset_peak_memory_stats();msgs,files=j.prefix_messages(frame_paths(row['dataset'],row['video_id'],20),segments);gm=j.conv(msgs,question_text)
    timer=time.perf_counter();zg,gp=forward(j,gm,files,verify);torch.cuda.synchronize();global_seconds=time.perf_counter()-timer;stance='Yes' if zg>0 else 'No';history=[{'role':'user','content':[{'type':'text','text':question_text}]},j.turn('assistant',stance)];ctx=dict(msgs=msgs,files=files,history=history if scope_history=='own' else [],global_margin=zg,stance=stance,stance_cache_tokens=None);v=[];s=[];records=[];verification_seconds=0;vision_seconds=0;speech_seconds=0;actual_image_occurrences=gp['images'];actual_input_tokens=gp['tokens'];calls=1
    if verify:
        torch.cuda.synchronize();timer=time.perf_counter();z,p=forward(j,gm,files,True);assert z==zg and p==gp;records.append(dict(kind='global',margin=zg,proof=gp));torch.cuda.synchronize();verification_seconds+=time.perf_counter()-timer
    frames=local_frames(row);windows=fixed_windows(row['duration'],8)
    for i,(a,b) in enumerate(windows):
        body=window_text(segments,a,b);speech=aligned_slice(rec,a,b,body);inside=in_window(frames,a,b)
        for kind,ff,bb in [('visual',inside,body),('speech',[],speech)]:
            if kind=='speech' and not (bb and bb.strip()):s.append(None);continue
            question=yesno_question(i,len(windows),a,b,bb,kind);messages=query_messages(j,ctx,ff,question);allfiles=files+[p for _,p in ff];torch.cuda.synchronize();timer=time.perf_counter();z,p=forward(j,messages,allfiles,verify);torch.cuda.synchronize();elapsed=time.perf_counter()-timer
            if kind=='visual':v.append(z);vision_seconds+=elapsed
            else:s.append(z);speech_seconds+=elapsed
            calls+=1;actual_image_occurrences+=p['images'];actual_input_tokens+=p['tokens']
            if verify:
                torch.cuda.synchronize();timer=time.perf_counter();again,proof=forward(j,messages,allfiles,True);assert again==z and proof==p;records.append(dict(kind=kind,window=i,margin=z,proof=p));torch.cuda.synchronize();verification_seconds+=time.perf_counter()-timer
    assert len(v)==len(s)==len(windows);torch.cuda.synchronize();seconds=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()/2**30;r=window_prediction(row,ctx,v,s,'qwen35_full_forward',seconds,'experiments/20261213_reader_q35/full_read.py 2026-12-13');r['calls']=calls;r['extra'].update(model=MODEL,scope_history=scope_history,global_question_name=global_question,non_thinking=True,cache_policy='none: use_cache=False, reset rope per complete conversation',cost=dict(global_seconds=global_seconds,visual_seconds=vision_seconds,speech_seconds=speech_seconds,verification_seconds=verification_seconds,model_calls=calls,verification_calls=calls if verify else 0,image_occurrences=actual_image_occurrences,input_tokens=actual_input_tokens,verification_image_occurrences=actual_image_occurrences if verify else 0,verification_input_tokens=actual_input_tokens if verify else 0,peak_gib=peak),verification=records);return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True,choices=['HateMM','HateClipSeg']);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--verify',action='store_true');ap.add_argument('--scope-history',choices=['own','none'],default='own');ap.add_argument('--global-question',choices=['scope','moderation'],default='scope');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(args.out/'run.pid').write_text(str(os.getpid()));torch.manual_seed(0)
    import transformers
    cfg=dict(host=socket.gethostname(),dataset=args.dataset,model=MODEL,weight_path='data/assets/Qwen3.5-9B',dtype='bfloat16',torch=torch.__version__,transformers=transformers.__version__,seed=0,thinking=False,frame_fps=.5,global_frames=20,window_seconds=8,global_question_name=args.global_question,global_question_text=SCOPE_QUESTION if args.global_question=='scope' else VIDEO_QUESTION,verify=args.verify,scope_history=args.scope_history,cache=False,replay_tolerance=0,GT_read=False,code='experiments/20261213_reader_q35/{full_read,engine}.py 2026-12-13',command=sys.argv);(args.out/'config.json').write_text(json.dumps(cfg,indent=2));rows=load_manifest(ROOT/'data/omsl_v6_inputs/manifests/all_test.jsonl',[args.dataset]);rows=rows[:args.limit] if args.limit else rows;asr=load_asr(args.dataset);words=aligned_words(args.dataset);start=time.perf_counter();j=Q35Judge(ROOT/'data/assets/Qwen3.5-9B');load_seconds=time.perf_counter()-start;(args.out/'loading_info.json').write_text(json.dumps(j.loading_info,indent=2,default=serialize_set));assert set(j.yes_ids).isdisjoint(j.no_ids)
    with (args.out/'predictions.jsonl').open('x') as f:
        for i,row in enumerate(rows):
            r=read_video(j,row,asr.get(row['video_id'],[]),words.get(row['video_id']),args.verify,args.scope_history,args.global_question);f.write(json.dumps(r)+'\n');f.flush();print(i+1,len(rows),row['video_id'],r['extra']['cost'],flush=True)
    (args.out/'completion.json').write_text(json.dumps(dict(videos=len(rows),model_load_seconds=load_seconds,whole_process_seconds=time.perf_counter()-start),indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
