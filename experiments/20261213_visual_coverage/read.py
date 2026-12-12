"""Matched native/shifted/dense visual observation study; source shared-prefix routine
from 20261209_unified_elegant/unified_verdict.py, copied locally to avoid cross-experiment imports.
No labels or evaluation imported. All arms use same model and frozen scope/ASR prefix.
"""
import argparse,json,os,socket,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.mllm_judge import MODEL,Judge,yesno_question
from src.stance_cache import margin,positions
from src.video_inputs import frame_paths,load_manifest,load_asr,fixed_windows,window_text
from src.window_evidence import aligned_words,aligned_slice,local_frames,in_window,frames_margin,window_prediction
SCOPE_QUESTION = (
    "Is the hostile or demeaning content in this video aimed at a group of people defined by a protected "
    "attribute (race, ethnicity, national origin, religion, caste, sex or gender, gender identity, sexual "
    "orientation, disability, or immigration status), or at people because they belong to such a group?"
    "\n\nAnswer \"No\" if it is aimed only at specific individuals, public figures, officials, "
    "organizations, or groups not defined by a protected attribute, or if the video has no hostile content."
    "\n\nAnswer \"Yes\" or \"No\"."
)


@torch.no_grad()
def build_unified_cache(j: Judge, frames, segments, question: str):
    """Build shared prefix cache conditioned on a single video-level verdict question."""
    j.model.model.rope_deltas = None
    msgs, files = j.prefix_messages(frames, segments)
    text, enc = j.encode_prefix(msgs, files)
    cache = j.prefix_cache(enc)
    qid, qtext = j.branch_ids(msgs, question)
    z = j.cached_margin(cache, qid, in_place=True)
    stance = "Yes" if z > 0 else "No"
    aid, atext = j.answer_ids(msgs, question, stance)
    j.extend_cache(cache, aid)
    history = [{"role": "user", "content": [{"type": "text", "text": question}]}, j.turn("assistant", stance)]
    ids = torch.cat((enc["input_ids"].to(j.device), torch.tensor([qid + aid], device=j.device)), 1)
    p, delta = positions(j, ids, enc["image_grid_thw"].to(j.device))
    assert ids.shape[1] == cache.get_seq_length() and torch.equal(delta, j.model.model.rope_deltas)
    return cache, dict(
        msgs=msgs,
        files=files,
        history=history,
        head=text + qtext + atext,
        positions=p,
        rope=delta.clone(),
        global_margin=z,
        stance=stance,
        stance_cache_tokens=cache.get_seq_length(),
        stance_cache_logical_start=int(p.max()) + 1,
        prefix_tokens=enc["input_ids"].shape[1],
        image_counts=list(j.img_tokens),
    )


def dense_frames(row):
 folder=ROOT/'data/visual_coverage_1fps'/row['dataset']/row['video_id'];m=json.loads((folder/'metadata.json').read_text());assert m['GT_read'] is False and m['duration']==row['duration'] and m['source_fps']==1
 entries={e['index']:e for e in m['entries']};dense=[(entries[i]['time'],folder/f'frame_{i:08d}.png') for i in m['selected_indices']];assert all(p.is_file() for _,p in dense)
 # Odd integer targets select same first-at/after rule, not index parity under missing/duplicate frames.
 chosen=[];pointer=0;seq=m['entries']
 for target in range(1,__import__('math').ceil(row['duration']),2):
  while pointer<len(seq) and seq[pointer]['time']<target:pointer+=1
  if pointer<len(seq) and seq[pointer]['index'] not in chosen:chosen.append(seq[pointer]['index'])
 shifted=[(entries[i]['time'],folder/f'frame_{i:08d}.png') for i in chosen];assert all(p.is_file() for _,p in shifted)
 return dense,shifted

@torch.no_grad()
def read_video(j,row,segments,rec,verify_isolation=False):
 torch.cuda.synchronize();start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
 cache,ctx=build_unified_cache(j,frame_paths(row['dataset'],row['video_id'],20),segments,SCOPE_QUESTION)
 torch.cuda.synchronize();prefix_seconds=time.perf_counter()-start;branch_seconds={a:0. for a in ['native','dense','shifted','speech','isolation_replay']}
 dense,shifted=dense_frames(row);views={'native':local_frames(row),'dense':dense,'shifted':shifted};vals={a:[] for a in views};speech=[];windows=fixed_windows(row['duration'],8);calls=0;counts={a:[] for a in views}
 for i,(a,b) in enumerate(windows):
  body=window_text(segments,a,b);text=aligned_slice(rec,a,b,body);vq=yesno_question(i,len(windows),a,b,body,'visual')
  for arm,frames in views.items():
   inside=in_window(frames,a,b);counts[arm].append(len(inside));torch.cuda.synchronize();bt=time.perf_counter();vals[arm].append(frames_margin(j,cache,ctx,inside,vq) if inside else margin(j,cache,ctx,vq));torch.cuda.synchronize();branch_seconds[arm]+=time.perf_counter()-bt;calls+=1
  torch.cuda.synchronize();bt=time.perf_counter()
  speech.append(margin(j,cache,ctx,yesno_question(i,len(windows),a,b,text,'speech')) if text is not None and text.strip() else None);calls+=int(speech[-1] is not None);torch.cuda.synchronize();branch_seconds['speech']+=time.perf_counter()-bt
  if verify_isolation:
   torch.cuda.synchronize();bt=time.perf_counter();inside=in_window(views['native'],a,b);again=frames_margin(j,cache,ctx,inside,vq) if inside else margin(j,cache,ctx,vq)
   assert again==vals['native'][-1],('native V changed after other branches',row['video_id'],i,again,vals['native'][-1]);calls+=1
   if speech[-1] is not None:
    again_s=margin(j,cache,ctx,yesno_question(i,len(windows),a,b,text,'speech'));assert again_s==speech[-1],('S changed on replay',row['video_id'],i);calls+=1
   torch.cuda.synchronize();branch_seconds['isolation_replay']+=time.perf_counter()-bt
 torch.cuda.synchronize();seconds=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()/2**30;out={}
 for arm in views:
  r=window_prediction(row,ctx,vals[arm],speech,'visual_coverage_'+arm,seconds,'experiments/20261213_visual_coverage/read.py 2026-12-13');r['extra']['coverage']=dict(arm=arm,local_counts=counts[arm],all_branches_seconds=seconds,all_local_calls=calls,peak_gib=peak,isolation_replayed=verify_isolation,prefix_seconds=prefix_seconds,branch_seconds=branch_seconds);out[arm]=r
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True,choices=['HateMM','HateClipSeg']);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--verify-isolation',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(args.out/'run.pid').write_text(str(os.getpid()))
 rows=load_manifest(ROOT/'data/omsl_v6_inputs/manifests/all_test.jsonl',[args.dataset]);rows=rows[:args.limit] if args.limit else rows
 import transformers
 cfg=dict(host=socket.gethostname(),model=MODEL,torch=torch.__version__,transformers=transformers.__version__,dataset=args.dataset,arms=['native','dense','shifted'],native_fps=.5,dense_fps=1,shifted_targets='odd integer seconds',window_seconds=8,prefix_frames=20,scope_question=SCOPE_QUESTION,GT_read=False,code='experiments/20261213_visual_coverage/read.py 2026-12-13',seed=0,command=sys.argv,verify_isolation=args.verify_isolation)
 (args.out/'config.json').write_text(json.dumps(cfg,indent=2));torch.manual_seed(0);j=Judge(MODEL);asr=load_asr(args.dataset);words=aligned_words(args.dataset);handles={}
 try:
  for arm in cfg['arms']:
   d=args.out/arm;d.mkdir();handles[arm]=(d/'predictions.jsonl').open('x')
  for i,row in enumerate(rows):
   records=read_video(j,row,asr.get(row['video_id'],[]),words.get(row['video_id']),args.verify_isolation)
   for arm,r in records.items():handles[arm].write(json.dumps(r)+'\n');handles[arm].flush()
   print(i+1,len(rows),row['video_id'],records['native']['extra']['coverage'],flush=True)
 finally:
  for f in handles.values():f.close()
 print('DONE',flush=True)
if __name__=='__main__':main()
