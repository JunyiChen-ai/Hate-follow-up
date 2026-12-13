"""Ordinary single-best speech read under the unchanged original 8B scope context."""
import argparse,json,math,os,socket,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.mllm_judge import MODEL,Judge,yesno_question
from src.stance_cache import margin,positions
from src.video_inputs import frame_paths,load_asr,load_manifest,fixed_windows,window_text
from src.window_evidence import aligned_words,aligned_slice,local_frames,in_window,frames_margin,window_prediction
NATIVE=ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main'
def tick():torch.cuda.synchronize();return time.perf_counter()
@torch.no_grad()
def build(j,row,segments,question):
 j.model.model.rope_deltas=None;msgs,files=j.prefix_messages(frame_paths(row['dataset'],row['video_id'],20),segments);text,enc=j.encode_prefix(msgs,files);cache=j.prefix_cache(enc);qid,qtext=j.branch_ids(msgs,question);z=j.cached_margin(cache,qid,in_place=True);stance='Yes' if z>0 else 'No';aid,atext=j.answer_ids(msgs,question,stance);j.extend_cache(cache,aid);history=[{'role':'user','content':[{'type':'text','text':question}]},j.turn('assistant',stance)];ids=torch.cat((enc['input_ids'].to(j.device),torch.tensor([qid+aid],device=j.device)),1);p,delta=positions(j,ids,enc['image_grid_thw'].to(j.device));assert ids.shape[1]==cache.get_seq_length() and torch.equal(delta,j.model.model.rope_deltas)
 return cache,dict(msgs=msgs,files=files,history=history,head=text+qtext+atext,positions=p,rope=delta.clone(),global_margin=z,stance=stance,prefix_tokens=enc['input_ids'].shape[1],stance_cache_tokens=cache.get_seq_length(),stance_cache_logical_start=int(p.max())+1,image_counts=list(j.img_tokens)),dict(prefix_input_ids=enc['input_ids'][0].tolist(),image_grid_thw=enc['image_grid_thw'].tolist(),files=[str(p) for p in files],global_query_ids=qid,answer_ids=aid,global_question=question)
@torch.no_grad()
def read_video(j,row,native,source,segments,words,question,verify):
 start=tick();torch.cuda.reset_peak_memory_stats();cache,ctx,prefixproof=build(j,row,segments,question);prefix_seconds=tick()-start;assert ctx['global_margin']==native['extra']['z_video'] and ctx['stance']==native['extra']['stance'] and ctx['prefix_tokens']==native['extra']['prefix_tokens'];wins=fixed_windows(row['duration'],8);assert len(wins)==len(source['windows'])==len(native['extra']['windows']);visual=[w['z_visual'] for w in native['extra']['windows']];speech=[];proofs=[];branch_seconds=0;verify_seconds=0;new_calls=0;verify_calls=0;frames=local_frames(row) if verify else None
 for i,((a,b),unit,old) in enumerate(zip(wins,source['windows'],native['extra']['windows'],strict=True)):
  assert (unit['i'],unit['start'],unit['end'])==(i,a,b)==(old['i'],old['start'],old['end']);body=window_text(segments,a,b);nativebody=aligned_slice(words,a,b,body);assert bool(nativebody and nativebody.strip())==(old.get('z_speech') is not None)
  if unit['available']:
   text=unit['text'];assert isinstance(text,str) and text.strip();q=yesno_question(i,len(wins),a,b,text,'speech');timer=tick();z=margin(j,cache,ctx,q);branch_seconds+=tick()-timer;new_calls+=1;assert math.isfinite(z)
   if verify:
    timer=tick();again=margin(j,cache,ctx,q);assert again==z;verify_calls+=1;ids,suffix=j.branch_ids(ctx['msgs'],q,ctx['history'],head_text=ctx['head']);assert j.render(j.conv(ctx['msgs'],q,ctx['history']),True)==ctx['head']+suffix;proofs.append(dict(window=i,text=text,question=q,suffix_ids=ids,rendered_text=ctx['head']+suffix,new_margin=z,repeat_margin=again));verify_seconds+=tick()-timer
  else:z=old.get('z_speech')
  speech.append(z)
  if verify:
   timer=tick();qv=yesno_question(i,len(wins),a,b,body,'visual');inside=in_window(frames,a,b);zv=frames_margin(j,cache,ctx,inside,qv) if inside else margin(j,cache,ctx,qv);assert zv==visual[i];verify_calls+=1
   if nativebody and nativebody.strip():zs=margin(j,cache,ctx,yesno_question(i,len(wins),a,b,nativebody,'speech'));assert zs==old['z_speech'];verify_calls+=1
   verify_seconds+=tick()-timer
 assert cache.get_seq_length()==ctx['stance_cache_tokens'];r=window_prediction(row,ctx,visual,speech,'ordinary_local_asr_onebest',tick()-start,'experiments/20261213_local_asr_onebest/read.py 2026-12-13');r['calls']=3+new_calls+verify_calls;r['extra']['model']=MODEL;r['extra']['source_asr_record']=str(source['source_record']);r['extra']['cost']=dict(prefix_seconds=prefix_seconds,speech_seconds=branch_seconds,verification_seconds=verify_seconds,collection_model_calls=3+new_calls+verify_calls,new_speech_calls=new_calls,verification_calls=verify_calls,production_method_calls=3+len(wins)+sum(s is not None for s in speech),cached_visual_reads=len(wins),cached_fallback_speech_reads=sum(not u['available'] and w.get('z_speech') is not None for u,w in zip(source['windows'],native['extra']['windows'],strict=True)),peak_gib=torch.cuda.max_memory_allocated()/2**30);r['extra']['verification']=dict(prefix=prefixproof,queries=proofs) if verify else {};return r

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True,choices=['HateMM','HateClipSeg']);ap.add_argument('--manifest',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--verify',action='store_true');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(a.out/'run.pid').write_text(str(os.getpid()));torch.manual_seed(0)
 import transformers
 sourcecfg=json.loads((NATIVE/'config.json').read_text());assert sourcecfg['model']==MODEL and sourcecfg['window_seconds']==8 and sourcecfg['native_frames']==20 and sourcecfg['GT_read'] is False;question=sourcecfg['scope_question'];native={r['video_id']:r for r in map(json.loads,(NATIVE/'predictions.jsonl').open()) if r['dataset']==a.dataset and not r.get('error')};source={r['video_id']:r for r in map(json.loads,a.manifest.open()) if r['dataset']==a.dataset};rows=load_manifest(ROOT/'data/omsl_v6_inputs/manifests/all_test.jsonl',[a.dataset]);assert set(native)==set(source)=={r['video_id'] for r in rows};assert len(rows)==(215 if a.dataset=='HateMM' else 118);rows=rows[:a.limit] if a.limit else rows;asr=load_asr(a.dataset);words=aligned_words(a.dataset)
 cfg=dict(host=socket.gethostname(),dataset=a.dataset,model=MODEL,manifest=str(a.manifest),native_source=str(NATIVE),scope_question=question,torch=torch.__version__,transformers=transformers.__version__,verify=a.verify,limit=a.limit,GT_read=False,seed=0,code='experiments/20261213_local_asr_onebest/read.py 2026-12-13',cached_V_G_not_free_deployment=True,command=sys.argv);(a.out/'config.json').write_text(json.dumps(cfg,indent=2));start=time.perf_counter();j=Judge(MODEL);load_seconds=time.perf_counter()-start
 with (a.out/'predictions.jsonl').open('x') as f:
  for i,row in enumerate(rows):
   v=row['video_id'];assert row['duration']==native[v]['duration']==source[v]['duration'];r=read_video(j,row,native[v],source[v],asr.get(v,[]),words.get(v),question,a.verify);f.write(json.dumps(r,allow_nan=False)+'\n');f.flush();print(i+1,len(rows),v,r['extra']['cost'],flush=True)
 (a.out/'completion.json').write_text(json.dumps(dict(videos=len(rows),model_load_seconds=load_seconds,process_seconds=time.perf_counter()-start),indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
