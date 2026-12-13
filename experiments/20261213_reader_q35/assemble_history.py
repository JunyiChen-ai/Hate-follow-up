"""Assemble one deterministic Q35 history setting per modality, never average observations."""
import argparse,json,os,socket,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def load(p,ds):
 rows=[r for r in map(json.loads,(p/'predictions.jsonl').open()) if r['dataset']==ds and not r.get('error')];d={r['video_id']:r for r in rows};assert len(d)==len(rows)==(215 if ds=='HateMM' else 118);return d

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('out',type=Path);a=ap.parse_args();ds=a.dataset;a.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(a.out/'run.pid').write_text(str(os.getpid()));start=time.perf_counter();root=ROOT/'runs/20261213_reader_q35';ownpath=root/ds/'results';nonepath=root/'r2'/ds/'results';own,none=load(ownpath,ds),load(nonepath,ds);assert own.keys()==none.keys();assert (nonepath/'history_comparison.json').exists() or (nonepath.parent/'history_comparison.json').exists()
 cfg=dict(host=socket.gethostname(),dataset=ds,code='experiments/20261213_reader_q35/assemble_history.py 2026-12-13',own_source=str(ownpath),none_source=str(nonepath),primary='Vnone_Sown',new_model_calls=0,new_GPU_seconds=0,development_selected=True,no_per_video_or_corpus_routing=True);(a.out/'config.json').write_text(json.dumps(cfg,indent=2));checks=[]
 for v in own:
  x,y=own[v],none[v];ex,ey=x['extra'],y['extra'];assert x['duration']==y['duration'];assert ex.get('scope_history','own')=='own' and ey['scope_history']=='none'
  for k in ['z_video','stance','prefix_tokens','model','non_thinking','cache_policy']:assert ex[k]==ey[k],(v,k)
  assert ex['model']=='Qwen/Qwen3.5-9B' and ex['non_thinking'];assert len(ex['windows'])==len(ey['windows']);ns=0
  for wx,wy in zip(ex['windows'],ey['windows'],strict=True):
   for k in ['i','start','end']:assert wx[k]==wy[k]
   assert (wx.get('z_speech') is None)==(wy.get('z_speech') is None);ns+=wx.get('z_speech') is not None
  nv=len(ex['windows']);cx,cy=ex['cost'],ey['cost'];assert cx['model_calls']==cy['model_calls']==1+nv+ns;assert cx['image_occurrences']==cy['image_occurrences'];assert cx['input_tokens']-cy['input_tokens']==119*(nv+ns);checks.append(dict(video_id=v,visual_queries=nv,speech_queries=ns))
 costs={}
 for vh,sh in [('own','own'),('none','none'),('none','own'),('own','none')]:
  name=f'V{vh}_S{sh}';folder=a.out/name;folder.mkdir();selected_seconds=0;calls=0;tokens=0;images=0
  with (folder/'predictions.jsonl').open('x') as f:
   for v in own:
    base=own[v];ex=base['extra'];ve=(own if vh=='own' else none)[v]['extra'];se=(own if sh=='own' else none)[v]['extra'];wins=[];ns=0
    for wv,ws in zip(ve['windows'],se['windows'],strict=True):
     w={k:wv[k] for k in ['i','start','end','z_visual']}
     if ws.get('z_speech') is not None:w['z_speech']=ws['z_speech'];ns+=1
     w['z']=max(w[k] for k in ['z_visual','z_speech'] if w.get(k) is not None);wins.append(w)
    seconds=ex['cost']['global_seconds']+ve['cost']['visual_seconds']+se['cost']['speech_seconds'];selected_seconds+=seconds;calls+=ex['cost']['model_calls'];images+=ex['cost']['image_occurrences'];tokens+=ex['cost']['input_tokens']-119*((len(wins) if vh=='none' else 0)+(ns if sh=='none' else 0))
    extra=dict(z_video=ex['z_video'],stance=ex['stance'],prefix_tokens=ex['prefix_tokens'],windows=wins,model=ex['model'],non_thinking=ex['non_thinking'],cache_policy=ex['cache_policy'],scope_history_by_modality=dict(V=vh,S=sh),reconstructed_selected_branch_seconds=seconds)
    f.write(json.dumps(dict(method='q35_history_'+name,dataset=ds,video_id=v,duration=base['duration'],extra=extra,score_curve=[],intervals=[]),allow_nan=False)+'\n')
  costs[name]=dict(reconstructed_selected_branch_seconds=selected_seconds,model_calls_per_complete_corpus=calls,input_tokens=tokens,image_occurrences=images,fresh_runtime_benchmark=False);(folder/'config.json').write_text(json.dumps({**cfg,'setting':name,'history':dict(V=vh,S=sh),'cost':costs[name]},indent=2))
 (a.out/'verification.json').write_text(json.dumps(dict(videos=checks,checks='same global/source geometry/missingness/model/prefix and119 tokens per removed history query',cost=costs,assembly_seconds=time.perf_counter()-start),indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
