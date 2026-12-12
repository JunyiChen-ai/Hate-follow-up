"""Acquire independent 1fps PNG inputs, checking decoded metadata against native cache."""
import argparse,json,math,os,socket,sys,time
from pathlib import Path
import av
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.actual_video_frames import resolve_video
from src.video_inputs import load_manifest

def acquire(row):
 p=ROOT/'data/visual_coverage_1fps'/row['dataset']/row['video_id'];p.mkdir(parents=True,exist_ok=True)
 old=json.loads((ROOT/'data/temporal_retrieved_kv'/row['dataset']/row['video_id']/'metadata.json').read_text())['source']
 assert old['duration']==row['duration'];entries=[];selected=[];pointer=0;last=-math.inf;origin=None;count=0;begin=time.perf_counter()
 with av.open(str(resolve_video(row))) as c:
  stream=c.streams.video[0];stream.thread_type='AUTO';container_origin=float(c.start_time/av.time_base) if c.start_time is not None else None;origin=float(old['origin']);assert math.isfinite(origin)
  for index,frame in enumerate(c.decode(stream)):
   count+=1;assert frame.pts is not None;absolute=float(frame.pts*frame.time_base)
   if origin is None:origin=absolute
   t=absolute-origin;assert t>last;last=t
   if not 0<=t<float(row['duration']):continue
   e=dict(index=index,pts=int(frame.pts),time=t,absolute=absolute,time_base=[frame.time_base.numerator,frame.time_base.denominator],width=frame.width,height=frame.height);entries.append(e)
   if pointer<math.ceil(row['duration']) and t>=pointer:
    with frame.to_image().convert('RGB') as image:image.save(p/f'frame_{index:08d}.png')
    selected.append(index)
    while pointer<math.ceil(row['duration']) and t>=pointer:pointer+=1
 assert entries==old['entries'] and origin==old['origin'] and count==old['decoded_frames'];assert set(old['selected_indices'])<=set(selected)
 result=dict(dataset=row['dataset'],video_id=row['video_id'],duration=row['duration'],source_fps=1,time_origin_rule='trusted native cache origin',container_origin_current=container_origin,GT_read=False,host=socket.gethostname(),generator='experiments/20261213_visual_coverage/prepare.py 2026-12-13',input_video=str(resolve_video(row)),entries=entries,selected_indices=selected,origin=origin,decoded_frames=count,decode_seconds=time.perf_counter()-begin)
 (p/'metadata.json').write_text(json.dumps(result));return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=0);ap.add_argument('--resume',action='store_true');args=ap.parse_args();rows=load_manifest(ROOT/'data/omsl_v6_inputs/manifests/all_test.jsonl',['HateMM','HateClipSeg'])
 if args.limit:rows=rows[:args.limit]
 print(socket.gethostname(),flush=True)
 for i,r in enumerate(rows):
  p=ROOT/'data/visual_coverage_1fps'/r['dataset']/r['video_id']/'metadata.json'
  if p.exists():
   if not args.resume:raise FileExistsError(p)
   m=json.loads(p.read_text());old=json.loads((ROOT/'data/temporal_retrieved_kv'/r['dataset']/r['video_id']/'metadata.json').read_text())['source']
   assert m['dataset']==r['dataset'] and m['video_id']==r['video_id'] and m['duration']==r['duration'] and m['source_fps']==1 and m['GT_read'] is False
   assert m['entries']==old['entries'] and m['origin']==old['origin'] and m['decoded_frames']==old['decoded_frames'] and set(old['selected_indices'])<=set(m['selected_indices'])
   assert all((p.parent/f'frame_{k:08d}.png').is_file() for k in m['selected_indices']);print('SKIP_VALID',i+1,r['dataset'],r['video_id'],flush=True);continue
  if p.parent.exists() and any(p.parent.iterdir()):raise RuntimeError('Preserve incomplete cache before retry: '+str(p.parent))
  result=acquire(r);print(i+1,len(rows),r['dataset'],r['video_id'],len(result['selected_indices']),round(result['decode_seconds'],2),flush=True)
 print('DONE',flush=True)
if __name__=='__main__':main()
