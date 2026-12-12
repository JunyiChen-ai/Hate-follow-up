"""No-GT native visual coverage inventory; no model calls."""
import json,math,socket,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'runs/20261213_visual_coverage/coverage';out.mkdir(parents=True,exist_ok=False)
(out/'run.log').write_text(socket.gethostname()+'\n');(out/'run.pid').write_text(str(os.getpid()))
rows=[json.loads(x) for x in (ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl').open()]
summary={};details=[]
for ds in ['HateMM','HateClipSeg']:
 subset=[r for r in rows if r['dataset']==ds and not r.get('error')];counts=[];first=[];last=[]
 for r in subset:
  p=ROOT/'data/temporal_retrieved_kv'/ds/r['video_id'];m=json.loads((p/'metadata.json').read_text());s=m['source'];assert s['duration']==r['duration'] and s['source_fps']==.5
  entries={e['index']:e for e in s['entries']};times=[entries[i]['time'] for i in s['selected_indices']];assert all((p/'frames'/f'frame_{i:08d}.png').is_file() for i in s['selected_indices'])
  for w in r['extra']['windows']:
   a,b=w['start'],w['end'];t=[x for x in times if a<=x<b];counts.append(len(t));f=min(t)-a if t else b-a;l=b-max(t) if t else b-a;first.append(f);last.append(l);details.append(dict(dataset=ds,video_id=r['video_id'],start=a,end=b,n=len(t),first_gap=f,last_gap=l))
 summary[ds]=dict(videos=len(subset),windows=len(counts),empty=sum(n==0 for n in counts),counts={str(n):counts.count(n) for n in sorted(set(counts))},maximum_first_gap=max(first),maximum_last_gap=max(last))
(out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'windows.json').write_text(json.dumps(details));(out/'config.json').write_text(json.dumps(dict(code='experiments/20261213_visual_coverage/inventory_frames.py 2026-12-13',GT_read=False,source='runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl',frame_cache='data/temporal_retrieved_kv'),indent=2));(out/'run.log').write_text(socket.gethostname()+'\nDONE\n');print(json.dumps(summary,indent=2))
