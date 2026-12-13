"""Recover single-beam texts from retained source records, with no labels or model calls."""
import argparse,json,math,os,socket,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'runs/20261004_m1_lattice/r2_full_main/records'
NATIVE=ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(a.out/'run.pid').write_text(str(os.getpid()));start=time.perf_counter();native={(r['dataset'],r['video_id']):r for r in map(json.loads,NATIVE.open()) if r['dataset'] in ['HateMM','HateClipSeg'] and not r.get('error')};assert len(native)==333
 cfg=dict(host=socket.gethostname(),code='experiments/20261213_local_asr_onebest/project.py 2026-12-13',source=str(SOURCE),native_geometry_source=str(NATIVE),selection='maximum individual beam weight; ties original beam index; exact saved text; no merged-mass argmax',GT_read=False,new_model_calls=0);(a.out/'config.json').write_text(json.dumps(cfg,indent=2));counts={}
 with (a.out/'manifest.jsonl').open('x') as f:
  for ds in ['HateMM','HateClipSeg']:
   paths=list((SOURCE/ds).glob('*.json'));assert len(paths)==(215 if ds=='HateMM' else 118);seen=set();c=dict(videos=0,windows=0,available=0,unavailable=0)
   for p in sorted(paths):
    r=json.loads(p.read_text());assert r['GT_read'] is False;b=r['base'];v=b['video_id'];assert v not in seen;seen.add(v);ref=native[(ds,v)];assert b['dataset']==ds and b['duration']==ref['duration'];assert len(r['traces'])==len(b['extra']['windows'])==len(ref['extra']['windows']);out=[]
    for t,old,w in zip(r['traces'],b['extra']['windows'],ref['extra']['windows'],strict=True):
     assert all(old[k]==w[k] for k in ['i','start','end']);available=t['available'];assert type(available) is bool;g=t.get('graph');text=None;beam=None
     if available:
      assert g and len(g['beam_weights'])==5;weights=g['beam_weights'];assert all(math.isfinite(x) and x>=0 for x in weights) and abs(sum(weights)-1)<1e-5;beam=max(range(5),key=lambda i:weights[i]);matches=[x for x in g['paths'] if beam in x['beams']];assert len(matches)==1;text=matches[0]['text'];assert isinstance(text,str) and text.strip()
     else:assert not g or not g.get('paths')
     out.append(dict(i=w['i'],start=w['start'],end=w['end'],available=available,text=text,selected_beam=beam));c['windows']+=1;c['available' if available else 'unavailable']+=1
    f.write(json.dumps(dict(dataset=ds,video_id=v,duration=b['duration'],source_record=str(p),windows=out),allow_nan=False)+'\n');c['videos']+=1
   assert seen=={v for d,v in native if d==ds};counts[ds]=c
 result=dict(counts=counts,seconds=time.perf_counter()-start,GT_read=False,new_model_calls=0);(a.out/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('DONE')
if __name__=='__main__':main()
