"""No-GT full fresh-reader provenance, alignment and frozen-field verification."""
import argparse,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset');ap.add_argument('folder',type=Path);args=ap.parse_args();ds=args.dataset
 old={r['video_id']:r for r in map(json.loads,(ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl').open()) if r['dataset']==ds and not r.get('error')}
 arms={a:{r['video_id']:r for r in map(json.loads,(args.folder/a/'predictions.jsonl').open())} for a in ['native','dense','shifted']};assert all(x.keys()==old.keys() for x in arms.values());delta=[];changes={a:0 for a in ['dense','shifted']};calls=0;seconds=0;peak=0;branch={a:0. for a in ['native','dense','shifted','speech','isolation_replay']};prefix=0
 for v,ref in old.items():
  native=arms['native'][v];c=native['extra']['coverage'];calls+=c['all_local_calls'];seconds+=c['all_branches_seconds'];peak=max(peak,c['peak_gib']);prefix+=c['prefix_seconds']
  for a in branch:branch[a]+=c['branch_seconds'][a]
  for a,rows in arms.items():
   r=rows[v];assert r['dataset']==ds and r['duration']==ref['duration'];assert r['extra']['z_video']==native['extra']['z_video'];assert len(r['extra']['windows'])==len(ref['extra']['windows'])
   for w,n,o in zip(r['extra']['windows'],native['extra']['windows'],ref['extra']['windows'],strict=True):
    assert (w['start'],w['end'])==(o['start'],o['end']);assert w.get('z_speech')==n.get('z_speech')
    for k in ['z_visual','z_speech']:
     if w.get(k) is not None:assert math.isfinite(w[k])
    if a!='native':changes[a]+=int(w['z_visual']!=n['z_visual'])
  delta.append(abs(native['extra']['z_video']-ref['extra']['z_video']))
  for n,o in zip(native['extra']['windows'],ref['extra']['windows'],strict=True):
   assert (n.get('z_speech') is None)==(o.get('z_speech') is None)
   delta.append(abs(n['z_visual']-o['z_visual']))
   if n.get('z_speech') is not None:delta.append(abs(n['z_speech']-o['z_speech']))
 result=dict(dataset=ds,videos=len(old),source='runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl',GT_read=False,maximum_native_delta=max(delta),native_exact=all(x==0 for x in delta),visual_changed_windows=changes,all_local_calls=calls,collection_seconds=seconds,prefix_seconds=prefix,branch_seconds=branch,peak_gib=peak,code='experiments/20261213_visual_coverage/verify_readings.py 2026-12-13')
 (args.folder/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert result['native_exact'],'Investigate runtime/input drift before interpreting dense effect';print('DONE')
if __name__=='__main__':main()
