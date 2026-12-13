"""Project the fixed declared cohort into readable video manifests; no GT/model calls."""
import argparse,json,socket,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src import lf_baselines as L

def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 native={(r['dataset'],r['video_id']):r['duration'] for r in map(json.loads,(ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl').open())}
 plan=[];counts={}
 for ds,n in [('HateMM',215),('HateClipSeg',118)]:
  ids=L.cohort(ds);man=L.manifest(ds);assert len(ids)==len(set(ids))==n and set(ids)=={v for d,v in native if d==ds}
  (a.out/f'{ds}.txt').write_text('\n'.join(ids)+'\n')
  with (a.out/f'{ds}_manifest.jsonl').open('x') as f:
   for v in ids:
    row=man[v];assert row['duration']==native[(ds,v)];source=Path(row['video_path']);assert source.is_file(),source
    dest=Path('data/q35_baseline_media')/ds/(v+source.suffix);f.write(json.dumps(dict(dataset=ds,video_id=v,duration=row['duration'],video_path=str(ROOT/dest)))+'\n');plan.append(dict(dataset=ds,video_id=v,source=str(source),destination=str(dest),bytes=source.stat().st_size))
  counts[ds]=dict(videos=n,source_bytes=sum(r['bytes'] for r in plan if r['dataset']==ds))
 cfg=dict(host=socket.gethostname(),code='experiments/20261113_lf_baselines/q35_prepare.py 2026-12-13',GT_read=False,source='existing fixed baseline cohort/raw manifest; IDs/durations checked against native Reader metadata',counts=counts,staged_remote=False)
 (a.out/'config.json').write_text(json.dumps(cfg,indent=2));(a.out/'copy_plan.json').write_text(json.dumps(plan,indent=2));print(json.dumps(cfg,indent=2));print('DONE')
if __name__=='__main__':main()
