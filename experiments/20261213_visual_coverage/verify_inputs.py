"""Full no-label source witness: metadata, image parsing and native/dense pixel equality."""
import argparse,json,socket,time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];rows=[json.loads(x) for x in (ROOT/'data/omsl_v6_inputs/manifests/all_test.jsonl').open() if json.loads(x)['dataset'] in ['HateMM','HateClipSeg']];out=ROOT/'runs/20261213_visual_coverage/input_preparation';start=time.perf_counter();report={}
ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['HateMM','HateClipSeg']);args=ap.parse_args()
if args.dataset:rows=[r for r in rows if r['dataset']==args.dataset]
assert len(rows)==({'HateMM':215,'HateClipSeg':118}[args.dataset] if args.dataset else 333)
for r in rows:
 ds,v=r['dataset'],r['video_id'];dense=ROOT/'data/visual_coverage_1fps'/ds/v;native=ROOT/'data/temporal_retrieved_kv'/ds/v;m=json.loads((dense/'metadata.json').read_text());old=json.loads((native/'metadata.json').read_text())['source'];assert m['dataset']==ds and m['video_id']==v and m['duration']==r['duration'] and m['GT_read'] is False;assert m['entries']==old['entries'] and m['origin']==old['origin'] and m['decoded_frames']==old['decoded_frames'];assert set(old['selected_indices'])<=set(m['selected_indices']);entries={e['index']:e for e in m['entries']};seen=set()
 for i in m['selected_indices']:
  assert i not in seen;seen.add(i)
  with Image.open(dense/f'frame_{i:08d}.png') as im:
   im.load();assert im.format=='PNG' and im.size==(entries[i]['width'],entries[i]['height']);pixels=np.asarray(im.convert('RGB'))
   if i in old['selected_indices']:
    with Image.open(native/'frames'/f'frame_{i:08d}.png') as ref:assert np.array_equal(pixels,np.asarray(ref.convert('RGB'))),(ds,v,i)
 a=report.setdefault(ds,dict(videos=0,dense_images=0,native_pixel_pairs=0,decode_seconds=0.));a['videos']+=1;a['dense_images']+=len(seen);a['native_pixel_pairs']+=len(old['selected_indices']);a['decode_seconds']+=m['decode_seconds']
report.update(host=socket.gethostname(),verification_seconds=time.perf_counter()-start,GT_read=False,code='experiments/20261213_visual_coverage/verify_inputs.py 2026-12-13');(out/('verification_'+args.dataset+'.json' if args.dataset else 'verification.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True);print('DONE',flush=True)
