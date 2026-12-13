"""Audit the registered own-to-none intervention from complete saved sources; no GT."""
import argparse,json,math
from pathlib import Path

def load(path):
 rows=list(map(json.loads,(path/'predictions.jsonl').open()));d={r['video_id']:r for r in rows};assert len(d)==len(rows);return d

def main():
 ap=argparse.ArgumentParser();ap.add_argument('old',type=Path);ap.add_argument('new',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args();assert not a.out.exists();old=load(a.old);new=load(a.new);assert old.keys()==new.keys();cfgold=json.loads((a.old/'config.json').read_text());cfgnew=json.loads((a.new/'config.json').read_text());assert cfgold.get('scope_history','own')=='own' and cfgnew['scope_history']=='none' and not cfgold['verify'] and not cfgnew['verify'];changes={'z_visual':0,'z_speech':0};tokens=0;local=0
 for vid,b in old.items():
  r=new[vid];assert r['dataset']==b['dataset']==cfgold['dataset']==cfgnew['dataset'] and r['duration']==b['duration'];e=r['extra'];o=b['extra'];assert e['scope_history']=='none' and o.get('scope_history','own')=='own';assert e['model']==o['model']==cfgold['model']==cfgnew['model'];assert e['z_video']==o['z_video'] and e['stance']==o['stance'];assert len(e['windows'])==len(o['windows']);n=0
  for x,y in zip(e['windows'],o['windows'],strict=True):
   assert (x['start'],x['end'])==(y['start'],y['end'])
   for k in changes:
    assert (x.get(k) is None)==(y.get(k) is None)
    if x.get(k) is not None:assert math.isfinite(x.get(k)) and math.isfinite(y.get(k));n+=1;changes[k]+=int(x.get(k)!=y.get(k))
  c=e['cost'];d=o['cost'];assert c['model_calls']==d['model_calls']==n+1 and c['image_occurrences']==d['image_occurrences'];assert d['input_tokens']-c['input_tokens']==119*n;tokens+=d['input_tokens']-c['input_tokens'];local+=n
 result=dict(code='experiments/20261213_reader_q35/compare_history.py 2026-12-13',old=str(a.old),new=str(a.new),videos=len(new),global_exact=True,geometry_missingness_exact=True,image_occurrences_calls_exact=True,local_queries=local,tokens_removed=tokens,tokens_per_local_query=119,changed_local_readings=changes,GT_read=False)
 a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('DONE')
if __name__=='__main__':main()
