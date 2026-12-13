"""No-GT complete acquisition checks, including preserved native channels and costs."""
import argparse,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
NATIVE=ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('source',type=Path);a=ap.parse_args();cfg=json.loads((a.source/'config.json').read_text());nc=json.loads((NATIVE/'config.json').read_text())
 assert cfg['dataset']==a.dataset and cfg['model']==nc['model']=='Qwen/Qwen3-VL-8B-Instruct' and cfg['scope_question']==nc['scope_question'];assert cfg['GT_read'] is False and cfg['verify'] is False and cfg['limit']==0
 native={r['video_id']:r for r in map(json.loads,(NATIVE/'predictions.jsonl').open()) if r['dataset']==a.dataset and not r.get('error')};manifest=Path(cfg['manifest']);manifest=manifest if manifest.is_absolute() else ROOT/manifest
 projected={r['video_id']:r for r in map(json.loads,manifest.open()) if r['dataset']==a.dataset};rows=list(map(json.loads,(a.source/'predictions.jsonl').open()));new={r['video_id']:r for r in rows};assert len(new)==len(rows)==len(native)==(215 if a.dataset=='HateMM' else 118) and new.keys()==native.keys()==projected.keys()
 completion=json.loads((a.source/'completion.json').read_text());assert completion['videos']==len(rows)
 for k in ['model_load_seconds','process_seconds']:assert math.isfinite(completion[k]) and completion[k]>=0
 assert completion['process_seconds']>=completion['model_load_seconds']
 counts=dict(videos=len(rows),visual_windows=0,available_replacements=0,fallback_observed=0,fallback_empty=0,total_observed_speech=0,changed_speech_values=0)
 cost={k:0. for k in ['prefix_seconds','speech_seconds','verification_seconds','collection_model_calls','new_speech_calls','verification_calls','production_method_calls','cached_visual_reads','cached_fallback_speech_reads']};peak=0
 for vid,r in new.items():
  old=native[vid];source=projected[vid];assert r['dataset']==a.dataset and not r.get('error') and r['duration']==old['duration']==source['duration'];e=r['extra'];oe=old['extra'];assert e['model']==cfg['model']
  for k in ['z_video','stance','prefix_tokens','stance_cache_tokens']:assert e[k]==oe[k],(vid,k)
  assert e['source_asr_record']==source['source_record'] and not e['verification'];wins=e['windows'];ow=oe['windows'];sw=source['windows'];assert len(wins)==len(ow)==len(sw);available=fallback=observed=0
  for w,b,s in zip(wins,ow,sw,strict=True):
   for k in ['i','start','end']:assert w[k]==b[k]==s[k]
   assert w['z_visual']==b['z_visual'] and math.isfinite(w['z_visual'])
   if s['available']:
    assert isinstance(s['text'],str) and s['text'].strip() and w.get('z_speech') is not None;available+=1
   else:
    assert w.get('z_speech')==b.get('z_speech');fallback+=w.get('z_speech') is not None;counts['fallback_empty']+=w.get('z_speech') is None
   speech=w.get('z_speech');observed+=speech is not None;assert speech is None or math.isfinite(speech);assert w['z']==max(w['z_visual'],speech) if speech is not None else w['z']==w['z_visual'];counts['changed_speech_values']+=speech!=b.get('z_speech')
  c=e['cost'];assert r['calls']==c['collection_model_calls']==3+available;assert c['new_speech_calls']==available and c['verification_calls']==0 and c['verification_seconds']==0;assert c['production_method_calls']==3+len(wins)+observed and c['cached_visual_reads']==len(wins) and c['cached_fallback_speech_reads']==fallback
  assert len(r['score_curve'])==math.ceil(r['duration']*4) and np.isfinite(r['score_curve']).all()
  for k in cost:assert math.isfinite(c[k]) and c[k]>=0;cost[k]+=c[k]
  assert math.isfinite(c['peak_gib']) and c['peak_gib']>=0;peak=max(peak,c['peak_gib']);counts['visual_windows']+=len(wins);counts['available_replacements']+=available;counts['fallback_observed']+=fallback;counts['total_observed_speech']+=observed
 expected={'HateMM':(3768,3439,209,120,3648),'HateClipSeg':(3591,3141,322,128,3463)}[a.dataset];assert tuple(counts[k] for k in ['visual_windows','available_replacements','fallback_observed','fallback_empty','total_observed_speech'])==expected
 out=dict(dataset=a.dataset,source=str(a.source),native_source=str(NATIVE),projected_source=str(manifest),counts=counts,cost=cost,peak_gib=peak,completion=completion,GT_read=False,native_V_G_prefix_fallback_exact=True,code='experiments/20261213_local_asr_onebest/verify_full.py 2026-12-13');(a.source/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2));print('DONE')
if __name__=='__main__':main()
