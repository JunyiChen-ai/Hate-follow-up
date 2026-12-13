"""Post-acquisition question-intervention audit; no GT, fitting or metrics."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.mllm_judge import VIDEO_QUESTION

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('old',type=Path);ap.add_argument('new',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args();assert not a.out.exists();oldcfg=json.loads((a.old/'config.json').read_text());newcfg=json.loads((a.new/'config.json').read_text());assert oldcfg.get('global_question_name','scope')=='scope' and newcfg['global_question_name']=='moderation' and newcfg['global_question_text']==VIDEO_QUESTION
 for c in [oldcfg,newcfg]:assert c.get('scope_history','own')=='own' and c['cache'] is False and c['thinking'] is False and not c['verify'] and c['dataset']==a.dataset
 def load(p):
  rows=list(map(json.loads,(p/'predictions.jsonl').open()));d={r['video_id']:r for r in rows};assert len(rows)==len(d)==(215 if a.dataset=='HateMM' else 118);assert all(r['dataset']==a.dataset and not r.get('error') for r in rows);assert json.loads((p/'completion.json').read_text())['videos']==len(rows);assert (p/'verification.json').exists();return d
 old,new=load(a.old),load(a.new);assert old.keys()==new.keys();flips={};changed=dict(global_margin=0,z_visual=0,z_speech=0);delta=0;ratios=set();calls=0
 for v in old:
  x,y=old[v],new[v];assert x['duration']==y['duration'];ex,ey=x['extra'],y['extra'];assert ex.get('global_question_name','scope')=='scope' and ey['global_question_name']=='moderation';assert ex.get('scope_history','own')==ey['scope_history']=='own';assert ex['model']==ey['model']=='Qwen/Qwen3.5-9B';assert ex['non_thinking'] and ey['non_thinking'];assert ex['cache_policy']==ey['cache_policy'];key=ex['stance']+'->'+ey['stance'];flips[key]=flips.get(key,0)+1;changed['global_margin']+=ex['z_video']!=ey['z_video']
  for wx,wy in zip(ex['windows'],ey['windows'],strict=True):
   assert all(wx[k]==wy[k] for k in ['i','start','end']);assert (wx.get('z_speech') is None)==(wy.get('z_speech') is None)
   for k in ['z_visual','z_speech']:changed[k]+=wx.get(k)!=wy.get(k)
  cx,cy=ex['cost'],ey['cost'];assert cx['model_calls']==cy['model_calls'] and cx['image_occurrences']==cy['image_occurrences'];assert cx['verification_calls']==cy['verification_calls']==0;d=cx['input_tokens']-cy['input_tokens'];delta+=d;calls+=cx['model_calls'];ratios.add(d/cx['model_calls'])
 out=dict(dataset=a.dataset,old=str(a.old),new=str(a.new),videos=len(new),global_question='moderation versus scope, own-answer histories retained',geometry_missingness_images_calls_exact=True,changed=changed,stance_transitions=flips,total_input_tokens_removed=delta,observed_token_difference_per_call=sorted(ratios),calls=calls,token_difference_is_diagnostic_not_acceptance_threshold=True,GT_read=False,code='experiments/20261213_reader_q35/compare_moderation.py 2026-12-13');a.out.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2));print('DONE')
if __name__=='__main__':main()
