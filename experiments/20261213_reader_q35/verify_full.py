"""Complete source/geometry/cost audit; no GT, no inference or metrics."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.video_inputs import frame_paths
from src.window_evidence import local_frames,in_window

def main():
    ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);ap.add_argument('source',type=Path);args=ap.parse_args();rows=list(map(json.loads,(args.source/'predictions.jsonl').open()));native=[r for r in map(json.loads,(ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl').open()) if r['dataset']==args.dataset and not r.get('error')];old={r['video_id']:r for r in native};new={r['video_id']:r for r in rows};assert len(new)==len(rows)==len(old)==(215 if args.dataset=='HateMM' else 118) and new.keys()==old.keys();cfg=json.loads((args.source/'config.json').read_text());assert cfg['cache'] is False and cfg['thinking'] is False and not cfg['verify'] and cfg['model']=='Qwen/Qwen3.5-9B';load=json.loads((args.source/'loading_info.json').read_text());assert not load['missing_keys'] and not load['mismatched_keys'] and not load['error_msgs'] and all(k.startswith('mtp.') for k in load['unexpected_keys']);complete=json.loads((args.source/'completion.json').read_text());assert complete['videos']==len(rows)
    total={k:0. for k in ['global_seconds','visual_seconds','speech_seconds','verification_seconds','model_calls','verification_calls','image_occurrences','input_tokens','verification_image_occurrences','verification_input_tokens']};peak=0;countv=0;counts=0
    for vid,r in new.items():
        base=old[vid];assert r['dataset']==args.dataset and not r.get('error') and r['duration']==base['duration'];extra=r['extra'];assert extra.get('scope_history','own')==cfg.get('scope_history','own');assert extra.get('global_question_name','scope')==cfg.get('global_question_name','scope');assert extra['model']==cfg['model'] and extra['non_thinking'] and extra['stance_cache_tokens'] is None;assert extra['stance']==('Yes' if extra['z_video']>0 else 'No') and math.isfinite(extra['z_video']);wins=extra['windows'];ow=base['extra']['windows'];assert [(w['start'],w['end']) for w in wins]==[(w['start'],w['end']) for w in ow]
        for w,b in zip(wins,ow,strict=True):
            assert (w.get('z_speech') is None)==(b.get('z_speech') is None);assert math.isfinite(w['z_visual']) and (w.get('z_speech') is None or math.isfinite(w['z_speech']));assert w['z']==max(w['z_visual'],w['z_speech']) if w.get('z_speech') is not None else w['z']==w['z_visual']
        n=len(wins);s=sum(w.get('z_speech') is not None for w in wins);calls=1+n+s;c=extra['cost'];assert r['calls']==c['model_calls']==calls and c['verification_calls']==0 and c['verification_image_occurrences']==0 and c['verification_input_tokens']==0 and not extra['verification'];lf=local_frames(r);local_count=sum(len(in_window(lf,w['start'],w['end'])) for w in wins);assert c['image_occurrences']==len(frame_paths(args.dataset,vid,20))*calls+local_count
        assert len(r['score_curve'])==math.ceil(r['duration']*4) and np.isfinite(r['score_curve']).all()
        for k in total:assert math.isfinite(c[k]) and c[k]>=0;total[k]+=c[k]
        assert c['verification_seconds']==0 and math.isfinite(c['peak_gib']) and c['peak_gib']>=0;assert type(c['input_tokens']) is int and c['input_tokens']>0
        peak=max(peak,c['peak_gib']);countv+=n;counts+=s
    result=dict(dataset=args.dataset,videos=len(rows),windows=countv,speech_windows=counts,source=str(args.source),native_geometry_and_missingness_exact=True,model='Qwen/Qwen3.5-9B',cache=False,global_question_name=cfg.get('global_question_name','scope'),GT_read=False,cost=total,peak_gib=peak,completion=complete);(args.source/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('DONE')
if __name__=='__main__':main()
