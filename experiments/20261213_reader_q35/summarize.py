"""Transcribe canonical metrics and registered point gates; no evaluation reimplementation."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
METRICS=['frame_ROC_AUC','frame_PR_AUC','within_video_macro_ROC_AUC']

def metric(path,ds):
 rows=json.loads(path.read_text())['per_dataset'];r,=[r for r in rows if r['dataset']==ds];return [100*r[k] for k in METRICS]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=ROOT/'runs/20261213_reader_q35/scored');ap.add_argument('--view',default='q35',choices=['q35','reader']);args=ap.parse_args();allrows={};paths={};datasets=['HateMM','HateClipSeg']
 baseline={ds:metric(ROOT/'runs/20261213_concerns/final'/ds/'results/full/metrics.json',ds) for ds in datasets}
 for ds in datasets:
  allrows[ds]={};paths[ds]={}
  for p in (args.root/ds/'results').glob('*/*/*/metrics.json'):
   key=str(p.parent.relative_to(args.root/ds/'results'));allrows[ds][key]=metric(p,ds);paths[ds][key]=str(p)
  assert len(allrows[ds])==21 and all(k.split('/')[0]==args.view for k in allrows[ds])
 assert allrows[datasets[0]].keys()==allrows[datasets[1]].keys();records={}
 for key in sorted(allrows[datasets[0]]):
  view,decoder,readout=key.split('/');vals={ds:allrows[ds][key] for ds in datasets};delta={ds:[x-y for x,y in zip(vals[ds],baseline[ds])] for ds in datasets};whole=all(all(x>=-t for x,t in zip(delta[ds],[.5,.5,1])) for ds in datasets) and any(all(delta[ds][m]>=1 for ds in datasets) for m in range(3));fusion=None
  if decoder!='key_only':
   fusion=all(all(vals[ds][m]>=max(allrows[ds][f'{view}/{decoder}/{r}'][m] for r in ['no_global','raw_posterior'])-.5 for m in range(2)) for ds in datasets)
  records[key]=dict(metrics=vals,delta_pp=delta,whole_point_gate=whole,fusion_point_gate=fusion,paths={ds:paths[ds][key] for ds in datasets})
 result=dict(development_selected=True,baseline=baseline,main_candidate=f'{args.view}/hmm_fixed/no_global',records=records,pass_both=[k for k,r in records.items() if r['whole_point_gate'] and r['fusion_point_gate']],note='Point gates only; not promotion. CIs/paired simple/key/component controls and latest baselines required.')
 (args.root/'summary.json').write_text(json.dumps(result,indent=2));lines=['| view / decoder / readout | HateMM ROC/AP/W % | HateClipSeg ROC/AP/W % | whole/fusion point gates |','|---|---|---|---|']
 for k,r in records.items():lines.append('| '+k+' | '+' | '.join('/'.join(f'{x:.3f}' for x in r['metrics'][ds]) for ds in datasets)+f" | {r['whole_point_gate']}/{r['fusion_point_gate']} |")
 (args.root/'table.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(main=result['records'][result['main_candidate']],pass_both=result['pass_both']),indent=2))
if __name__=='__main__':main()
