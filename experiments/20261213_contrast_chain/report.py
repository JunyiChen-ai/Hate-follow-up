"""Transcribe canonical results of known smoothing controls; no metric implementation."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
KEYS=['frame_ROC_AUC','frame_PR_AUC','within_video_macro_ROC_AUC']

def metric(p,ds):
 r=next(r for r in json.loads(p.read_text())['per_dataset'] if r['dataset']==ds);return [100*r[k] for k in KEYS]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=ROOT/'runs/20261213_contrast_chain/r1');args=ap.parse_args();datasets=['HateMM','HateClipSeg'];base={ds:metric(ROOT/'runs/20261213_concerns/final'/ds/'results/full/metrics.json',ds) for ds in datasets};values={};paths={}
 for ds in datasets:
  values[ds]={};paths[ds]={}
  for p in (args.root/ds/'results').glob('original/*/*/metrics.json'):
   k=str(p.parent.relative_to(args.root/ds/'results'));values[ds][k]=metric(p,ds);paths[ds][k]=str(p)
  assert len(values[ds])==39;assert json.loads((args.root/ds/'results/reproduction.json').read_text())['all_exact']
 assert values[datasets[0]].keys()==values[datasets[1]].keys();records={}
 for k in sorted(values[datasets[0]]):
  _,mode,readout=k.split('/');delta={ds:[x-y for x,y in zip(values[ds][k],base[ds])] for ds in datasets};whole=all(all(d>=-tol for d,tol in zip(delta[ds],[.5,.5,1])) for ds in datasets) and any(all(delta[ds][i]>=1 for ds in datasets) for i in range(3));fusion=None
  if mode!='key_only':fusion=all(all(values[ds][k][i]>=max(values[ds][f'original/{mode}/{r}'][i] for r in ['no_global','raw_posterior'])-.5 for i in range(2)) for ds in datasets)
  records[k]=dict(metrics={ds:values[ds][k] for ds in datasets},delta_pp=delta,whole_point_gate=whole,fusion_point_gate=fusion,paths={ds:paths[ds][k] for ds in datasets})
 out=dict(known_control=True,novelty_proposal='STOP: pure smoothing',development_selected=True,baseline=base,primary='original/contrast/no_global',records=records,pass_both=[k for k,r in records.items() if r['whole_point_gate'] and r['fusion_point_gate']],cost={ds:json.loads((args.root/ds/'results/cost.json').read_text()) for ds in datasets},note='Not a novel method/promotion. Adaptation requires all registered matched necessity controls; any final system still needs original user gates and independent review.')
 (args.root/'summary.json').write_text(json.dumps(out,indent=2));lines=['| known control | HateMM ROC/AP/W % | HateClipSeg ROC/AP/W % | whole/fusion point gates |','|---|---|---|---|']
 for k,r in records.items():lines.append('| '+k+' | '+' | '.join('/'.join(f'{x:.3f}' for x in r['metrics'][ds]) for ds in datasets)+f" | {r['whole_point_gate']}/{r['fusion_point_gate']} |")
 (args.root/'table.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(primary=records[out['primary']],pass_both=out['pass_both']),indent=2))
if __name__=='__main__':main()
