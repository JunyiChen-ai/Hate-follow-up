"""Report every preregistered duration, including worst cases and gate flips."""
import argparse,json
from pathlib import Path
from duration_sensitivity import SECONDS,READOUTS
from summarize import metric,ROOT

def main():
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);a=ap.parse_args();datasets=['HateMM','HateClipSeg'];modes=[f'seconds_{s}' for s in SECONDS]+['video_length'];baseline={ds:metric(ROOT/'runs/20261213_concerns/final'/ds/'results/full/metrics.json',ds) for ds in datasets};records={};values={};paths={}
 has_fit=[(a.root/ds/'results/learned_q').is_dir() for ds in datasets];assert len(set(has_fit))==1
 if has_fit[0]:modes.append('learned_q')
 for ds in datasets:
  base=a.root/ds/'results';assert len(list(base.glob('*/*/metrics.json')))==3*len(modes);values[ds]={};paths[ds]={}
  for mode in modes:
   for readout in READOUTS:
    key=mode+'/'+readout;p=base/key/'metrics.json';values[ds][key]=metric(p,ds);paths[ds][key]=str(p)
 for mode in modes:
  for readout in READOUTS:
   key=mode+'/'+readout;val={ds:values[ds][key] for ds in datasets};delta={ds:[x-y for x,y in zip(val[ds],baseline[ds])] for ds in datasets}
   whole=all(all(x>=-t for x,t in zip(delta[ds],[.5,.5,1])) for ds in datasets) and any(all(delta[ds][m]>=1 for ds in datasets) for m in range(3))
   fusion=all(all(val[ds][m]>=max(values[ds][mode+'/'+r][m] for r in ['no_global','raw_posterior'])-.5 for m in range(2)) for ds in datasets)
   records[key]=dict(metrics=val,delta_pp=delta,whole_point_gate=whole,fusion_point_gate=fusion,passes_both_point_gates=whole and fusion,paths={ds:paths[ds][key] for ds in datasets})
 ranges={ds:{r:{'min':[min(values[ds][f'seconds_{s}/{r}'][m] for s in SECONDS) for m in range(3)],'max':[max(values[ds][f'seconds_{s}/{r}'][m] for s in SECONDS) for m in range(3)]} for r in READOUTS} for ds in datasets}
 pass_seconds={r:[s for s in SECONDS if records[f'seconds_{s}/{r}']['passes_both_point_gates']] for r in READOUTS}
 result=dict(development_selected=True,main_unchanged='seconds_80/no_global',baseline=baseline,records=records,fixed_duration_metric_ranges_percent=ranges,passing_fixed_seconds=pass_seconds,gate_flips={r:0<len(s)<len(SECONDS) for r,s in pass_seconds.items()},only_80_passes={r:s==[80] for r,s in pass_seconds.items()},note='Point sensitivity only. No selection/promotion; final CIs, components, latest baseline gates still apply.')
 (a.root/'summary.json').write_text(json.dumps(result,indent=2));lines=['| duration / readout | HateMM ROC/AP/W % | HCS ROC/AP/W % | whole / fusion |','|---|---|---|---|']
 for key,r in records.items():lines.append('| '+key+' | '+' | '.join('/'.join(f'{x:.3f}' for x in r['metrics'][ds]) for ds in datasets)+f" | {r['whole_point_gate']} / {r['fusion_point_gate']} |")
 (a.root/'table.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:result[k] for k in ['fixed_duration_metric_ranges_percent','passing_fixed_seconds','gate_flips','only_80_passes']},indent=2))
if __name__=='__main__':main()
