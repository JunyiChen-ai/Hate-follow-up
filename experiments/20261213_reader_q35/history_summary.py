"""Transcribe all registered history factorial metrics; point gates are not promotion."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/20261213_reader_q35';KEYS=['frame_ROC_AUC','frame_PR_AUC','within_video_macro_ROC_AUC'];DS=['HateMM','HateClipSeg'];SETTINGS=['Vown_Sown','Vnone_Snone','Vnone_Sown','Vown_Snone']
def metric(p,ds):
 r=next(r for r in json.loads(p.read_text())['per_dataset'] if r['dataset']==ds);return [100*r[k] for k in KEYS]
def main():
 root=RUN/'scored_r3';values={};sources={};baseline={ds:metric(ROOT/'runs/20261213_concerns/final'/ds/'results/full/metrics.json',ds) for ds in DS}
 for ds in DS:
  checks=json.loads((root/ds/'reproduction.json').read_text());assert len(checks)==42 and all(checks.values());values[ds]={};sources[ds]={}
  for setting in SETTINGS:
   paths=list((root/ds/setting/'results').glob('q35/*/*/metrics.json'));assert len(paths)==21
   for p in paths:
    name=str(Path(setting)/p.parent.relative_to(root/ds/setting/'results'));values[ds][name]=metric(p,ds);sources[ds][name]=str(p)
 assert values[DS[0]].keys()==values[DS[1]].keys();records={}
 for name in sorted(values[DS[0]]):
  setting,_,mode,readout=name.split('/');d={ds:[x-y for x,y in zip(values[ds][name],baseline[ds])] for ds in DS};whole=all(all(x>=-limit for x,limit in zip(d[ds],[.5,.5,1])) for ds in DS) and any(all(d[ds][i]>=1 for ds in DS) for i in range(3));fusion=None if mode=='key_only' else all(all(values[ds][name][i]>=max(values[ds][f'{setting}/q35/{mode}/{key}'][i] for key in ['no_global','raw_posterior'])-.5 for i in range(2)) for ds in DS);records[name]=dict(metrics={ds:values[ds][name] for ds in DS},delta_pp=d,whole_point_gate=whole,fusion_point_gate=fusion,sources={ds:sources[ds][name] for ds in DS})
 primary='Vnone_Sown/q35/hmm_fixed/no_global';component={control:{ds:[x-y for x,y in zip(values[ds][primary],values[ds][control+'/q35/hmm_fixed/no_global'])] for ds in DS} for control in ['Vown_Sown','Vnone_Snone','Vown_Snone']}
 out=dict(development_selected=True,input_control_not_new_novelty=True,primary=primary,records=records,pass_both=[k for k,r in records.items() if r['whole_point_gate'] and r['fusion_point_gate']],component_delta_pp=component,note='Point gates omit CI, component necessity, strongest same-model baseline and final independent review; not promotion. All four settings shared by both corpora.')
 (root/'summary.json').write_text(json.dumps(out,indent=2));lines=['| history/decoder/readout | HMM ROC/AP/W % | HCS ROC/AP/W % | whole/fusion point gates |','|---|---|---|---|']
 for k,r in records.items():lines.append('| '+k+' | '+' | '.join('/'.join(f'{x:.3f}' for x in r['metrics'][ds]) for ds in DS)+f" | {r['whole_point_gate']}/{r['fusion_point_gate']} |")
 (root/'table.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(primary=records[primary],pass_both=out['pass_both'],component_delta_pp=component),indent=2))
if __name__=='__main__':main()
