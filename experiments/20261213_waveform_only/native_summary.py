"""Transcribe every canonical native-likelihood metric and fixed point gates."""
import json
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/"AGENTS.md").exists());BASE=ROOT/'runs/20261213_waveform_only/scored_r3';DS=['HateMM','HateClipSeg'];NAMES=['frame_ROC_AUC','frame_PR_AUC','within_video_macro_ROC_AUC']
def metric(p,ds):
    row,=[r for r in json.loads(p.read_text())['per_dataset'] if r['dataset']==ds]
    return [100*row[k] for k in NAMES]
def main():
    baseline={ds:metric(ROOT/'runs/20261213_concerns/final'/ds/'results/full/metrics.json',ds) for ds in DS};allrows={};sources={}
    for ds in DS:
        allrows[ds]={};sources[ds]={}
        for p in (BASE/ds/'results').glob('*/*/metrics.json'):
            k=str(p.parent.relative_to(BASE/ds/'results'));allrows[ds][k]=metric(p,ds);sources[ds][k]=str(p)
        assert len(allrows[ds])==54
    assert allrows[DS[0]].keys()==allrows[DS[1]].keys();records={}
    for key in sorted(allrows[DS[0]]):
        mode,readout=key.split('/');values={ds:allrows[ds][key] for ds in DS};delta={ds:[a-b for a,b in zip(values[ds],baseline[ds])] for ds in DS};whole=all(all(x>=-t for x,t in zip(delta[ds],[.5,.5,1])) for ds in DS) and any(all(delta[ds][m]>=1 for ds in DS) for m in range(3));fusion=all(all(values[ds][m]>=max(allrows[ds][mode+'/'+r][m] for r in ['raw_posterior','native_window'])-.5 for m in range(2)) for ds in DS)
        records[key]=dict(metrics=values,delta_pp=delta,whole_point_gate=whole,fusion_point_gate=fusion,paths={ds:sources[ds][key] for ds in DS})
    result=dict(development_selected=True,baseline=baseline,records=records,pass_both=[k for k,r in records.items() if r['whole_point_gate'] and r['fusion_point_gate']],note='Point gates, not promotion; paired CIs, component necessity, final independent review still required.')
    (BASE/'summary.json').write_text(json.dumps(result,indent=2));lines=['| arm/readout | HateMM ROC/AP/W % | HCS ROC/AP/W % | whole/fusion |','|---|---|---|---|']
    for k,r in records.items():lines.append('| '+k+' | '+' | '.join('/'.join(f'{v:.3f}' for v in r['metrics'][ds]) for ds in DS)+f" | {r['whole_point_gate']}/{r['fusion_point_gate']} |")
    (BASE/'table.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(main=records['separate_k1/consistent_raw_OR'],pass_both=result['pass_both']),indent=2))
if __name__=='__main__':main()
