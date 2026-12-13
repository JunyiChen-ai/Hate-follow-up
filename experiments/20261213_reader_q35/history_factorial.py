"""Execute the registered history factorial using unchanged same-experiment CLIs."""
import argparse,json,os,socket,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
SETTINGS=['Vown_Sown','Vnone_Snone','Vnone_Sown','Vown_Snone']
KEYS=['frame_ROC_AUC','frame_PR_AUC','within_video_macro_ROC_AUC']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['HateMM','HateClipSeg']);a=ap.parse_args();ds=a.dataset;root=ROOT/'runs/20261213_reader_q35';out=root/'scored_r3'/ds;out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(out/'run.pid').write_text(str(os.getpid()));source=root/'r3_sources'/ds;timings={}
 cfg=dict(dataset=ds,settings=SETTINGS,source=str(source),code='experiments/20261213_reader_q35/{assemble_history,history_factorial,score}.py 2026-12-13',main='Vnone_Sown/q35/hmm_fixed/no_global',development_selected=True);(out/'config.json').write_text(json.dumps(cfg,indent=2))
 subprocess.run([sys.executable,str(HERE/'assemble_history.py'),ds,str(source)],check=True)
 for setting in SETTINGS:
  start=time.perf_counter();subprocess.run([sys.executable,str(HERE/'score.py'),ds,str(source/setting),str(out/setting/'results')],check=True);timings[setting]=time.perf_counter()-start
 checks={}
 for setting,old in [('Vown_Sown','scored'),('Vnone_Snone','scored_r2')]:
  paths=list((out/setting/'results').glob('q35/*/*/metrics.json'));assert len(paths)==21
  for p in paths:
   relative=p.relative_to(out/setting/'results');ref=root/old/ds/'results'/relative;x=next(r for r in json.loads(p.read_text())['per_dataset'] if r['dataset']==ds);y=next(r for r in json.loads(ref.read_text())['per_dataset'] if r['dataset']==ds);key=str(Path(setting)/relative);checks[key]=all(x[k]==y[k] for k in KEYS);assert checks[key],key
 (out/'reproduction.json').write_text(json.dumps(checks,indent=2));(out/'timing.json').write_text(json.dumps(dict(score_and_canonical_eval_seconds=timings,new_model_calls=0,new_GPU_seconds=0),indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
