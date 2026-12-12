"""Download public model files and project only input metadata; no GPU/labels."""
import json,os,socket
from pathlib import Path
from huggingface_hub import snapshot_download
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'runs/20261213_waveform_only/preflight'
print(socket.gethostname(),flush=True);(out/'stage.pid').write_text(str(os.getpid()))
source=ROOT/'runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl'
rows=[]
for r in map(json.loads,source.open()):
    if r['dataset'] not in ['HateMM','HateClipSeg'] or r.get('error'):continue
    rows.append(dict(dataset=r['dataset'],video_id=r['video_id'],duration=r['duration'],windows=[dict(start=w['start'],end=w['end']) for w in r['extra']['windows']]))
with (out/'input_metadata.jsonl').open('x') as f:
    for r in rows:f.write(json.dumps(r)+'\n')
(out/'stage_config.json').write_text(json.dumps(dict(model='Qwen/Qwen2-Audio-7B-Instruct',source_metadata=str(source),date='2026-12-13',host=socket.gethostname(),cache='project .cache/hf/hub',videos=len(rows)),indent=2))
snapshot_download(repo_id='Qwen/Qwen2-Audio-7B-Instruct',cache_dir=str(ROOT/'.cache/hf/hub'),allow_patterns=['*.json','*.txt','*.model','*.safetensors','*.jinja'])
print('DONE',flush=True)
