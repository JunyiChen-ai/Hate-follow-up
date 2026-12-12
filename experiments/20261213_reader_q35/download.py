"""Acquire official checkpoint files in repository; no model inference or labels."""
import json,os,socket,time
from pathlib import Path
from huggingface_hub import snapshot_download
ROOT=Path(__file__).resolve().parents[2]
def main():
    out=ROOT/'runs/20261213_reader_q35/input_preparation';out.mkdir(parents=True,exist_ok=True);print(socket.gethostname(),flush=True);(out/'run.pid').write_text(str(os.getpid()));start=time.perf_counter();dest=ROOT/'data/assets/Qwen3.5-9B'
    snapshot_download('Qwen/Qwen3.5-9B',local_dir=dest,allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model'],max_workers=4)
    index=json.loads((dest/'model.safetensors.index.json').read_text());files=sorted(set(index['weight_map'].values()));assert all((dest/f).is_file() and (dest/f).stat().st_size>0 for f in files)
    cfg=dict(host=socket.gethostname(),model='Qwen/Qwen3.5-9B',date='2026-12-13',source='https://huggingface.co/Qwen/Qwen3.5-9B',local_path=str(dest.relative_to(ROOT)),weight_files=files,weight_bytes=sum((dest/f).stat().st_size for f in files),seconds=time.perf_counter()-start,code='experiments/20261213_reader_q35/download.py',GT_read=False)
    (out/'config.json').write_text(json.dumps(cfg,indent=2));(dest/'PROVENANCE.md').write_text('# Official Qwen3.5-9B checkpoint\n\nDownloaded2026-12-13 on '+socket.gethostname()+' from https://huggingface.co/Qwen/Qwen3.5-9B using experiments/20261213_reader_q35/download.py. No conversion, fitting or inference; exact file-list/size provenance in runs/20261213_reader_q35/input_preparation/config.json. Scientific model checks require successful strict parsing/loading and actual GPU witness; download success alone is insufficient.\n');print(json.dumps(cfg,indent=2),flush=True);print('DONE',flush=True)
if __name__=='__main__':main()
