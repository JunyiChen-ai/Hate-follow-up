"""Extract four frozen physical-sound text prototypes; CPU only, no videos/ASR/GT."""
import json,os,socket,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=next(p for p in Path(__file__).resolve().parents if (p/"AGENTS.md").exists());sys.path.insert(0,str(ROOT/'third_party/lavad/libs/ImageBind'))
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType
from imagebind import data
data.BPE_PATH=str(ROOT/"third_party/lavad/libs/ImageBind/bpe/bpe_simple_vocab_16e6.txt.gz")
PROMPTS=['A person speaking.','A person singing.','Instrumental music without any voices.','Silence.']
def main():
 out=ROOT/'runs/20261213_vocal_clock/prototypes';out.mkdir(parents=True,exist_ok=False);dest=ROOT/'data/vocal_activity_imagebind';dest.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(out/'run.pid').write_text(str(os.getpid()));torch.set_num_threads(4);torch.manual_seed(0);start=time.perf_counter()
 model=imagebind_model.imagebind_huge(pretrained=False);state=torch.load(ROOT/'data/assets/imagebind/imagebind_huge.pth',map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True);del state;model.eval()
 # Retain only text branch after full strict pretrained-load verification; no other modality forward.
 for name in ['modality_preprocessors','modality_trunks','modality_heads','modality_postprocessors']:
  modules=getattr(model,name)
  for key in list(modules):
   if key!=ModalityType.TEXT:del modules[key]
 tokens=data.load_and_transform_text(PROMPTS,device='cpu')
 with torch.no_grad():x=model({ModalityType.TEXT:tokens})[ModalityType.TEXT].float().numpy()
 assert x.shape==(4,1024) and np.isfinite(x).all();np.save(dest/'text_prototypes.npy',x);np.testing.assert_array_equal(np.load(dest/'text_prototypes.npy'),x)
 cfg=dict(host=socket.gethostname(),date='2026-12-13',model='ImageBind-Huge',weights='data/assets/imagebind/imagebind_huge.pth',code='experiments/20261213_vocal_clock/text_inputs.py',prompts=PROMPTS,device='cpu',dtype='float32',torch=torch.__version__,threads=4,seed=0,GT_read=False,forward_modalities=['text'],token_shape=list(tokens.shape),prototype_norms=np.linalg.norm(x,axis=1).tolist(),seconds=time.perf_counter()-start,new_audio_forwards=0,new_video_forwards=0)
 (out/'config.json').write_text(json.dumps(cfg,indent=2));(dest/'PROVENANCE.md').write_text('# Fixed vocal-availability text prototypes\n\nGenerated2026-12-13 on '+socket.gethostname()+' by experiments/20261213_vocal_clock/text_inputs.py; strict pretrained ImageBind-Huge weights data/assets/imagebind/imagebind_huge.pth, CPUfloat32, four fixed prompts '+json.dumps(PROMPTS)+'. No video, ASR, hate predictions or GT inputs. Text output retains learned model scaling; later cached waveform-only audio is unit-normalized as in repository baseline. Config/timing runs/20261213_vocal_clock/prototypes/config.json. This is an uncalibrated physical-sound preference, not hate inference.\n');print(json.dumps(cfg,indent=2),flush=True);print('DONE',flush=True)
if __name__=='__main__':main()
