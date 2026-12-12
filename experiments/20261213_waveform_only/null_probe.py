"""One unlabeled synthetic silence probe; does not change registered scoring."""
import json,os,socket,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration
from read_audio import MODEL,SYSTEM_MESSAGE,PROMPT,token_ids
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(out/'run.pid').write_text(str(os.getpid()));assert 'SLURM_JOB_ID' in os.environ
torch.manual_seed(0);torch.cuda.manual_seed_all(0)
p=AutoProcessor.from_pretrained(MODEL,local_files_only=True);m=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval();head=m.get_output_embeddings();capture={}
def hook(_m,args):capture['last']=args[0][:,-1,:].detach()
handle=head.register_forward_pre_hook(hook)
messages=[dict(role='system',content=SYSTEM_MESSAGE),dict(role='user',content=[dict(type='audio',audio_url='local-waveform'),dict(type='text',text=PROMPT)])];rendered=p.apply_chat_template(messages,add_generation_prompt=True,tokenize=False);inp=p(text=rendered,audio=[np.zeros(128000,dtype=np.float32)],sampling_rate=16000,return_tensors='pt',padding=True);assert 'input_features' in inp and not any('pixel' in k or 'image' in k for k in inp);inp={k:(v.to('cuda',dtype=torch.bfloat16) if v.is_floating_point() else v.to('cuda')) for k,v in inp.items()};yes,no=token_ids(p.tokenizer,True),token_ids(p.tokenizer,False);ids=yes+no
with torch.inference_mode():
 torch.cuda.synchronize();start=time.perf_counter();m(**inp,use_cache=False);h=capture.pop('last').float();b=head.bias[ids].float() if head.bias is not None else None;logits=F.linear(h,head.weight[ids].float(),b)[0];z=float((torch.logsumexp(logits[:len(yes)],0)-torch.logsumexp(logits[len(yes):],0)).item());torch.cuda.synchronize();seconds=time.perf_counter()-start
assert np.isfinite(z);handle.remove();(out/'result.json').write_text(json.dumps(dict(host=socket.gethostname(),model=MODEL,input='128000 zeros float32, 16000Hz, 8s; synthetic diagnostic only',same_prompt_as_reader=True,z_audio=z,seconds=seconds,model_calls=1,torch=torch.__version__,slurm_job=os.environ['SLURM_JOB_ID'],status='no GT, not a calibration fit, registered main scores unchanged'),indent=2));print('DONE',flush=True)
