"""Explicit nonthinking Q35 adapter for existing same-directory baseline protocols."""
import copy
import inspect
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
import torch
from src.mllm_judge import Judge as OriginalJudge, FAMILY_IMAGE_KW, MAX_PIXELS
from vllm_common import Engine as OriginalEngine
ROOT=Path(__file__).resolve().parents[2]
MODEL='Qwen/Qwen3.5-9B'
INSTANCES=[]

class ProcessorProxy:
    def __init__(self,p):self.p=p
    def __getattr__(self,k):return getattr(self.p,k)
    def __call__(self,*a,**kw):return self.p(*a,**kw)
    def apply_chat_template(self,*a,**kw):
        assert kw.get('enable_thinking',False) is False
        kw['enable_thinking']=False
        return self.p.apply_chat_template(*a,**kw)

class Q35Judge(OriginalJudge):
    def __init__(self,model_id=MODEL):
        assert str(model_id) in (MODEL,str(ROOT/'data/assets/Qwen3.5-9B'))
        from transformers import AutoModelForImageTextToText,AutoProcessor
        start=time.perf_counter();path=ROOT/'data/assets/Qwen3.5-9B'
        self.model_id=MODEL;self.processor=ProcessorProxy(AutoProcessor.from_pretrained(path));self.tok=self.processor.tokenizer
        self.model,self.loading_info=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa',output_loading_info=True)
        assert not any(self.loading_info.get(k) for k in ['missing_keys','mismatched_keys','error_msgs'])
        assert all(k.startswith('mtp.') for k in self.loading_info.get('unexpected_keys',[]))
        self.model.eval();self.model.requires_grad_(False);self.device=self.model.device;self.dtype=torch.bfloat16
        self.family=self.model.config.model_type;assert self.family=='qwen3_5'
        self.img_kw=copy.deepcopy(FAMILY_IMAGE_KW['qwen3_vl']);self.image_token_id=self.model.config.image_token_id
        self.list_content=False;self.forward_params=set(inspect.signature(self.model.model.forward).parameters)
        self.softcap=None;self.same_turn=False;self.loose_stance_seam=False
        self.yes_ids=self.label_ids('Yes');self.no_ids=self.label_ids('No');self.eos_ids={self.tok.eos_token_id}
        self.cost=dict(model=MODEL,weight_path=str(path),model_load_seconds=time.perf_counter()-start,forward_calls=0,generation_requests=0,generation_seconds=0,input_tokens=0,generated_tokens=0,image_occurrences=0)
        self.model.model.register_forward_pre_hook(self.count_forward)
        INSTANCES.append(self)
    def count_forward(self,*unused):self.cost['forward_calls']+=1
    def render(self,msgs,add_generation_prompt):return self.processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=add_generation_prompt)
    def model_inputs(self,enc):
        self.model.model.rope_deltas=None
        return OriginalJudge.model_inputs(self,enc)
    def encode(self,text,images):
        enc=OriginalJudge.encode(self,text,images)
        self.cost['input_tokens']+=int(enc['input_ids'].numel());self.cost['image_occurrences']+=len(images)
        if 'image_grid_thw' in enc:
            grid=enc['image_grid_thw'];merge=self.processor.image_processor.merge_size
            patch=self.processor.image_processor.patch_size
            assert all(int(g[1]*g[2])*patch**2<=MAX_PIXELS for g in grid)
            assert int((enc['input_ids']==self.image_token_id).sum())==sum(int(torch.prod(g))//merge**2 for g in grid)
            assert len(grid)==len(images)
        proof=os.environ.get('Q35_BASELINE_PROOF')
        if proof:
            folder=Path(proof);folder.mkdir(parents=True,exist_ok=True);ordinal=len(list(folder.glob('call_*.json')));stem=f'call_{ordinal:06d}'
            files=[]
            for i,im in enumerate(images):
                p=folder/f'{stem}_image_{i:02d}.png';assert not p.exists();im.save(p);files.append(str(p))
            record=dict(model=MODEL,rendered_text=text,input_ids=enc['input_ids'].tolist(),image_grid_thw=enc['image_grid_thw'].tolist() if 'image_grid_thw' in enc else [],files=files)
            (folder/f'{stem}.json').write_text(json.dumps(record))
        return enc

class Engine(OriginalEngine):
    def __init__(self,model=MODEL,max_model_len=16384,max_images=20,text_only=False,log=print,gpu_mem=0.90):
        assert model==MODEL and not text_only
        self.model=MODEL;self.text_only=False;self.max_model_len=max_model_len;self.max_images=max_images
        self.j=Q35Judge(model);self.processor=self.j.processor;self.tokenizer=self.j.tok
        log('Q35 Transformers serial greedy generation; nonthinking; no cross-request cache reuse')
    @torch.inference_mode()
    def generate(self,reqs,max_tokens,logprobs=None):
        assert logprobs is None,'These baseline protocols do not consume generation logprobs'
        outputs=[]
        for req in reqs:
            media=req.get('multi_modal_data',{});assert not (set(media)-{'image'})
            images=media.get('image',[]);assert len(images)<=self.max_images
            enc=self.j.encode(req['prompt'],images);n=int(enc['input_ids'].shape[1]);assert n+max_tokens<=self.max_model_len,(n,max_tokens,self.max_model_len)
            kw=self.j.model_inputs(enc);torch.cuda.synchronize();start=time.perf_counter()
            result=self.j.model.generate(**kw,do_sample=False,num_beams=1,max_new_tokens=max_tokens,use_cache=True,return_dict_in_generate=True)
            torch.cuda.synchronize();self.j.cost['generation_seconds']+=time.perf_counter()-start
            token_ids=result.sequences[0,n:].tolist();self.j.cost['generation_requests']+=1;self.j.cost['generated_tokens']+=len(token_ids)
            text=self.tokenizer.decode(token_ids,skip_special_tokens=True)
            eos=self.j.model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos or [])
            finish='stop' if token_ids and token_ids[-1] in eos else ('length' if len(token_ids)==max_tokens else 'stop')
            outputs.append(SimpleNamespace(text=text,finish_reason=finish,token_ids=token_ids,logprobs=None))
            del result
        return outputs

def costs():
    rows=[]
    for j in INSTANCES:
        row=dict(j.cost,peak_gib=torch.cuda.max_memory_allocated()/2**30,loading_info=j.loading_info)
        assert all(math.isfinite(v) for v in row.values() if isinstance(v,float));rows.append(row)
    return rows
