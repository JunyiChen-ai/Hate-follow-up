"""Real processor and mocked runtime contract checks; no GPU/GT/performance claims."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from PIL import Image
from transformers import AutoConfig,AutoProcessor
from q35_runtime import Q35Judge,ProcessorProxy,Engine
from src.mllm_judge import FAMILY_IMAGE_KW

def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 j=Q35Judge.__new__(Q35Judge);j.processor=ProcessorProxy(AutoProcessor.from_pretrained(ROOT/'data/assets/Qwen3.5-9B'));j.tok=j.processor.tokenizer;j.family='qwen3_5';j.img_kw=FAMILY_IMAGE_KW['qwen3_vl'];j.image_token_id=AutoConfig.from_pretrained(ROOT/'data/assets/Qwen3.5-9B').image_token_id;j.cost=dict(input_tokens=0,image_occurrences=0,generation_requests=0,generation_seconds=0,generated_tokens=0)
 image=Image.new('RGB',(56,56),(30,80,120));messages=[dict(role='user',content=[dict(type='image'),dict(type='text',text='Is this video clip hateful? Answer "Yes" or "No".')])];prompt=j.render(messages,True)
 assert '<think>\n\n</think>' in prompt
 enc=j.encode(prompt,[image]);assert len(enc['image_grid_thw'])==1
 j.device=torch.device('cpu');j.dtype=torch.bfloat16;j.forward_params=set(enc);j.model=SimpleNamespace(model=SimpleNamespace(rope_deltas=torch.tensor([7])))
 kw=j.model_inputs(enc);assert j.model.model.rope_deltas is None and torch.equal(kw['input_ids'],enc['input_ids'])
 eos=j.tok.eos_token_id;calls=[]
 def generate(**kwargs):
  assert j.model.model.rope_deltas is None and kwargs['use_cache'] and not kwargs['do_sample'] and kwargs['num_beams']==1
  calls.append(kwargs['input_ids'].clone());j.model.model.rope_deltas=torch.tensor([11]);ids=kwargs['input_ids'];suffix=torch.tensor([[j.tok.encode('Yes',add_special_tokens=False)[0],eos]])
  return SimpleNamespace(sequences=torch.cat([ids,suffix],dim=1))
 j.model.generate=generate;j.model.generation_config=SimpleNamespace(eos_token_id=eos)
 eng=Engine.__new__(Engine);eng.j=j;eng.processor=j.processor;eng.tokenizer=j.tok;eng.max_model_len=8192;eng.max_images=8;eng.text_only=False
 old_sync=torch.cuda.synchronize;torch.cuda.synchronize=lambda:None
 try:out=eng.generate([dict(prompt=prompt,multi_modal_data={'image':[image]})]*2,8)
 finally:torch.cuda.synchronize=old_sync
 assert len(calls)==2 and torch.equal(calls[0],calls[1]);assert out[0].token_ids==out[1].token_ids and all(x.finish_reason=='stop' for x in out);assert j.cost['generation_requests']==2 and j.cost['image_occurrences']==3
 rejected=False
 try:j.processor.apply_chat_template(messages,tokenize=False,enable_thinking=True)
 except AssertionError:rejected=True
 assert rejected
 result=dict(actual_processor=True,real_model_forward=False,GPU_used=False,GT_read=False,nonthinking_template=True,image_tokens_exact=True,complete_input_reset=True,two_mocked_generation_requests=True,output_suffix_and_finish_checked=True,cost=j.cost)
 (a.out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('DONE')
if __name__=='__main__':main()
