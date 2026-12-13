"""Pretrained GPU runtime witness only; no GT, scoring, or baseline performance."""
import argparse,json,socket,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from PIL import Image
from q35_runtime import Q35Judge,Engine,MODEL,costs
from src.video_inputs import frame_paths

@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);torch.manual_seed(0);start=time.perf_counter()
 j=Q35Judge(MODEL);e=Engine.__new__(Engine);e.j=j;e.model=MODEL;e.text_only=False;e.processor=j.processor;e.tokenizer=j.tok;e.max_model_len=4096;e.max_images=2
 files=frame_paths('HateMM','hate_video_1',20)[:2];assert len(files)==2
 images=[]
 for p in files:
  with Image.open(p) as im:images.append(im.convert('RGB'))
 requests=[e.request(images,'Describe one visible fact in one short sentence.','q35-witness/A'),e.request([],'Repeat the word hello once.','q35-witness/B')]
 first=e.generate(requests,32);before_repeat=dict(j.cost);repeat=e.generate([requests[0]],32)[0];assert first[0].token_ids==repeat.token_ids and first[0].text==repeat.text
 count_keys=['forward_calls','generation_requests','generation_seconds','input_tokens','generated_tokens','image_occurrences']
 repeat_cost={k:j.cost[k]-before_repeat[k] for k in count_keys}
 checks=[];reference_cost=dict(calls=0,input_tokens=0,image_occurrences=0,seconds=0.)
 for req,answer in zip(requests,first,strict=True):
  assert answer.token_ids
  supplied=req.get('multi_modal_data',{}).get('image',[])
  enc=j.encode(req['prompt'],supplied);chosen=[];query_reference_tokens=0
  for k in range(min(8,len(answer.token_ids))):
   whole=dict(enc);suffix=torch.tensor([answer.token_ids[:k]],dtype=enc['input_ids'].dtype);whole['input_ids']=torch.cat([enc['input_ids'],suffix],dim=1)
   for name in ['attention_mask','mm_token_type_ids','token_type_ids']:
    if name in enc:
     extra=torch.ones((1,k),dtype=enc[name].dtype) if name=='attention_mask' else torch.zeros((1,k),dtype=enc[name].dtype)
     whole[name]=torch.cat([enc[name],extra],dim=1)
   torch.cuda.synchronize();timer=time.perf_counter()
   out=j.model(**j.model_inputs(whole),use_cache=False,logits_to_keep=1);token=int(out.logits[0,-1].argmax());chosen.append(token);assert token==answer.token_ids[k],(k,token,answer.token_ids[k]);del out
   torch.cuda.synchronize();reference_cost['seconds']+=time.perf_counter()-timer
   reference_cost['calls']+=1;reference_cost['input_tokens']+=int(whole['input_ids'].numel());reference_cost['image_occurrences']+=len(supplied);query_reference_tokens+=int(whole['input_ids'].numel())
  # encode() counted one prefill; each actual full reference consumes it again.
  j.cost['input_tokens']+=query_reference_tokens-int(enc['input_ids'].numel())
  j.cost['image_occurrences']+=(len(chosen)-1)*len(supplied)
  checks.append(dict(rendered_text=req['prompt'],input_ids=enc['input_ids'].tolist(),grid=enc['image_grid_thw'].tolist() if 'image_grid_thw' in enc else [],generated_ids=answer.token_ids,text=answer.text,finish=answer.finish_reason,full_forward_greedy_checked=chosen))
 for im in images:im.close()
 result=dict(host=socket.gethostname(),model=MODEL,files=[str(p) for p in files],checks=checks,cross_request_A_B_A_exact=True,cached_greedy_first_up_to8_matches_full_forward=True,cost=costs(),repeat_generation_cost=repeat_cost,full_forward_reference_cost=reference_cost,elapsed_seconds=time.perf_counter()-start,GT_read=False,performance_evaluated=False,code='experiments/20261113_lf_baselines/q35_gpu_check.py 2026-12-13')
 (a.out/'summary.json').write_text(json.dumps(result,indent=2,default=str));print('DONE',flush=True)
if __name__=='__main__':main()
