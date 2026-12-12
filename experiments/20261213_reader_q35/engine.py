"""Qwen3.5 non-thinking Reader with complete recurrent-state branch copies."""
import copy,inspect,math,sys
from pathlib import Path
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.mllm_judge import Judge,FAMILY_IMAGE_KW
from src.stance_cache import positions
from src.window_evidence import NATIVE_LABEL
MODEL='Qwen/Qwen3.5-9B'
SCOPE_QUESTION=('Is the hostile or demeaning content in this video aimed at a group of people defined by a protected '
'attribute (race, ethnicity, national origin, religion, caste, sex or gender, gender identity, sexual '
'orientation, disability, or immigration status), or at people because they belong to such a group?'
'\n\nAnswer "No" if it is aimed only at specific individuals, public figures, officials, '
'organizations, or groups not defined by a protected attribute, or if the video has no hostile content.'
'\n\nAnswer "Yes" or "No".')
class Q35Judge(Judge):
    def __init__(self,path):
        from transformers import AutoModelForImageTextToText,AutoProcessor
        self.model_id=str(path);self.processor=AutoProcessor.from_pretrained(path);self.tok=self.processor.tokenizer
        self.model,self.loading_info=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa',output_loading_info=True)
        assert not self.loading_info.get('missing_keys') and not self.loading_info.get('mismatched_keys') and not self.loading_info.get('error_msgs'),self.loading_info
        assert all(k.startswith('mtp.') for k in self.loading_info.get('unexpected_keys',[])),self.loading_info
        self.model.eval();self.model.requires_grad_(False);self.device=self.model.device;self.dtype=torch.bfloat16;self.family=self.model.config.model_type;assert self.family=='qwen3_5'
        self.img_kw=copy.deepcopy(FAMILY_IMAGE_KW['qwen3_vl']);self.image_token_id=self.model.config.image_token_id;self.list_content=False;self.forward_params=set(inspect.signature(self.model.model.forward).parameters);self.softcap=None;self.same_turn=False;self.loose_stance_seam=False
        self.yes_ids=self.label_ids('Yes');self.no_ids=self.label_ids('No');self.eos_ids={self.tok.eos_token_id}
        self.render([self.turn('user','a'),self.turn('user','b')],True)
    def render(self,msgs,add_generation_prompt):
        return self.processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=add_generation_prompt,enable_thinking=False)

def tensors(obj,seen=None):
    if seen is None:seen=set()
    if id(obj) in seen:return
    seen.add(id(obj))
    if torch.is_tensor(obj):yield obj
    elif isinstance(obj,dict):
        for value in obj.values():yield from tensors(value,seen)
    elif isinstance(obj,(tuple,list)):
        for value in obj:yield from tensors(value,seen)
    elif hasattr(obj,'__dict__'):
        for value in vars(obj).values():yield from tensors(value,seen)

def clone_cache(cache,verify=False):
    branch=copy.deepcopy(cache)
    if verify:
        left=list(tensors(cache));right=list(tensors(branch));assert len(left)==len(right)
        for a,b in zip(left,right,strict=True):assert torch.equal(a,b) and (not a.numel() or a.data_ptr()!=b.data_ptr())
    return branch

@torch.no_grad()
def build(j,frames,segments,verify=False):
    j.model.model.rope_deltas=None;msgs,files=j.prefix_messages(frames,segments);text,enc=j.encode_prefix(msgs,files);cache=j.prefix_cache(enc);base_rope=j.model.model.rope_deltas.clone();base_n=cache.get_seq_length()
    qid,qtext=j.branch_ids(msgs,SCOPE_QUESTION);global_branch=clone_cache(cache,verify);z=j.cached_margin(global_branch,qid,in_place=True);del global_branch;assert cache.get_seq_length()==base_n
    assert math.isfinite(z);stance='Yes' if z>0 else 'No';history=[{'role':'user','content':[{'type':'text','text':SCOPE_QUESTION}]},j.turn('assistant',stance)]
    # Official template strips empty reasoning from historical assistant turns.
    # Compile the completed history in its actual later-user context, retaining
    # the untouched prefix cache, instead of cropping recurrent states.
    sentinel='@@Q35_NEXT_USER@@';probe=j.render(msgs+history+[j.turn('user',sentinel)],False);marker='<|im_start|>user\n'+sentinel;assert probe.count(marker)==1;head=probe[:probe.index(marker)];assert head.startswith(text)
    suffix=j.tok(head[len(text):],add_special_tokens=False)['input_ids'];j.model.model.rope_deltas=base_rope.clone();j.extend_cache(cache,suffix)
    ids=torch.cat([enc['input_ids'].to(j.device),torch.tensor([suffix],device=j.device)],1);p,delta=positions(j,ids,enc['image_grid_thw'].to(j.device));assert ids.shape[1]==cache.get_seq_length() and torch.equal(delta,j.model.model.rope_deltas)
    assert j.render(j.conv(msgs,'probe',history),True).startswith(head)
    return cache,dict(msgs=msgs,files=files,history=history,head=head,positions=p,rope=delta.clone(),global_margin=z,stance=stance,stance_cache_tokens=cache.get_seq_length(),stance_cache_logical_start=int(p.max())+1,prefix_tokens=enc['input_ids'].shape[1],image_counts=list(j.img_tokens),global_query_ids=qid,global_query_text=qtext,history_suffix_ids=suffix)

def query_messages(j,ctx,frames,question):
    content=[]
    for t,path in frames:content.extend([dict(type='text',text=NATIVE_LABEL.format(time=t)),dict(type='image',image=str(path))])
    content.append(dict(type='text',text=question))
    return ctx['msgs']+ctx['history']+[dict(role='user',content=content)]

def encode_files(j,text,files):
    images=[]
    try:
        for path in files:
            with Image.open(path) as im:images.append(im.convert('RGB'))
        return j.encode(text,images)
    finally:
        for im in images:im.close()

@torch.no_grad()
def local_margin(j,cache,ctx,frames,question,verify=False):
    full=j.render(query_messages(j,ctx,frames,question),True);assert full.startswith(ctx['head']);text=full[len(ctx['head']):];branch=clone_cache(cache,verify);j.model.model.rope_deltas=ctx['rope'].clone()
    try:
        if not frames:
            ids=j.tok(text,add_special_tokens=False)['input_ids'];return j.cached_margin(branch,ids,in_place=True)
        enc=encode_files(j,text,[p for _,p in frames]);ids=enc['input_ids'].to(j.device);grid=enc['image_grid_thw'].to(j.device);assert len(grid)==len(frames);counts=[int(torch.tensor(g).prod())//j.processor.image_processor.merge_size**2 for g in grid.tolist()];assert int((ids==j.image_token_id).sum())==sum(counts)
        relative,_=positions(j,ids,grid);kw=j.model_inputs(enc);kw.pop('attention_mask',None);kw['position_ids']=relative+ctx['stance_cache_logical_start'];out=j.model.model(**kw,past_key_values=branch,use_cache=True);z=j.margins_fp32(out.last_hidden_state[0,-1:])[0];del out;return z
    finally:
        del branch;j.model.model.rope_deltas=ctx['rope'].clone();assert cache.get_seq_length()==ctx['stance_cache_tokens']

@torch.no_grad()
def full_reference(j,ctx,frames,question):
    full=j.render(query_messages(j,ctx,frames,question),True);enc=encode_files(j,full,ctx['files']+[p for _,p in frames]);j.model.model.rope_deltas=None
    try:
        out=j.model.model(**j.model_inputs(enc),use_cache=False);z=j.margins_fp32(out.last_hidden_state[0,-1:])[0];del out;return z,enc['input_ids'].shape[1]
    finally:j.model.model.rope_deltas=ctx['rope'].clone()


def serialize_set(value):
    """HF LoadStateDictInfo returns sets; preserve their exact string members."""
    if isinstance(value,set):return sorted(value)
    raise TypeError(f'Unsupported loading-info type: {type(value).__name__}')
