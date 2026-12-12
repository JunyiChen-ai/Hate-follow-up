"""Actual hybrid model classes with small random CPU weights: cache/template checks."""
import copy,json,os,socket,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoProcessor,Qwen3_5Config,Qwen3_5ForConditionalGeneration
from engine import ROOT,Q35Judge,build,local_margin,full_reference,tensors
from full_read import forward
from engine import SCOPE_QUESTION,query_messages
from src.mllm_judge import FAMILY_IMAGE_KW
from src.video_inputs import frame_paths,load_manifest,load_asr,fixed_windows,window_text
from src.window_evidence import aligned_words,aligned_slice,local_frames,in_window
from src.mllm_judge import yesno_question

def main():
    out=ROOT/'runs/20261213_reader_q35/cpu_full_check';out.mkdir(parents=True,exist_ok=False);print(socket.gethostname(),flush=True);(out/'run.pid').write_text(str(os.getpid()));torch.set_num_threads(4);torch.manual_seed(0);start=time.perf_counter()
    config=Qwen3_5Config.from_pretrained(ROOT/'data/assets/Qwen3.5-9B');tc=config.text_config;tc.hidden_size=64;tc.intermediate_size=128;tc.num_hidden_layers=4;tc.num_attention_heads=4;tc.num_key_value_heads=2;tc.head_dim=16;tc.layer_types=['linear_attention']*3+['full_attention'];tc.linear_key_head_dim=16;tc.linear_value_head_dim=16;tc.linear_num_key_heads=2;tc.linear_num_value_heads=4;tc.rope_parameters['mrope_section']=[2,2,4];vc=config.vision_config;vc.depth=1;vc.hidden_size=32;vc.intermediate_size=64;vc.num_heads=4;vc.out_hidden_size=64;config._attn_implementation='eager'
    j=Q35Judge.__new__(Q35Judge);j.model_id='random-small-actual-Qwen3.5-class';j.processor=AutoProcessor.from_pretrained(ROOT/'data/assets/Qwen3.5-9B');j.tok=j.processor.tokenizer;j.model=Qwen3_5ForConditionalGeneration(config).float().eval();j.model.requires_grad_(False);j.device=torch.device('cpu');j.dtype=torch.float32;j.family='qwen3_5';j.img_kw=copy.deepcopy(FAMILY_IMAGE_KW['qwen3_vl']);j.image_token_id=config.image_token_id;j.list_content=False;j.forward_params=set(__import__('inspect').signature(j.model.model.forward).parameters);j.softcap=None;j.same_turn=False;j.loose_stance_seam=False;j.yes_ids=j.label_ids('Yes');j.no_ids=j.label_ids('No')
    row=load_manifest(ROOT/'data/omsl_v6_inputs/manifests/all_test.jsonl',['HateMM'])[0];segments=load_asr('HateMM')[row['video_id']];rec=aligned_words('HateMM')[row['video_id']];msgs,files=j.prefix_messages(frame_paths('HateMM',row['video_id'],20),segments)
    z,g=forward(j,j.conv(msgs,SCOPE_QUESTION),files,True);history=[{'role':'user','content':[{'type':'text','text':SCOPE_QUESTION}]},j.turn('assistant','Yes' if z>0 else 'No')];ctx=dict(msgs=msgs,files=files,history=history);windows=fixed_windows(row['duration'],8);frames=local_frames(row);records=[];first=None
    for i,(a,b) in enumerate(windows[:2]):
        body=window_text(segments,a,b);speech=aligned_slice(rec,a,b,body)
        for kind,ff,bb in [('visual',in_window(frames,a,b),body),('speech',[],speech)]:
            if kind=='speech' and not(bb and bb.strip()):continue
            q=yesno_question(i,len(windows),a,b,bb,kind);messages=query_messages(j,ctx,ff,q);allfiles=files+[p for _,p in ff];z,proof=forward(j,messages,allfiles,True)
            if first is None:first=(messages,allfiles,z,proof)
            records.append(dict(kind=kind,window=i,margin=z,tokens=proof['tokens'],images=proof['images']))
    messages,allfiles,z,proof=first;again,p=forward(j,messages,allfiles,True);assert again==z and p==proof
    result=dict(host=socket.gethostname(),actual_model_class=True,weights='small random CPU, not pretrained semantic evidence',records=records,intervening_queries_do_not_change_first=True,cache_always_none=True,GT_read=False,seconds=time.perf_counter()-start);(out/'checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('DONE')
if __name__=='__main__':main()
