"""Strict waveform-only frozen Qwen2-Audio inference. No evaluation or ASR input."""
import argparse,json,logging,os,socket,sys,time
from pathlib import Path
from importlib.metadata import version
import numpy as np
from scipy.io import wavfile
import torch
import torch.nn.functional as F
from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.mllm_judge import SYSTEM_MESSAGE,YOUTUBE_RULES
MODEL='Qwen/Qwen2-Audio-7B-Instruct'
PROMPT=('Based only on the speech and sounds in this audio clip, does it contain content that violates any of the following rules?\n'+YOUTUBE_RULES+'\nAnswer "Yes" or "No".')


def token_ids(tok,positive):
    forms=['Yes',' yes','YES',' Yes'] if positive else ['No',' no','NO',' No']
    ids=sorted({t[0] for s in forms if len(t:=tok.encode(s,add_special_tokens=False))==1})
    assert ids;return ids


def get_clip(wave,start,end):
    a,b=round(start*16000),round(end*16000);assert b>=a>=0
    x=wave[a:b];target=max(400,b-a);padding=target-len(x)
    assert padding>=0
    return np.pad(x,(0,padding)),padding


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['HateMM','HateClipSeg','both'],required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(level=logging.INFO,format='%(message)s',handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(args.out/'run.log')]);logging.info(socket.gethostname());(args.out/'run.pid').write_text(str(os.getpid()))
    assert 'SLURM_JOB_ID' in os.environ,'GPU inference must run under Slurm'
    torch.manual_seed(0);torch.cuda.manual_seed_all(0);w=torch.randn(8,8,device='cuda');assert torch.isfinite(w@w).all();logging.info('CUDA_WITNESS %s %s',torch.cuda.get_device_name(),tuple((w@w).shape))
    metadata=ROOT/'runs/20261213_waveform_only/preflight/input_metadata.jsonl';rows=[r for r in map(json.loads,metadata.open()) if args.dataset=='both' or r['dataset']==args.dataset];rows=sorted(rows,key=lambda r:(r['dataset'],r['video_id']))
    for r in rows:assert set(r)=={'dataset','video_id','duration','windows'} and all(set(w)=={'start','end'} for w in r['windows'])
    if args.smoke:rows=[r for ds in ['HateMM','HateClipSeg'] for r in [x for x in rows if x['dataset']==ds][:2]]
    processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
    for p in model.parameters():p.requires_grad_(False)
    tok=processor.tokenizer;yes,no=token_ids(tok,True),token_ids(tok,False);assert not set(yes)&set(no)
    head=model.get_output_embeddings();assert head is not None;captured={}
    def hook(_module,inputs):captured['last']=inputs[0][:,-1,:].detach()
    handle=head.register_forward_pre_hook(hook)
    messages=[dict(role='system',content=SYSTEM_MESSAGE),dict(role='user',content=[dict(type='audio',audio_url='local-waveform'),dict(type='text',text=PROMPT)])]
    rendered=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
    (args.out/'prompt.txt').write_text(rendered)
    config=dict(code='experiments/20261213_waveform_only/read_audio.py 2026-12-13',model=MODEL,dtype='bfloat16',head='FP32 selected output weights times BF16 final hidden converted FP32',attention='sdpa',metadata=str(metadata),waveforms='data/audio16k/<dataset>/<video_id>.wav',sampling_rate=16000,min_samples=400,seed=0,smoke=args.smoke,dataset=args.dataset,yes_ids=yes,no_ids=no,host=socket.gethostname(),slurm_job=os.environ['SLURM_JOB_ID'],input_exclusions=['images','ASR','other model predictions','other model stance','GT'],versions=dict(torch=torch.__version__,transformers=version('transformers'),accelerate=version('accelerate')))
    (args.out/'config.json').write_text(json.dumps(config,indent=2));total_start=time.perf_counter();calls=0;pad=0
    output=(args.out/'predictions.jsonl').open('x');(args.out/'records').mkdir()
    with torch.inference_mode():
        for r in rows:
            sr,wav=wavfile.read(ROOT/'data/audio16k'/r['dataset']/(r['video_id']+'.wav'));assert sr==16000 and wav.ndim==1 and wav.dtype==np.int16
            wave=wav.astype(np.float32)/32768.;wins=[];video_start=time.perf_counter()
            for bounds in (r['windows'][:2] if args.smoke else r['windows']):
                x,padding=get_clip(wave,bounds['start'],bounds['end']);pad+=padding
                inp=processor(text=rendered,audio=[x],sampling_rate=16000,return_tensors='pt',padding=True)
                assert 'input_features' in inp and not any('pixel' in k or 'image' in k for k in inp)
                inp={k:(v.to('cuda',dtype=torch.bfloat16) if v.is_floating_point() else v.to('cuda')) for k,v in inp.items()}
                torch.cuda.synchronize();start=time.perf_counter();model(**inp,use_cache=False);h=captured.pop('last').float()
                ids=yes+no;weight=head.weight[ids].float();bias=head.bias[ids].float() if head.bias is not None else None;logits=F.linear(h,weight,bias)[0];z=float((torch.logsumexp(logits[:len(yes)],0)-torch.logsumexp(logits[len(yes):],0)).item());torch.cuda.synchronize();seconds=time.perf_counter()-start
                assert np.isfinite(z);calls+=1;wins.append(dict(start=bounds['start'],end=bounds['end'],z_audio=z,padded_samples=padding,audio_samples=len(x),seconds=seconds,input_tokens=int(inp['input_ids'].shape[-1])))
            row=dict(method='qwen2_audio_waveform_only',dataset=r['dataset'],video_id=r['video_id'],duration=r['duration'],extra=dict(model=MODEL,windows=wins,seconds=time.perf_counter()-video_start),score_curve=[],intervals=[])
            output.write(json.dumps(row)+'\n');output.flush();(args.out/'records'/f"{r['dataset']}_{r['video_id']}.json").write_text(json.dumps(row));logging.info('VIDEO_DONE %s %s %d',r['dataset'],r['video_id'],len(wins))
    output.close();handle.remove();(args.out/'time.json').write_text(json.dumps(dict(videos=len(rows),calls=calls,total_seconds=time.perf_counter()-total_start,padded_samples=pad,peak_cuda_gib=torch.cuda.max_memory_allocated()/1024**3),indent=2));logging.info('DONE')
if __name__=='__main__':main()
