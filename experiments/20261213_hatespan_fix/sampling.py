"""Matched 8 s sampling study. Only global count or local rate changes."""
import json, sys, socket, os, tempfile, time, math
from pathlib import Path
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import windows as w
from src.window_evidence import FRAME_CACHE
import transformers

def local(row, rate, folder):
    if rate == 0.5:
        return w.local_frames(row)
    f = FRAME_CACHE / row['dataset'] / row['video_id']
    meta = json.loads((f / 'metadata.json').read_text())
    assert meta['video_id']==row['video_id'] and not meta['GT_read']
    src=meta['source']
    assert src['duration']==row['duration'] and src['source_fps']==0.5
    entries=src['entries']
    times=[e['time'] for e in entries]
    ids={bisect_left(times,i/rate) for i in range(math.ceil(rate*row['duration']))}
    wanted={entries[i]['index']:entries[i] for i in sorted(ids) if i<len(times)}
    files={i:f/'frames'/f'frame_{i:08d}.png' for i in wanted}
    missing=set(wanted)-set(src['selected_indices'])
    if missing:
        import av
        assert rate==1 and row['dataset']=='DeHate'
        path=Path.home()/'data/DeHate/test'/Path(row['video_path']).name
        with av.open(str(path)) as media:
            stream=media.streams.video[0]
            stream.thread_count=2
            for i,frame in enumerate(media.decode(stream)):
                if i in missing:
                    assert frame.pts==wanted[i]['pts']
                    files[i]=folder/f'{i}.png'
                    frame.to_image().convert('RGB').save(files[i], compress_level=1)
                    missing.remove(i)
                    if not missing:
                        break
    assert not missing and all(p.is_file() for p in files.values())
    return [(e['time'],files[i]) for i,e in wanted.items()]

def run(ds, arm):
    k,rate={'g10':(10,.5),'g40':(40,.5),'l025':(20,.25),'l1':(20,1.)}[arm]
    out=Path('runs/20261219_sampling')/ds/arm
    out.mkdir(parents=True,exist_ok=True)
    (out/'run.pid').write_text(str(os.getpid()))
    manifest='data/manifests/DeHate_test.jsonl' if ds=='DeHate' else 'data/omsl_v6_inputs/manifests/all_test.jsonl'
    rows=w.load_manifest(manifest,[ds])
    assert len(rows)==len({r['video_id'] for r in rows})==dict(HateMM=215,HateClipSeg=118,DeHate=1341)[ds]
    cfg=dict(dataset=ds,model=w.MODEL,host=socket.gethostname(),code='sampling.py 2026-12-19',manifest=manifest,global_frames=k,local_fps=rate,width=8,GT_read=False,torch=w.torch.__version__,transformers=transformers.__version__,command=sys.argv)
    dest=out/'readings.jsonl'
    if dest.exists():
        assert json.loads((out/'config.json').read_text())==cfg
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    prior=list(map(json.loads,dest.open())) if dest.exists() else []
    assert [r['video_id'] for r in prior]==[r['video_id'] for r in rows[:len(prior)]]
    print(cfg,'resume',len(prior),flush=True)
    asr=w.load_asr(ds)
    words=w.aligned_words(ds)
    w.torch.manual_seed(0)
    judge=w.Judge(w.MODEL)
    t=time.monotonic()
    def prepare(row):
        tmp=tempfile.TemporaryDirectory(dir=out)
        frames=local(row,rate,Path(tmp.name))
        glob=w.frame_paths(ds,row['video_id'],k,source=f'k{k}')
        # The final 3 midpoint seeks on this truncated stream are beyond decoded video.
        minimum=37 if (ds,k,row["video_id"])==("HateClipSeg",40,"bit_AxrVklzh9Cyf") else k-2
        assert minimum <= len(glob) <= k,(row["video_id"],len(glob))
        return tmp,frames,glob
    with dest.open('a') as file,ThreadPoolExecutor(1) as pool:
        future=None
        for i in range(len(prior),len(rows)):
            r=rows[i]
            vid=r['video_id']
            tmp,frames,glob=future.result() if future else prepare(r)
            with tmp:
                if i+1<len(rows):
                    future=pool.submit(prepare,rows[i+1])
                (_,result),=w.read(judge,r,asr.get(vid,[]),words.get(vid),[8],inputs=(frames,glob))
                result['extra']['global_count']=len(glob)
                print(json.dumps(result,allow_nan=False),file=file,flush=True)
            print(i+1,len(rows),vid,round(time.monotonic()-t,2),flush=True)
    print('DONE',ds,arm,len(rows),flush=True)

if __name__=='__main__':
    run(*sys.argv[1:])
