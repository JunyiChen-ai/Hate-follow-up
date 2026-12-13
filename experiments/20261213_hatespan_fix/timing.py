"""End-to-end, single-machine wall time, no cached frames/ASR or labels."""

import sys, time, os, json, socket, subprocess, re, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
base = ROOT / "runs/20261214_supplement"


def now():
    import torch

    torch.cuda.synchronize()
    return time.perf_counter()


def extract(rows, out):
    import torch
    from src import window_evidence as we
    from transformers import pipeline, AutoProcessor, AutoModelForSpeechSeq2Seq

    we.FRAME_CACHE = out / "local"
    results = []
    for r in rows:
        src = r["video_path"]
        dest = out / "global" / r["dataset"] / r["video_id"]
        dest.mkdir(parents=True)
        t = now()
        for i in range(20):
            sec = (i + 0.5) * r["duration"] / 20
            img = dest / f"f{i:02d}_t{sec:.2f}.jpg"
            for ts in [sec, max(0.0, sec - 0.5)]:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-y",
                        "-ss",
                        f"{ts:.3f}",
                        "-i",
                        src,
                        "-frames:v",
                        "1",
                        "-q:v",
                        "2",
                        str(img),
                    ],
                    check=True,
                )
                if img.exists():
                    break
        assert len(list(dest.glob("*.jpg"))) == 20, dest
        t1 = now()
        we.acquire_frames(r, "timing.py")
        t2 = now()
        pcm = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                src,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "-",
            ]
        )
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        assert len(samples)
        np.save(out / (r["video_id"] + ".npy"), samples)
        results.append(
            dict(
                video_id=r["video_id"],
                duration=r["duration"],
                global_frames=t1 - t,
                local_frames=t2 - t1,
                audio=now() - t2,
            )
        )
    print("MEDIA_DONE", flush=True)
    path = ROOT / ".cache/hs_whisper"
    t = now()
    proc = AutoProcessor.from_pretrained(path)
    model = (
        AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=torch.float16)
        .to("cuda")
        .eval()
    )
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=proc.tokenizer,
        feature_extractor=proc.feature_extractor,
        device=0,
        chunk_length_s=30,
        batch_size=8,
    )
    load = now() - t
    for r in results:
        t = now()
        x = np.load(out / (r["video_id"] + ".npy"))
        rec = pipe(x, return_timestamps=True, generate_kwargs={"task": "transcribe"})
        segments = []
        words = []
        prev = 0.0
        for c in rec["chunks"]:
            a, b = c["timestamp"]
            a = prev if a is None else float(a)
            b = len(x) / 16000 if b is None else float(b)
            if b > a:
                segments.append((a, b, c["text"]))
            words.extend(c["text"].split())
            prev = b
        r.update(segments=segments, words=words, asr=now() - t)
        print("ASR", r["video_id"], len(words), r["asr"], flush=True)
    return dict(
        records=results,
        asr_load=load,
        asr_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


def align(out):
    import torch, torchaudio

    results = json.loads((out / "extract.json").read_text())
    bundle = torchaudio.pipelines.MMS_FA
    t = now()
    model = bundle.get_model(with_star=True).to("cuda").eval()
    tok = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    results["alignment_load"] = now() - t
    for r in results["records"]:
        t = now()
        words = r["words"]
        norms = [re.sub("[^a-z']", "", w.lower().replace("’", "'")) for w in words]
        norms = [s if re.search("[a-z]", s) else "*" for s in norms]
        rec = dict(status="no_text", words=[])
        if any(s != "*" for s in norms):
            wav = torch.from_numpy(np.load(out / (r["video_id"] + ".npy"))).unsqueeze(0)
            with torch.inference_mode():
                pieces = []
                for x in wav.split(480000, dim=1):
                    if x.shape[1] < 400:
                        x = torch.nn.functional.pad(x, (0, 400 - x.shape[1]))
                    pieces.append(model(x.to("cuda"))[0][0].cpu())
                em = torch.cat(pieces)
                dt = wav.shape[1] / len(em) / 16000
                try:
                    spans = aligner(em, tok(norms))
                    rec = dict(
                        status="aligned",
                        words=[
                            dict(
                                w=w,
                                s=round(sp[0].start * dt, 3),
                                e=round(sp[-1].end * dt, 3),
                            )
                            for w, sp in zip(words, spans, strict=True)
                        ],
                    )
                except (RuntimeError, ValueError, IndexError) as ex:
                    rec = dict(status="failed", error=str(ex))
        r.update(aligned=rec, alignment=now() - t)
    results["alignment_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return results


def infer(rows, out):
    import torch
    from src import window_evidence as we
    import windows
    from supplement import score, upsample

    we.FRAME_CACHE = out / "local"

    def prefix(ds, vid, k):
        return [
            (float(f.stem.split("_t")[1]), f)
            for f in sorted((out / "global" / ds / vid).glob("*.jpg"))
        ]

    windows.frame_paths = prefix
    results = json.loads((out / "align.json").read_text())
    t = now()
    j = windows.Judge(windows.MODEL)
    results["reader_load"] = now() - t
    preds = []
    for row, r in zip(rows, results["records"], strict=True):
        assert row["video_id"] == r["video_id"]
        t = now()
        ((_, read),) = windows.read(j, row, r["segments"], r["aligned"], [8])
        r["reader"] = now() - t
        preds.append(read)
        r.update(
            {
                k: v
                for k, v in read["extra"].items()
                if k.endswith("seconds") or k == "peak_gib"
            }
        )
        r["calls"] = 3 + sum(1 + int("z_speech" in w) for w in read["extra"]["windows"])
    t = now()
    vals, _ = score(preds)
    for r, s in zip(preds, vals["full"], strict=True):
        upsample(r, s)
    results["decoder_seconds"] = now() - t
    results["stages"] = {
        k: sum(r[k] for r in results["records"])
        for k in [
            "audio",
            "global_frames",
            "local_frames",
            "asr",
            "alignment",
            "reader",
            "calls",
            "prefix_seconds",
            "visual_seconds",
            "speech_seconds",
        ]
    }
    results["active_seconds"] = (
        sum(
            results["stages"][k]
            for k in [
                "audio",
                "global_frames",
                "local_frames",
                "asr",
                "alignment",
                "reader",
            ]
        )
        + results["decoder_seconds"]
    )
    return results


if __name__ == "__main__":
    step, ds, dest = sys.argv[1:]
    out = Path(dest)
    rows = list(map(json.loads, (base / "preflight/timing" / f"{ds}.jsonl").open()))
    assert len(rows) == 12 and all(Path(r["video_path"]).is_file() for r in rows)
    print(socket.gethostname(), step, ds, flush=True)
    if step == "extract":
        result = extract(rows, out)
    elif step == "align":
        result = align(out)
    elif step == "infer":
        result = infer(rows, out)
    else:
        raise ValueError(step)
    (out / (step + ".json")).write_text(json.dumps(result, indent=2))
    print(step, "COMPLETE", flush=True)
