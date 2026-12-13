"""Prepare 1 fps JPEGs matching the frozen 20261113 naive protocol; no labels."""

import json, subprocess, sys, os, time, socket
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.lf_baselines import manifest, transcript_segments, span_text
from src.video_inputs import fixed_windows
from concurrent.futures import ThreadPoolExecutor


def main(ds):
    print(socket.gethostname(), flush=True)
    out = ROOT / "data/supplement_direct_1fps" / ds
    out.mkdir(parents=True, exist_ok=True)
    run = ROOT / "runs/20261214_supplement/frame_preparation" / ds
    (run / "run.pid").write_text(str(os.getpid()))
    src = ROOT / f"runs/20261113_lf_baselines/naive/vlm/{ds}/units.jsonl"
    refs = {r["video_id"]: r for r in map(json.loads, src.open())}
    assert len(refs) == dict(HateMM=215, HateClipSeg=118, DeHate=1151)[ds]
    man = manifest(ds)
    seg = transcript_segments(ds, {v: r["duration"] for v, r in refs.items()})
    cfg = dict(
        host=socket.gethostname(),
        code="frames.py 2026-12-14",
        label_free=True,
        source=str(src),
        dataset=ds,
        ffmpeg_fps=1,
        long_side=640,
        jpeg_quality=3,
        cap=8,
    )
    (run / "config.json").write_text(json.dumps(cfg, indent=2))

    def extract(vid):
        folder = out / vid
        folder.mkdir(exist_ok=True)
        r = refs[vid]
        assert r["duration"] == man[vid]["duration"] and not r["error"]
        dest = folder / "inputs.json"
        if dest.exists():
            assert all(
                (folder / f).is_file()
                for w in json.loads(dest.read_text())["windows"]
                for f in w["files"]
            )
            return
        t = time.perf_counter()
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                man[vid]["video_path"],
                "-map",
                "0:v:0",
                "-vf",
                "fps=1,scale='if(gt(iw,ih),min(iw,640),-2)':'if(gt(iw,ih),-2,min(ih,640))'",
                "-q:v",
                "3",
                str(folder / "%06d.jpg"),
            ],
            check=True,
            stderr=subprocess.PIPE,
            timeout=1800,
        )
        files = sorted(f.name for f in folder.glob("*.jpg"))
        assert files
        wins = []
        for (a, b), u in zip(fixed_windows(r["duration"], 8), r["units"], strict=True):
            text = span_text(seg[vid], a, b)
            selected = [f for i, f in enumerate(files) if a <= i < b] or [
                files[min(range(len(files)), key=lambda i: abs(i - (a + b) / 2))]
            ]
            assert (a, b, text, len(selected)) == (
                u["start"],
                u["end"],
                u["text"],
                u["n_frames"],
            ), (ds, vid, a, text, u)
            wins.append(dict(start=a, end=b, text=text, files=selected))
        dest.write_text(
            json.dumps(
                dict(
                    dataset=ds,
                    video_id=vid,
                    duration=r["duration"],
                    windows=wins,
                    decode_seconds=time.perf_counter() - t,
                )
            )
        )

    with ThreadPoolExecutor(2) as ex:
        for i, _ in enumerate(ex.map(extract, sorted(refs)), 1):
            if i % 20 == 0:
                print(i, len(refs), flush=True)
    print("DONE", len(refs), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
