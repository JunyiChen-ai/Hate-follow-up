"""Mirror the original naive 4 fps raster with the identical underlying source functions."""

import sys, json, os, socket
import numpy as np
from supplement import ROOT, BACKBONES, OUT

sys.path.insert(0, str(ROOT))
from src.lf_baselines import n_frames, units_to_4fps

ds = sys.argv[1]
out = OUT / "direct" / ds
print(socket.gethostname(), flush=True)
(out / "run.pid").write_text(str(os.getpid()))
ref = ROOT / "runs/20261113_lf_baselines/naive/vlm" / ds
refs = {r["video_id"]: r for r in map(json.loads, (ref / "units.jsonl").open())}
config = dict(dataset=ds, code="direct_raster.py 2026-12-14", inputs={})
for tag in BACKBONES:
    source = (
        ref / "predictions.jsonl"
        if tag == "q3vl-8b"
        else OUT / "plain" / ds / (tag + ".jsonl")
    )
    config["inputs"][tag] = str(source)
    p = out / "results" / tag
    p.mkdir(parents=True, exist_ok=False)
    ids = set()
    with (p / "predictions.jsonl").open("x") as f:
        for row in map(json.loads, source.open()):
            vid = row["video_id"]
            assert vid not in ids and row["dataset"] == ds and not row.get("error")
            ids.add(vid)
            if tag != "q3vl-8b":
                ws = row["extra"]["windows"]
                r = refs[vid]
                assert row["duration"] == r["duration"]
                for u, w in zip(r["units"], ws, strict=True):
                    assert all(u[k] == w[k] for k in ("start", "end", "n_frames"))
                curve = units_to_4fps(
                    [w["start"] for w in ws],
                    [w["end"] for w in ws],
                    [w["z"] for w in ws],
                    n_frames(row["duration"]),
                )
                row.update(
                    method=tag + "_direct",
                    score_curve=np.asarray(curve).tolist(),
                    intervals=[],
                )
            assert np.isfinite(row["score_curve"]).all()
            print(json.dumps(row, allow_nan=False), file=f)
    assert ids == refs.keys()
(out / "config.json").write_text(json.dumps(config, indent=2))
print("RASTER_DONE")
