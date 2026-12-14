"""Verify the returned matched panel and combine stored forward-stage timings and CPU replays."""

import csv, json, time, sys, socket, os
from pathlib import Path
import numpy as np
from supplement import OUT, load_source, score, upsample

cost = OUT / "cost"
panel = json.loads((OUT / "timing/HateMM/infer.json").read_text())
ids = [r["video_id"] for r in panel["records"]]
assert len(set(ids)) == len(ids) == 12
out = cost / "matched"
out.mkdir(exist_ok=True)
print(socket.gethostname(), flush=True)
(out / "run.pid").write_text(str(os.getpid()))
(out / "config.json").write_text(
    json.dumps(
        dict(code="panel_cost.py 2026-12-14", jobs=sys.argv[1:], ids=ids, repeats=11),
        indent=2,
    )
)
rows = {r["video_id"]: r for r in load_source("HateMM")[0]}
sample = [rows[i] for i in ids]
times = []
for i in range(12):
    t = time.perf_counter()
    vals, _ = score(sample)
    curves = [upsample(r, v) for r, v in zip(sample, vals["full"], strict=True)]
    if i:
        times.append(1000 * (time.perf_counter() - t) / 12)
assert all(np.isfinite(x).all() for x in curves)
(out / "full_post.json").write_text(json.dumps(times))
post = {
    r["method"]: float(r["median_ms_per_video"])
    for r in csv.DictReader((cost / "post/post.csv").open())
}
results = []


def add(name, reader, readout, ms, src, units):
    results.append(
        dict(
            name=name,
            n=12,
            forward_s=reader / 12,
            readout_s=readout / 12,
            inference_s=(reader + readout) / 12,
            post_ms=ms,
            combined_estimate_s=(reader + readout) / 12 + ms / 1000,
            source=str(src),
            units=units,
        )
    )


cached = OUT / "windows/HateMM/w8.jsonl"
assert json.loads((cached.parent / "config.json").read_text())["widths"][0] == 8
frame_records = {x["video_id"]: x["extra"] for x in map(json.loads, cached.open())}
for r in sample:
    e = frame_records[r["video_id"]]
    assert e["z_video"] == r["extra"]["z_video"]
    for a, b in zip(e["windows"], r["extra"]["windows"], strict=True):
        assert all(
            a.get(k) == b.get(k) for k in ("z_speech", "z_visual", "start", "end")
        )
cached_seconds = sum(
    frame_records[i][k]
    for i in ids
    for k in ["prefix_seconds", "visual_seconds", "speech_seconds"]
)
add(
    "HateSpan",
    cached_seconds,
    0,
    np.median(times),
    cached,
    sum(len(r["extra"]["windows"]) for r in sample),
)


def read(p):
    data = list(map(json.loads, p.open()))
    z = {r["video_id"]: r for r in data}
    assert len(z) == len(data) == 12 and set(z) == set(ids)
    return z


checks = {}
for method, path, k, field in [
    ("naive", "naive/vlm/HateMM", "units", None),
    ("mars", "mars/HateMM", "windows", "z"),
    ("corevad", "corevad/HateMM/u8", "units", "z"),
    ("eventvad", "eventvad/HateMM", "events", "score"),
    ("probevad", "probevad/HateMM/s4", "units", None),
    ("anyanomaly", "anyanomaly/HateMM/u8", "units", "scores"),
]:
    jobs = [
        cost / j
        for j in sys.argv[1:]
        if (cost / j / (method + "_raster.json")).exists()
    ]
    assert jobs, method
    job = jobs[-1]

    def elapsed(stage):
        x = json.loads((job / (method + "_" + stage + ".json")).read_text())
        assert x["ids"] == ids and x["host"] == "sc448960" and x["seconds"] > 0
        return x["seconds"]

    src = job / path
    data = read(src / (k + ".jsonl"))
    original = Path("runs/20261113_lf_baselines") / path / (k + ".jsonl")
    ref = {
        r["video_id"]: r
        for r in map(json.loads, original.open())
        if r["video_id"] in ids
    }
    readout = read(src / "readout.jsonl") if field else {}
    missing = units = bad = 0
    for vid, r in data.items():
        assert r[k] and not r.get("error") and ref[vid]["duration"] == r["duration"]
        for a, b in zip(r[k], ref[vid][k], strict=True):
            assert all(
                a.get(x) == b.get(x)
                for x in ["start", "end", "text", "n_frames", "words", "speech"]
            ), (vid, method, a.get("i"))
            if not field:
                assert np.isfinite(a["z"]).all()
            if method == "mars":
                bad += sum(not x for x in a["parsed"])
            if method == "eventvad":
                bad += int(a["parsed"] is None)
        units += len(r[k])
        if field:
            vals = readout[vid][field]
            assert len(vals) == len(r[k]) and any(x is not None for x in vals)
            for x in vals:
                if x is None:
                    assert method == "mars"
                    missing += 1
                else:
                    assert np.isfinite(
                        list(x.values()) if isinstance(x, dict) else x
                    ).all()
    checks[method] = dict(
        raw_missing=missing,
        parse_failures=bad,
        units=units,
        native_raster_wall=elapsed("raster"),
    )
    add(
        method,
        elapsed("infer"),
        elapsed("readout") if field else 0,
        post["naive/vlm" if method == "naive" else method],
        job,
        units,
    )
    print(results[-1], flush=True)
(out / "checks.json").write_text(json.dumps(checks, indent=2))
with (out / "panel.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)
print("DONE")
