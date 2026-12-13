"""Verify the locked 19 paper baselines directly against each test ID and effective frame length."""

import json, sys, socket, os
from pathlib import Path
import numpy as np

ds = sys.argv[1]
out = Path("runs/20261214_supplement/coverage") / ds
print(socket.gethostname(), flush=True)
(out / "run.pid").write_text(str(os.getpid()))
B = Path("runs/20261008_baselines")
Q = Path("runs/20261113_lf_baselines")
weak = Path("runs/20261214_supplement/weak") / ds
with np.load(f"data/gt_4fps/{ds}.npz", allow_pickle=True) as g:
    ys = {
        str(v): y
        for v, y, s in zip(g["video_ids"], g["y4"], g["split"], strict=True)
        if s == "test"
    }
ids = set((B / f"cohort/{ds}.txt").read_text().splitlines())
assert (
    ids <= ys.keys() and len(ids) == dict(HateMM=215, HateClipSeg=118, DeHate=1151)[ds]
)
keys = ["frame_ROC_AUC", "frame_PR_AUC", "within_video_macro_ROC_AUC"]
paths = {
    name: B / name / ds
    for name in (
        "zs_clip_av",
        "zs_imagebind_av",
        "lavad_av",
        "prism_av",
        "videomind_av",
    )
}
paths.update(
    direct=Q / "naive/vlm" / ds,
    EventVAD=Q / "smooth/eventvad" / ds / "s5_raw",
    MARS=Q / "smooth/mars" / ds / "s5_raw",
    CoReVAD=Q / "corevad" / ds / "u8/prob_lrc1_tau0.05_g9-5_pos1",
    AnyAnomaly=Q / "anyanomaly" / ds / "u8/k4_grid_per_corpus",
    fix=Path("runs/20261213_hatespan_fix") / ds / "results/full",
)
items = json.loads((weak / "config.json").read_text())["items"]
paths.update({k: weak / "results" / k for k in items})
(out / "config.json").write_text(
    json.dumps(
        dict(
            code="audit_refs.py 2026-12-14",
            dataset=ds,
            paths={k: str(p) for k, p in paths.items()},
        ),
        indent=2,
    )
)
report = dict(
    dataset=ds,
    n_gt_test=len(ys),
    missing=sorted(ys.keys() - ids),
    lengths={v: len(ys[v]) for v in sorted(ids)},
    positive=sum(int(ys[v].any()) for v in ids),
    mixed=sum(int(0 < ys[v].sum() < len(ys[v])) for v in ids),
    positive_frames=sum(int(ys[v].sum()) for v in ids),
    methods={},
)
for k, p in paths.items():
    (m,) = [
        r
        for r in json.load(open(p / "metrics.json"))["per_dataset"]
        if r["dataset"] == ds
    ]
    if k in items:
        c = items[k]
        (orig,) = [
            r
            for r in json.load(open(c["source"]))["per_dataset"]
            if r["method"] == c["name"] and r["dataset"] == ds
        ]
        np.testing.assert_allclose(
            [m[x] for x in keys], [orig[x] for x in keys], rtol=0, atol=1e-10
        )
    lengths = {}
    for r in map(json.loads, open(p / "predictions.jsonl")):
        if r["dataset"] != ds:
            continue
        v = r["video_id"]
        assert (
            v not in lengths
            and not r.get("error")
            and np.isfinite(r["score_curve"]).all()
        ), (k, v)
        lengths[v] = len(r["score_curve"])
    assert ids == lengths.keys() & ys.keys(), (k, ds, len(lengths))
    assert all(lengths[v] >= len(ys[v]) for v in ids), k
    assert (
        m["n_frames"] == sum(map(len, [ys[v] for v in ids]))
        and m["n_videos_defined"] == report["mixed"]
    )
    report["methods"][k] = dict(
        source=str(p / "metrics.json"),
        points=[100 * m[x] for x in keys],
        predicted=len(lengths),
        excluded=sorted(lengths.keys() - ids),
        frames=m["n_frames"],
        stored_lengths=lengths,
    )
    print(k, m["n_frames"], len(lengths), flush=True)
(out / "coverage.json").write_text(json.dumps(report, indent=2))
print("DONE")
