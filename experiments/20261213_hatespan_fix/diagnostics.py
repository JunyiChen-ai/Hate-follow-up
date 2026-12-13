"""Post-evaluation descriptions only. No score changes, training or threshold selection."""

import json, sys, os, socket
from collections import defaultdict
from run import ROOT, load_source, rank_normal, window_frame_weights
from bootstrap_ci import load_preds
import numpy as np

sys.path.insert(0, str(ROOT))
from src.eval.evaluate import within_video_macro, binary_intervals

print(socket.gethostname())
ds = sys.argv[1]
base = ROOT / "runs/20261214_supplement"
out = base / sys.argv[2] / ds
(out / "run.pid").write_text(str(os.getpid()))
rows, src, _ = load_source(ds)
gtpath = ROOT / f"data/gt_4fps/{ds}.npz"
with np.load(gtpath, allow_pickle=True) as g:
    ids = json.loads((base / "coverage" / ds / "coverage.json").read_text())["lengths"]
    gt = {
        str(i): y.astype(int)
        for i, y, s in zip(g["video_ids"], g["y4"], g["split"], strict=True)
        if s == "test" and str(i) in ids
    }
assert gt.keys() == ids.keys()
arms = {
    "full": base / "cpu" / ds / "results/full",
    "direct": ROOT / f"runs/20261113_lf_baselines/naive/vlm/{ds}",
}
if "--windows" in sys.argv:
    for width in (2, 4, 8, 16):
        arms[f"w{width}"] = base / "window_scores" / ds / "results" / f"w{width}"
(out / "config.json").write_text(
    json.dumps(
        dict(
            source=str(src),
            gt=str(gtpath),
            arms={k: str(p) for k, p in arms.items()},
            code="diagnostics.py 2026-12-14",
        ),
        indent=2,
    )
)
W = "within_video_macro_ROC_AUC"
details = {}
durations = []
classes = defaultdict(list)
for r in rows:
    v = r["video_id"]
    if v not in gt:
        continue
    y = gt[v]
    spans = [b - a for a, b in binary_intervals(y)]
    durations.extend(spans)
    wins = r["extra"]["windows"]
    missing = sum(w.get("z_speech") is None for w in wins)
    details[v] = dict(spans=spans, n=len(wins), missing=missing, auc={})
    offset = 0
    for w, n in zip(wins, window_frame_weights(r).astype(int), strict=True):
        subset = y[offset : offset + n]
        offset += n
        if not len(subset):
            continue
        group = "pos" if subset.all() else ("mixed" if subset.any() else "neg")
        for k in ["z_visual", "z_speech"]:
            if w.get(k) is not None:
                classes[k, group].append(w[k])
    assert offset >= len(y)
assert details.keys() == gt.keys()
proxy = {}
for k in ["z_visual", "z_speech"]:
    ref = np.array(
        [w[k] for r in rows for w in r["extra"]["windows"] if w.get(k) is not None]
    )
    for group in ("pos", "mixed", "neg"):
        z = rank_normal(np.array(classes[k, group]), ref)
        if z.size:
            proxy[k + "_" + group] = dict(n=len(z), mean=z.mean(), sd=z.std())
d = np.array(durations)
summary = dict(
    runs=len(d),
    quantiles=np.percentile(d, [25, 50, 75]).tolist(),
    lt8=int((d < 8).sum()),
    lt16=int((d < 16).sum()),
    speech_missing=sum(x["missing"] for x in details.values()),
    windows=sum(x["n"] for x in details.values()),
    proxy=proxy,
    arms={},
)
for name, p in arms.items():
    pred = load_preds(p / "predictions.jsonl")
    (m,) = [
        r
        for r in json.loads((p / "metrics.json").read_text())["per_dataset"]
        if r["dataset"] == ds
    ]
    stats = defaultdict(list)
    for v, y in gt.items():
        score = within_video_macro({v: y}, {v: pred[v]})[W]
        if score is None:
            continue
        r = details[v]
        r["auc"][name] = score
        stats["all"].append(score)
        stats["short" if min(r["spans"]) < 8 else "long"].append(score)
        stats["no_speech" if r["missing"] == r["n"] else "has_speech"].append(score)
    np.testing.assert_allclose(np.mean(stats["all"]), m[W], atol=1e-12, rtol=0)
    summary["arms"][name] = {}
    for k, s in stats.items():
        x = np.array(s)
        summary["arms"][name][k] = dict(
            n=len(x),
            mean=x.mean(),
            median=np.median(x),
            below=int((x < 0.5 - 1e-12).sum()),
            tie=int((abs(x - 0.5) <= 1e-12).sum()),
        )
    print(name, summary["arms"][name]["all"])
for name, data in [("summary", summary), ("videos", details)]:
    (out / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False))
print("DONE")
