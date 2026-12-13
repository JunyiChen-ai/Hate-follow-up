"""Paired comparisons with existing baseline predictions, separate from scoring."""

import json, os, sys, socket
from pathlib import Path
import numpy as np
from bootstrap_ci import ROOT, paired_bootstrap

ds = sys.argv[1]
out = (
    ROOT
    / "runs/20261214_supplement"
    / ("paired_external" if ds == "DeHate" else "paired")
    / ds
)
all_refs = "--all" in sys.argv
prior = out
if all_refs:
    out = ROOT / "runs/20261214_supplement/lf_ci" / ds
print(socket.gethostname(), flush=True)
(out / "run.pid").write_text(str(os.getpid()))
sources = json.loads(
    (
        ROOT / "runs/20261213_reader_q35/independent_latest_baseline/checks.json"
    ).read_text()
)
base = ROOT / "runs/20261113_lf_baselines"
refs = {
    base / f"naive/vlm/{ds}/metrics.json": ["direct"],
    base / f"mars/{ds}/prob/metrics.json": ["MARS"],
}
for group in ("published_fixed", "published_common", "published_all"):
    for row in sources[group].get(ds, []):
        refs.setdefault(Path(row["path"]), []).append(
            [group, row["row"], row["metric"]]
        )
if ds == "DeHate":
    for row in json.loads((base / "gate/gate.json").read_text())["A"]["cells"]:
        if row["dataset"] == ds:
            print(row, flush=True)
            refs.setdefault(Path(row["source"]), []).append(row["metric"])
if all_refs:
    paths = json.loads(
        (prior.parent.parent / "coverage" / ds / "config.json").read_text()
    )["paths"]
    refs = {
        ROOT / p / "metrics.json": [k]
        for k, p in paths.items()
        if k != "fix" and not k.rsplit("_", 1)[-1].isdigit()
    }
    assert len(refs) == 10
(out / "config.json").write_text(
    json.dumps(
        dict(
            dataset=ds,
            source={str(k): v for k, v in refs.items()},
            seed=20261213,
            n=2000,
            code="paired_refs.py 2026-12-14",
        ),
        indent=2,
    )
)
with np.load(ROOT / f"data/gt_4fps/{ds}.npz", allow_pickle=True) as g:
    gt = {
        str(i): y.astype(int)
        for i, y, s in zip(g["video_ids"], g["y4"], g["split"], strict=True)
        if s == "test"
    }


def scores(file):
    p = {}
    for row in map(json.loads, file.with_name("predictions.jsonl").open()):
        if row["dataset"] == ds and row["video_id"] in gt:
            assert row["video_id"] not in p and not row.get("error")
            x = np.asarray(row["score_curve"], float)
            assert np.isfinite(x).all() and x.size
            p[row["video_id"]] = x
    return p


fix = ROOT / f"runs/20261213_hatespan_fix/{ds}/results/full/metrics.json"
a = scores(fix)
assert len(a) == dict(HateMM=215, HateClipSeg=118, DeHate=1151)[ds]
keys = ["frame_ROC_AUC", "frame_PR_AUC", "within_video_macro_ROC_AUC"]


def point(path):
    (rec,) = [
        r for r in json.loads(path.read_text())["per_dataset"] if r["dataset"] == ds
    ]
    return np.array([rec[k] for k in keys]) * 100


for i, (path, names) in enumerate(refs.items()):
    b = scores(path)
    assert b.keys() == a.keys(), path
    cut = [v for v in a if min(len(b[v]), len(gt[v])) != min(len(a[v]), len(gt[v]))]
    print(i, path, "different lengths", len(cut), flush=True)
    result = paired_bootstrap(gt, a, b)
    diff = np.array([result[k + "_diff_pp"]["point"] for k in ["roc", "ap", "w"]])
    if not cut:
        np.testing.assert_allclose(diff, point(fix) - point(path), rtol=0, atol=1e-8)
    (out / f"pair_{i}.json").write_text(
        json.dumps(
            dict(metrics=str(path), reference=names, cut=cut, paired=result), indent=2
        )
    )
print("DONE")
