"""Export numeric inputs for existing qualitative examples without touching artwork."""

import os, sys, socket, csv, json
import numpy as np
from run import (
    ROOT,
    load_source,
    rank_normal,
    pooled_lag1_autocorr,
    upsample,
)
from supplement import decode, OUT

sys.path.insert(0, str(ROOT))
from src.eval.evaluate import binary_intervals, within_video_macro

d = ROOT / "runs/20261216_freeze/cases"
d.mkdir(parents=True, exist_ok=True)
print(socket.gethostname())
(d / "run.pid").write_text(str(os.getpid()))
panel = {
    "HateMM": [
        "hate_video_360",
        "hate_video_300",
        "hate_video_71",
        "non_hate_video_290",
        "hate_video_375",
        "non_hate_video_572",
    ],
    "HateClipSeg": ["bit_zsfmIGKVw4JU"],
}
summary = []
sources = {}
for ds, ids in panel.items():
    rows, src, _ = load_source(ds)
    vs = [np.array([w["z_visual"] for w in r["extra"]["windows"]]) for r in rows]
    ss = [
        np.array([w.get("z_speech") for w in r["extra"]["windows"]], float)
        for r in rows
    ]
    vref = np.concatenate(vs)
    sref = np.concatenate([s[np.isfinite(s)] for s in ss])
    lv = pooled_lag1_autocorr(vs)
    ls = pooled_lag1_autocorr(ss)
    srcs = json.loads((OUT / "coverage" / ds / "config.json").read_text())["paths"]
    paths = {
        name: ROOT / srcs[name]
        for name in [
            "fix",
            "direct",
            "AnyAnomaly",
            "multihateloc_234",
            "multihateloc_2025",
            "multihateloc_3407",
        ]
    }
    paths["local_joint"] = OUT / "backbone" / ds / "results/q3vl-8b_local_joint"
    paths["posterior"] = OUT / "cpu" / ds / "results/raw_p"
    paths["independent"] = (
        ROOT / "runs/20261213_hatespan_fix" / ds / "results/independent"
    )
    sources[ds] = {k: str(p / "predictions.jsonl") for k, p in paths.items()}
    preds = {
        k: {
            r["video_id"]: np.asarray(r["score_curve"])
            for r in map(json.loads, (p / "predictions.jsonl").open())
            if r["video_id"] in ids and r["dataset"] == ds
        }
        for k, p in paths.items()
    }
    with np.load(ROOT / f"data/gt_4fps/{ds}.npz", allow_pickle=True) as g:
        gt = {
            str(i): np.array(y)
            for i, y, s in zip(g["video_ids"], g["y4"], g["split"], strict=True)
            if s == "test" and i in ids
        }
    for r, v, s in zip(rows, vs, ss, strict=True):
        i = r["video_id"]
        if i not in ids:
            continue
        zv = rank_normal(v, vref)
        zs = np.full_like(s, np.nan)
        ok = np.isfinite(s)
        zs[ok] = rank_normal(s[ok], sref)

        def parts(a, b):
            x, x0 = decode(zv, a, 1.0)
            y, _ = decode(zs, b, 1.0)
            return np.exp(x), np.exp(y), np.exp(np.logaddexp(x, x0 + y))

        pv, ps, po = parts(lv, ls)
        _, _, pi = parts(0.0, 0.0)
        n = len(gt[i])
        curves = {k: t[i][:n] for k, t in preds.items()}
        for name, w in [
            ("visual", pv),
            ("speech", ps),
            ("no_coupling_p", pi),
            ("z_visual", v),
            ("z_speech", s),
        ]:
            if name == "z_speech":
                x = upsample(r, np.nan_to_num(w))
                x[upsample(r, np.isfinite(w).astype(float)) == 0] = np.nan
                curves[name] = x[:n]
            else:
                curves[name] = upsample(r, w)[:n]
        np.testing.assert_allclose(
            upsample(r, po)[:n], curves["posterior"], atol=1e-12, rtol=0
        )
        assert np.std(curves["independent"] - curves["no_coupling_p"]) < 1e-10
        assert np.std(curves["fix"] - curves["posterior"]) < 1e-10
        with (d / (i + ".csv")).open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "gt", *curves])
            writer.writerows(
                zip((np.arange(n) + 0.5) / 4, gt[i], *curves.values(), strict=True)
            )
        au = {
            k: within_video_macro({i: gt[i]}, {i: c})["within_video_macro_ROC_AUC"]
            for k, c in curves.items()
            if not k.startswith("z_")
        }
        summary.append(
            dict(
                dataset=ds,
                video=i,
                duration=r["duration"],
                spans=binary_intervals(gt[i]),
                verdict=r["extra"]["z_video"],
                W=au,
            )
        )
        print(
            i,
            {
                k: round(v * 100, 2) if v is not None else None
                for k, v in au.items()
                if k in ["fix", "visual", "speech", "independent"]
            },
        )
assert len(summary) == 7
(d / "config.json").write_text(
    json.dumps(
        dict(code="freeze_cases.py 2026-12-16", inputs=sources, gt="data/gt_4fps"),
        indent=2,
    )
)
(d / "summary.json").write_text(json.dumps(summary, indent=2))
print("DONE")
