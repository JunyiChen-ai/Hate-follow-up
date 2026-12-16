"""Retain the three old ablation questions compatible with the new architecture."""

import os, sys, json, socket
import numpy as np
from run import (
    ROOT,
    load_source,
    rank_normal,
    pooled_lag1_autocorr,
    hmm_symmetric_1chain,
    window_frame_weights,
    zero_mean_deviation,
    upsample,
    LOCAL_FPS,
    GLOBAL_FRAME_BUDGET,
)
from supplement import score, write, zscore

ds = sys.argv[1]
out = ROOT / "runs/20261216_freeze/controls" / ds
print(socket.gethostname(), flush=True)
(out / "run.pid").write_text(str(os.getpid()))
rows, src, _ = load_source(ds)
base, _ = score(rows, controls=True)
vs = [np.array([w["z_visual"] for w in r["extra"]["windows"]]) for r in rows]
ss = [np.array([w.get("z_speech") for w in r["extra"]["windows"]], float) for r in rows]
vref = np.concatenate(vs)
sref = np.concatenate([s[np.isfinite(s)] for s in ss])
# Pool valid within-chain adjacent pairs only, never concatenate across videos or modalities.
lag = pooled_lag1_autocorr(vs + ss)
means = zscore(
    [np.nanmean(np.stack([v, s]), axis=0).mean() for v, s in zip(vs, ss, strict=True)]
)
scale = float(
    np.std(
        np.concatenate(
            [upsample(r, d) for r, d in zip(rows, base["local_only"], strict=True)]
        )
    )
)
assert scale > 0
arms = {k: [] for k in ["full", "shared_chain", "mean_key", "unbounded"]}
for i, r in enumerate(rows):
    arms["full"].append(base["full"][i])
    key = base["lambda_0"][i]
    delta = base["local_only"][i]
    b = r["duration"] * LOCAL_FPS
    arms["mean_key"].append(
        (GLOBAL_FRAME_BUDGET * base["global_only"][i] + b * means[i])
        / (GLOBAL_FRAME_BUDGET + b)
        + delta
    )
    arms["unbounded"].append(key + delta / scale)
    v = rank_normal(vs[i], vref)
    ok = np.isfinite(ss[i])
    s = rank_normal(np.where(ok, ss[i], 0), sref)
    ll = [-0.5 * ((v - c) ** 2 + np.where(ok, (s - c) ** 2, 0)) for c in (-1, 1)]
    logp, _ = hmm_symmetric_1chain(*ll, lag)
    arms["shared_chain"].append(
        key + zero_mean_deviation(np.exp(logp), window_frame_weights(r))
    )
cfg = dict(
    dataset=ds,
    source=str(src),
    shared_lag=lag,
    scale=scale,
    arms=write(out, rows, arms),
    gt_read=False,
    code="freeze_controls.py 2026-12-16",
)
(out / "config.json").write_text(json.dumps(cfg, indent=2))
print("SCORING_DONE")
