"""HateSpan core-module concern fix: MoM lag-1 persistence + physical frame-budget weighting + zero-mean posterior deviation.

Scoring loads ONLY frozen Qwen3-VL-8B Reader predictions (zero GT, zero labels).
Canonical 4 fps evaluation and paired bootstrap are separate CLIs.
"""
import argparse
import json
import math
import os
import shutil
import socket
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.special import logsumexp
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/20261209_unified_elegant/iter1a_unified_verdict/main"
GLOBAL_FRAME_BUDGET = 20.0
LOCAL_FPS = 0.5


def upsample(r, values):
    t = (np.arange(max(1, math.floor(r["duration"] * 4))) + 0.5) / 4.0
    y = np.zeros(len(t), float)
    counts = np.zeros(len(t), int)
    for w, v in zip(r["extra"]["windows"], values, strict=True):
        sel = (t >= w["start"]) & (t < w["end"])
        y[sel] = v
        counts[sel] += 1
    assert (counts == 1).all() and np.isfinite(y).all()
    return y


def window_frame_weights(r):
    t = (np.arange(max(1, math.floor(r["duration"] * 4))) + 0.5) / 4.0
    wts = np.array(
        [int(((t >= w["start"]) & (t < w["end"])).sum()) for w in r["extra"]["windows"]],
        dtype=float,
    )
    assert wts.sum() == len(t) and (wts >= 0).all()
    return wts


def rank_normal(vals, ref):
    ref_s = np.sort(ref)
    lo = np.searchsorted(ref_s, vals, side="left")
    hi = np.searchsorted(ref_s, vals, side="right")
    u = (0.5 * (lo + hi) + 0.5) / (len(ref_s) + 1.0)
    return norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6))


def pooled_lag1_autocorr(seqs):
    xs, ys = [], []
    for s in seqs:
        ok = np.isfinite(s)
        for t in range(len(s) - 1):
            if ok[t] and ok[t + 1]:
                xs.append(s[t])
                ys.append(s[t + 1])
    assert len(xs) >= 2
    r = float(np.corrcoef(xs, ys)[0, 1])
    return float(np.clip(r, 0.0, 0.99))


def hmm_symmetric_1chain(ll_neg, ll_pos, lam):
    """Exact log-domain forward-backward for symmetric 2-state Markov chain with lag-1 autocorr lam."""
    T = len(ll_pos)
    p_stay = 0.5 * (1.0 + lam)
    p_switch = 0.5 * (1.0 - lam)
    logA = np.log(np.maximum([[p_stay, p_switch], [p_switch, p_stay]], 1e-300))
    logpi = np.log([0.5, 0.5])
    E = np.stack([ll_neg, ll_pos], axis=-1)
    la = np.zeros((T, 2), float)
    la[0] = logpi + E[0]
    for t in range(1, T):
        la[t] = E[t] + logsumexp(la[t - 1, :, None] + logA, axis=0)
    logZ = logsumexp(la[-1])
    lb = np.zeros((T, 2), float)
    for t in range(T - 2, -1, -1):
        lb[t] = logsumexp(logA + E[t + 1][None, :] + lb[t + 1][None, :], axis=1)
    logg = la + lb - logZ
    return logg[:, 1], logg[:, 0]


def decode_video_or(zv_rn, zs_rn, lam_v, lam_s):
    """Two independent symmetric modality chains combined via noisy-OR."""
    ok_s = np.isfinite(zs_rn)
    llv1 = -0.5 * (zv_rn - 1.0) ** 2
    llv0 = -0.5 * (zv_rn + 1.0) ** 2
    zs_safe = np.where(ok_s, zs_rn, 0.0)
    lls1 = np.where(ok_s, -0.5 * (zs_safe - 1.0) ** 2, 0.0)
    lls0 = np.where(ok_s, -0.5 * (zs_safe + 1.0) ** 2, 0.0)
    lpv1, lpv0 = hmm_symmetric_1chain(llv0, llv1, lam_v)
    lps1, lps0 = hmm_symmetric_1chain(lls0, lls1, lam_s)
    lp_or = np.logaddexp(lpv1, lpv0 + lps1)
    return np.exp(lp_or)


def centered_rank(p):
    if len(p) <= 1:
        return np.zeros_like(p, float)
    # Average-tie midrank in [-0.5, +0.5]
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), float)
    sorted_p = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        avg_r = 0.5 * (i + j)
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks / (len(p) - 1.0) - 0.5


def zero_mean_deviation(p, frame_wts):
    mean_p = float(np.dot(p, frame_wts) / frame_wts.sum())
    return p - mean_p


def load_source(dataset):
    if dataset == "DeHate":
        # External DeHate cache uses the standard unified reader output
        src_dir = ROOT / "runs/20261209_unified_elegant/iter1a_unified_verdict/DeHate"
    else:
        src_dir = SOURCE
    cfg = json.loads((src_dir / "config.json").read_text())
    assert cfg["model"] == "Qwen/Qwen3-VL-8B-Instruct"
    rows = sorted(
        [
            r
            for r in map(json.loads, (src_dir / "predictions.jsonl").open())
            if r["dataset"] == dataset and not r.get("error")
        ],
        key=lambda r: r["video_id"],
    )
    assert len(rows) == len({r["video_id"] for r in rows})
    expected = {"HateMM": 215, "HateClipSeg": 118, "DeHate": 1341}
    assert len(rows) == expected[dataset], f"Expected {expected[dataset]}, got {len(rows)}"
    return rows, src_dir, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["HateMM", "HateClipSeg", "DeHate"])
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    assert set(p.name for p in out.iterdir()) <= {"run.log", "launcher.pid"}, "Refuse existing output"
    print(socket.gethostname(), flush=True)
    (out / "run.pid").write_text(str(os.getpid()))
    started = time.perf_counter()

    rows, src_dir, src_cfg = load_source(args.dataset)
    vs_raw = [np.array([w["z_visual"] for w in r["extra"]["windows"]], float) for r in rows]
    ss_raw = [
        np.array([w["z_speech"] if w.get("z_speech") is not None else np.nan for w in r["extra"]["windows"]], float)
        for r in rows
    ]
    gs = np.array([float(r["extra"]["z_video"]) for r in rows], float)
    assert all(np.isfinite(v).all() for v in vs_raw) and np.isfinite(gs).all()

    all_v = np.concatenate(vs_raw)
    all_s = np.concatenate([s[np.isfinite(s)] for s in ss_raw])
    vs_rn = [rank_normal(v, all_v) for v in vs_raw]
    ss_rn = [
        np.where(np.isfinite(s), rank_normal(np.where(np.isfinite(s), s, 0.0), all_s), np.nan)
        for s in ss_raw
    ]

    # Component A: unlabeled modality-specific lag-1 autocorrelation persistence
    lam_v = pooled_lag1_autocorr(vs_raw)
    lam_s = pooled_lag1_autocorr(ss_raw)

    # Component B: physical frame-budget precision weighting
    zmax_means = np.array(
        [np.where(np.isfinite(s), np.maximum(v, s), v).mean() for v, s in zip(vs_raw, ss_raw, strict=True)],
        float,
    )
    zm_z = (zmax_means - zmax_means.mean()) / max(float(zmax_means.std()), 1e-12)
    g_z = (gs - gs.mean()) / max(float(gs.std()), 1e-12)
    b_loc = np.array([LOCAL_FPS * float(r["duration"]) for r in rows], float)
    mu_budget = (b_loc * zm_z + GLOBAL_FRAME_BUDGET * g_z) / (b_loc + GLOBAL_FRAME_BUDGET)
    mu_equal = 0.5 * (zm_z + g_z)

    cfg = dict(
        host=socket.gethostname(),
        source=str(src_dir),
        model=src_cfg["model"],
        dataset=args.dataset,
        n_videos=len(rows),
        code="experiments/20261213_hatespan_fix/run.py 2026-12-13",
        lam_v=lam_v,
        lam_s=lam_s,
        stay_v=0.5 * (1.0 + lam_v),
        stay_s=0.5 * (1.0 + lam_s),
        global_frame_budget=GLOBAL_FRAME_BUDGET,
        local_fps=LOCAL_FPS,
        development_selected=True,
        GT_in_scoring=False,
        reader_frozen=True,
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "code_snapshot").mkdir()
    for name in ["run.py", "README.md"]:
        shutil.copy2(Path(__file__).parent / name, out / "code_snapshot" / name)

    arm_names = [
        "full",
        "const_video",
        "equal_1to1",
        "no_global",
        "rank_local",
        "raw_p",
        "fixed_80s",
        "independent",
        "moving_3",
        "gaussian_3",
        "median_3",
    ]
    all_scores = {name: [] for name in arm_names}

    for i, (r, zv, zs) in enumerate(zip(rows, vs_rn, ss_rn, strict=True)):
        fw = window_frame_weights(r)
        p_mom = decode_video_or(zv, zs, lam_v, lam_s)
        p_80 = decode_video_or(zv, zs, 0.80, 0.80)
        p_ind = decode_video_or(zv, zs, 0.0, 0.0)

        p_mov3 = uniform_filter1d(p_ind, size=3, mode="nearest")
        p_gau3 = gaussian_filter1d(p_ind, sigma=1.0, radius=3, mode="nearest")
        p_med3 = median_filter(p_ind, size=3, mode="nearest")

        dp_mom = zero_mean_deviation(p_mom, fw)
        all_scores["full"].append(mu_budget[i] + dp_mom)
        all_scores["const_video"].append(np.full(len(p_mom), mu_budget[i]))
        all_scores["equal_1to1"].append(mu_equal[i] + dp_mom)
        all_scores["no_global"].append(zm_z[i] + dp_mom)
        all_scores["rank_local"].append(mu_budget[i] + centered_rank(p_mom))
        all_scores["raw_p"].append(p_mom)
        all_scores["fixed_80s"].append(mu_budget[i] + zero_mean_deviation(p_80, fw))
        all_scores["independent"].append(mu_budget[i] + zero_mean_deviation(p_ind, fw))
        all_scores["moving_3"].append(mu_budget[i] + zero_mean_deviation(p_mov3, fw))
        all_scores["gaussian_3"].append(mu_budget[i] + zero_mean_deviation(p_gau3, fw))
        all_scores["median_3"].append(mu_budget[i] + zero_mean_deviation(p_med3, fw))

    for name, ss in all_scores.items():
        dest = out / "results" / name
        dest.mkdir(parents=True, exist_ok=False)
        with (dest / "predictions.jsonl").open("x") as f:
            for r, s in zip(rows, ss, strict=True):
                curve = upsample(r, s)
                f.write(
                    json.dumps(
                        dict(
                            method="hatespan_fix_" + name,
                            dataset=r["dataset"],
                            video_id=r["video_id"],
                            duration=r["duration"],
                            score_curve=curve.tolist(),
                            intervals=[],
                        )
                    )
                    + "\n"
                )

    (out / "cost.json").write_text(
        json.dumps(
            dict(
                host=socket.gethostname(),
                seconds=time.perf_counter() - started,
                new_GPU_seconds=0,
                new_model_calls=0,
                original_reader_cost_retained=True,
            ),
            indent=2,
        )
    )
    print("SCORING_DONE", flush=True)


if __name__ == "__main__":
    main()
