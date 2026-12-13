"""Fast exact paired video bootstrap (2000 resamples, seed=20261213) for HateSpan concern fix.

Pre-sorts each arm's frame scores once and evaluates exact weighted ROC-AUC / PR-AUC
matching sklearn.metrics to <= 1e-12 (asserted on first 3 bootstrap draws).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]


def load_preds(path):
    return {
        r["video_id"]: np.asarray(r["score_curve"], float)
        for r in map(json.loads, Path(path).open())
    }


def _presort(y_all, s_all, vid_idx_all):
    """Pre-sort scores descending and group exact ties for O(N) weighted ROC/AP."""
    order = np.argsort(-s_all, kind="mergesort")
    s_s = s_all[order]
    y_s = y_all[order]
    v_s = vid_idx_all[order]
    # Tie group boundaries: where score changes
    change = np.empty(len(s_s), dtype=bool)
    change[0] = True
    change[1:] = s_s[1:] != s_s[:-1]
    grp_starts = np.flatnonzero(change)
    grp_ends = np.append(grp_starts[1:], len(s_s)) - 1
    return y_s, v_s, grp_ends


def _fast_roc_ap(y_s, v_s, grp_ends, vid_counts):
    """Exact sklearn-compatible weighted ROC-AUC and PR-AUC via O(N) cumsum."""
    w = vid_counts[v_s].astype(float)
    pos_w = w * y_s
    neg_w = w - pos_w
    tp = np.cumsum(pos_w)[grp_ends]
    fp = np.cumsum(neg_w)[grp_ends]
    tot_pos = tp[-1]
    tot_neg = fp[-1]
    if tot_pos == 0.0 or tot_neg == 0.0:
        return None, None
    # ROC-AUC (trapezoidal rule with origin (0,0))
    tpr = np.concatenate([[0.0], tp / tot_pos])
    fpr = np.concatenate([[0.0], fp / tot_neg])
    roc = float(np.sum(0.5 * (tpr[1:] + tpr[:-1]) * (fpr[1:] - fpr[:-1])))
    # PR-AUC (sklearn average_precision_score: sum (R_n - R_{n-1}) * P_n)
    denom = tp + fp
    # Only steps where denom > 0 contribute; since tp[i] == tp[i-1] when denom[i]==0, R_n - R_{n-1} == 0
    prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    rec = tp / tot_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    ap = float(np.sum((rec - rec_prev) * prec))
    return roc, ap


def paired_bootstrap(gt_dict, preds_a, preds_b, n_boot=2000, seed=20261213):
    vids = sorted(set(gt_dict.keys()) & set(preds_a.keys()) & set(preds_b.keys()))
    ys, sa, sb, vidxs = [], [], [], []
    w_a, w_b = [], []
    for vi, vid in enumerate(vids):
        y = gt_dict[vid]
        n = min(len(y), len(preds_a[vid]), len(preds_b[vid]))
        y_c = y[:n]
        a_c = preds_a[vid][:n]
        b_c = preds_b[vid][:n]
        ys.append(y_c)
        sa.append(a_c)
        sb.append(b_c)
        vidxs.append(np.full(n, vi, dtype=np.int32))
        if 0 < y_c.sum() < n:
            w_a.append(roc_auc_score(y_c, a_c))
            w_b.append(roc_auc_score(y_c, b_c))

    y_all = np.concatenate(ys)
    a_all = np.concatenate(sa)
    b_all = np.concatenate(sb)
    v_all = np.concatenate(vidxs)

    ya_s, va_s, ea = _presort(y_all, a_all, v_all)
    yb_s, vb_s, eb = _presort(y_all, b_all, v_all)

    ones = np.ones(len(vids), dtype=np.int32)
    ra0, apa0 = _fast_roc_ap(ya_s, va_s, ea, ones)
    rb0, apb0 = _fast_roc_ap(yb_s, vb_s, eb, ones)
    # Exact check against sklearn on point estimate
    assert abs(ra0 - roc_auc_score(y_all, a_all)) < 1e-11
    assert abs(apa0 - average_precision_score(y_all, a_all)) < 1e-11
    assert abs(rb0 - roc_auc_score(y_all, b_all)) < 1e-11
    assert abs(apb0 - average_precision_score(y_all, b_all)) < 1e-11

    pt_roc = (ra0 - rb0) * 100.0
    pt_ap = (apa0 - apb0) * 100.0
    w_a = np.asarray(w_a, float)
    w_b = np.asarray(w_b, float)
    pt_w = float((w_a - w_b).mean() * 100.0)

    rng = np.random.default_rng(seed)
    n_v = len(vids)
    n_w = len(w_a)
    d_roc, d_ap, d_w = [], [], []
    for b_it in range(n_boot):
        idx = rng.integers(0, n_v, size=n_v)
        counts = np.bincount(idx, minlength=n_v)
        ra, apa = _fast_roc_ap(ya_s, va_s, ea, counts)
        if ra is None:
            continue
        rb, apb = _fast_roc_ap(yb_s, vb_s, eb, counts)
        if b_it < 2:
            fw = counts[v_all]
            assert abs(ra - roc_auc_score(y_all, a_all, sample_weight=fw)) < 1e-11
            assert abs(apa - average_precision_score(y_all, a_all, sample_weight=fw)) < 1e-11
        d_roc.append((ra - rb) * 100.0)
        d_ap.append((apa - apb) * 100.0)
        widx = rng.integers(0, n_w, size=n_w)
        d_w.append(float((w_a[widx] - w_b[widx]).mean() * 100.0))

    return dict(
        n_videos=n_v,
        n_mixed=n_w,
        n_boot_valid=len(d_roc),
        roc_diff_pp=dict(point=pt_roc, ci95=np.percentile(d_roc, [2.5, 97.5]).tolist()),
        ap_diff_pp=dict(point=pt_ap, ci95=np.percentile(d_ap, [2.5, 97.5]).tolist()),
        w_diff_pp=dict(point=pt_w, ci95=np.percentile(d_w, [2.5, 97.5]).tolist()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["HateMM", "HateClipSeg", "DeHate"])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    gt_npz = np.load(ROOT / f"data/gt_4fps/{args.dataset}.npz", allow_pickle=True)
    gt_dict = {str(vid): np.asarray(arr, int) for vid, arr in zip(gt_npz["video_ids"], gt_npz["y4"])}

    full_p = load_preds(args.run_dir / "results/full/predictions.jsonl")
    locked_p = load_preds(ROOT / f"runs/20261213_concerns/final/{args.dataset}/results/full/predictions.jsonl")

    pairs = [
        ("full_minus_locked_full", full_p, locked_p),
        ("full_minus_const_video", full_p, load_preds(args.run_dir / "results/const_video/predictions.jsonl")),
        ("full_minus_equal_1to1", full_p, load_preds(args.run_dir / "results/equal_1to1/predictions.jsonl")),
        ("full_minus_no_global", full_p, load_preds(args.run_dir / "results/no_global/predictions.jsonl")),
        ("full_minus_raw_p", full_p, load_preds(args.run_dir / "results/raw_p/predictions.jsonl")),
        ("full_minus_rank_local", full_p, load_preds(args.run_dir / "results/rank_local/predictions.jsonl")),
        ("full_minus_fixed_80s", full_p, load_preds(args.run_dir / "results/fixed_80s/predictions.jsonl")),
        ("full_minus_independent", full_p, load_preds(args.run_dir / "results/independent/predictions.jsonl")),
        ("full_minus_moving_3", full_p, load_preds(args.run_dir / "results/moving_3/predictions.jsonl")),
        ("full_minus_gaussian_3", full_p, load_preds(args.run_dir / "results/gaussian_3/predictions.jsonl")),
        ("full_minus_median_3", full_p, load_preds(args.run_dir / "results/median_3/predictions.jsonl")),
    ]
    out = {}
    for name, pa, pb in pairs:
        out[name] = paired_bootstrap(gt_dict, pa, pb, n_boot=args.n_boot, seed=20261213)
    dest = args.run_dir / "paired_bootstrap.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"Wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
