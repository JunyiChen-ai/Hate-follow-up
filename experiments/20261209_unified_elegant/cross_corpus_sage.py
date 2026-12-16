#!/usr/bin/env python3
"""Cross-corpus pure inference for saved SAGE checkpoints (3 seeds x 9 src->tgt pairs).

No retraining. For each target dataset, runs SAGE's frozen encoders ONCE per test window,
and scores with all 9 checkpoints (3 source corpora x 3 seeds) in the same pass!
Evaluates on 4 fps GT via src/eval/evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import os
from export_transfer import directory, save
EXPORT = os.environ.get("EXPORT_TRANSFER") == "1"
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/20261008_baselines/detwin"))
sys.path.insert(0, str(ROOT / "experiments/20261008_baselines/sage"))
import common as C  # noqa: E402
from sage_run import Encoders, WIN_DIR, load_config, no_attention_weights  # noqa: E402
from src.eval.evaluate import pooled, within_video_macro  # noqa: E402

DATASETS = ("HateMM", "HateClipSeg", "DeHate")
SEEDS = (234, 2025, 3407)
FPS = 4.0


def load_gt(dataset: str) -> dict[str, np.ndarray]:
    gt = np.load(ROOT / f"data/gt_4fps/{dataset}.npz", allow_pickle=True)
    return {
        str(v): np.asarray(gt["y4"][i], dtype=np.int8)
        for i, v in enumerate(gt["video_ids"])
        if str(gt["split"][i]) == "test"
    }


def upsample_win8_to_4fps(win_scores: list[float], n_frames: int) -> np.ndarray:
    a = np.asarray(win_scores, dtype=float)
    idx = np.clip((((np.arange(n_frames) + 0.5) / FPS) // 8.0).astype(int), 0, len(a) - 1)
    return a[idx]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    out_dir = directory("sage") if EXPORT else ROOT / "runs/20261209_unified_elegant/cross_corpus_weaksup"
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ROOT / "third_party/SAGE/model"))
    from Sage import SAGE  # noqa: E402

    cfg = load_config()
    cfg["device"] = args.device
    enc = Encoders(cfg, args.device)

    # Load all 9 SAGE checkpoints (3 source corpora x 3 seeds)
    models = {}
    for src in DATASETS:
        for s in SEEDS:
            ck_path = ROOT / "runs/20261008_baselines/sage" / src / f"seed{s}" / "sage_best_model.pth"
            m = no_attention_weights(SAGE(cfg["model"]).to(args.device))
            ck = torch.load(ck_path, map_location=args.device, weights_only=False)
            m.load_state_dict(ck["model_state_dict"])
            m.eval()
            models[(src, s)] = m
    print(f"Loaded {len(models)} SAGE checkpoints on {args.device}", flush=True)

    t0 = time.perf_counter()
    results = {}
    for tgt in DATASETS:
        gt = load_gt(tgt)
        test = C.load_split(tgt)["test"]
        dur = {x["video_id"]: float(x["duration"]) for x in test}
        segs = C.load_asr(tgt, dur)
        # Collect window scores for all (src, seed) in one pass over tgt
        win_scores = {(src, s): {} for src in DATASETS for s in SEEDS}
        t_ds = time.perf_counter()
        for k, x in enumerate(test):
            v = x["video_id"]
            meta = json.loads((WIN_DIR / tgt / f"{v}.json").read_text())
            warr = np.load(WIN_DIR / tgt / f"{v}.npy", mmap_mode="r")
            wave = C.load_wav(C.wav_path(tgt, v))
            wins = C.windows(dur[v])
            ok_w = [j for j, okj in enumerate(meta["window_ok"]) if okj]
            sc = {key: [None] * len(wins) for key in models}
            for i0 in range(0, len(ok_w), args.batch):
                js = ok_w[i0 : i0 + args.batch]
                frames = [torch.from_numpy(np.array(warr[j])) for j in js]
                vfe = enc.vision(frames, train=False)
                tfe = enc.texts([C.window_text(segs.get(v, []), *wins[j]) for j in js])
                afe = torch.stack([
                    enc.audio_from_wave(
                        None if wave is None else wave[int(round(wins[j][0] * 16000)) : int(round(wins[j][1] * 16000))]
                    )
                    for j in js
                ])
                for key, m in models.items():
                    _, _, _, lf, _, _ = m(tfe, afe, vfe)
                    p = torch.softmax(lf.float(), 1)[:, 1].tolist()
                    for j, pj in zip(js, p):
                        sc[key][j] = pj
            for key in models:
                for j in range(len(wins)):
                    if sc[key][j] is None and j > 0 and sc[key][j - 1] is not None:
                        sc[key][j] = sc[key][j - 1]
                if not any(z is None for z in sc[key]):
                    win_scores[key][v] = sc[key]
            if (k + 1) % 50 == 0 or (k + 1) == len(test):
                print(f"  SAGE tgt={tgt} {k+1}/{len(test)} ({time.perf_counter()-t_ds:.0f}s)", flush=True)

        for src in DATASETS:
            seed_metrics = []
            for s in SEEDS:
                ws = win_scores[(src, s)]
                preds = {v: upsample_win8_to_4fps(ws[v], len(gt[v])) for v in sorted(set(gt) & set(ws))}
                if EXPORT: save("sage",src,tgt,s,preds)
                p_res = pooled(gt, preds)
                w_res = within_video_macro(gt, preds)
                seed_metrics.append((
                    p_res["frame_ROC_AUC"] * 100.0,
                    p_res["frame_PR_AUC"] * 100.0,
                    w_res["within_video_macro_ROC_AUC"] * 100.0,
                ))
            mean_m = tuple(float(np.mean([x[i] for x in seed_metrics])) for i in range(3))
            results[f"{src}->{tgt}"] = {"mean": mean_m, "seeds": seed_metrics}
            print(f"  SAGE {src:11s} -> {tgt:11s}: {mean_m[0]:.1f} / {mean_m[1]:.1f} / {mean_m[2]:.1f}", flush=True)

    cross_keys = [f"{s}->{t}" for s in DATASETS for t in DATASETS if s != t]
    in_keys = [f"{s}->{s}" for s in DATASETS]
    summary = {
        "SAGE": {
            "in_domain_avg": tuple(float(np.mean([results[k]["mean"][i] for k in in_keys])) for i in range(3)),
            "cross_corpus_avg": tuple(float(np.mean([results[k]["mean"][i] for k in cross_keys])) for i in range(3)),
            "pairs": results,
        },
        "elapsed_s": time.perf_counter() - t0,
    }
    (out_dir / "sage_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    ia = summary["SAGE"]["in_domain_avg"]
    ca = summary["SAGE"]["cross_corpus_avg"]
    print(f"\n=== SAGE SUMMARY | In-Domain: {ia[0]:.1f}/{ia[1]:.1f}/{ia[2]:.1f} | Cross-Corpus (6 dir): {ca[0]:.1f}/{ca[1]:.1f}/{ca[2]:.1f} ===")
    print(f"SAGE_CROSS_DONE in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
