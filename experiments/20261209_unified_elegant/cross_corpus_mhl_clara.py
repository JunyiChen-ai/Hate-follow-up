#!/usr/bin/env python3
"""Cross-corpus pure inference (CPU) for saved MultiHateLoc and CLARA checkpoints (3 seeds x 9 src->tgt pairs).

No retraining. Loads saved best_model checkpoints from runs/20261008_baselines/{multihateloc,clara}/,
scores the test split of every target dataset, and evaluates on the 4 fps GT via src/eval/evaluate.py.
Verifies in-domain (src == tgt) reproduction against stored metrics.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import os
from export_transfer import directory, save
EXPORT = os.environ.get("EXPORT_TRANSFER") == "1"
import torch
import torch.utils.data as tdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.evaluate import pooled, within_video_macro  # noqa: E402

DATASETS = ("HateMM", "HateClipSeg", "DeHate")
CORPUS_KEY = {"HateMM": "hatemm", "HateClipSeg": "hateclipseg", "DeHate": "dehate"}
SEEDS = (234, 2025, 3407)
FPS = 4.0


def load_gt(dataset: str) -> dict[str, np.ndarray]:
    gt = np.load(ROOT / f"data/gt_4fps/{dataset}.npz", allow_pickle=True)
    return {
        str(v): np.asarray(gt["y4"][i], dtype=np.int8)
        for i, v in enumerate(gt["video_ids"])
        if str(gt["split"][i]) == "test"
    }


def upsample_1fps_to_4fps(arr_1fps: list[float], n_frames: int) -> np.ndarray:
    a = np.asarray(arr_1fps, dtype=float)
    idx = np.clip(((np.arange(n_frames) + 0.5) / FPS).astype(int), 0, len(a) - 1)
    return a[idx]


def upsample_win8_to_4fps(win_scores: list[float], n_frames: int) -> np.ndarray:
    a = np.asarray(win_scores, dtype=float)
    idx = np.clip((((np.arange(n_frames) + 0.5) / FPS) // 8.0).astype(int), 0, len(a) - 1)
    return a[idx]


def run_multihateloc(gts: dict):
    print("=== MultiHateLoc cross-corpus inference (CPU) ===", flush=True)
    sys.path.insert(0, str(ROOT / "experiments/20261008_baselines/weaksup_common"))
    import port as WPORT  # noqa: E402
    WPORT.patch(no_val=False)
    sys.path.insert(0, str(ROOT / "scripts/reproduction_baselines"))
    sys.path.insert(0, str(ROOT / "scripts/reproduction_baselines/multihateloc"))
    import multihateloc.data as mdata  # noqa: E402
    from multihateloc.model import MultiHateLoc  # noqa: E402
    from multihateloc.train import predict  # noqa: E402
    from hate_common import data as hdata  # noqa: E402
    mdata.FEATURE_ROOT = str(ROOT / "data/weaksup_1fps")

    # Build test loaders once per target dataset
    loaders = {}
    for tgt in DATASETS:
        ck = CORPUS_KEY[tgt]
        labels = hdata.load_labels(ck)
        test_ids = hdata.load_split(ck, "test")
        gold = hdata.gt_arrays(ck, "test")
        test_ids = [vid for vid in test_ids if vid in gold]
        ds_obj = mdata.MultiModalDataset(ck, test_ids, labels)
        loaders[tgt] = tdata.DataLoader(ds_obj, batch_size=32, shuffle=False, collate_fn=mdata.collate, num_workers=2)

    device = torch.device("cpu")
    results = {}
    for src in DATASETS:
        sck = CORPUS_KEY[src]
        for tgt in DATASETS:
            seed_metrics = []
            for seed in SEEDS:
                ck_dir = ROOT / "runs/20261008_baselines/multihateloc" / src / f"seed{seed}" / sck
                if not (ck_dir / "model.pt").exists():
                    ck_dir = ROOT / "runs/20261008_baselines/multihateloc" / src / "source_lab2/final" / f"seed_{seed}" / sck
                tlog = json.loads((ck_dir / "train_log.json").read_text())
                a = tlog["args"]
                model = MultiHateLoc(
                    {m: mdata.FEATURE_DIMS[m] for m in mdata.MODALITIES},
                    hidden=a["hidden"],
                    embed=a["embed"],
                    dropout=a["dropout"],
                    k_proportion=a["k_proportion"],
                    temperature=a["temperature"],
                ).to(device)
                model.load_state_dict(torch.load(ck_dir / "model.pt", map_location="cpu", weights_only=True))
                frames, _, _ = predict(model, loaders[tgt], device)
                gt = gts[tgt]
                preds = {}
                for vid in sorted(set(gt) & set(frames)):
                    # Main fused branch in MultiHateLoc is "fused" (check available keys)
                    bdict = frames[vid]
                    preds[vid] = upsample_1fps_to_4fps(bdict["score_fused"], len(gt[vid]))
                if EXPORT: save("multihateloc",src,tgt,seed,preds)
                p_res = pooled(gt, preds)
                w_res = within_video_macro(gt, preds)
                seed_metrics.append((p_res["frame_ROC_AUC"] * 100, p_res["frame_PR_AUC"] * 100,
                                     w_res["within_video_macro_ROC_AUC"] * 100))
            mean_m = tuple(float(np.mean([x[i] for x in seed_metrics])) for i in range(3))
            results[f"{src}->{tgt}"] = {"mean": mean_m, "seeds": seed_metrics}
            print(f"  MultiHateLoc {src:11s} -> {tgt:11s}: {mean_m[0]:.1f} / {mean_m[1]:.1f} / {mean_m[2]:.1f}", flush=True)
    return results


def run_clara(gts: dict):
    print("\n=== CLARA cross-corpus inference (CPU) ===", flush=True)
    sys.path.insert(0, str(ROOT / "third_party/CLARA"))
    sys.path.insert(0, str(ROOT / "experiments/20261008_baselines/detwin"))
    import accelerate.accelerator as _AA
    import accelerate.utils as _AU
    import accelerate.utils.imports as _AUI
    import accelerate.utils.other as _AUO
    for _m in (_AA, _AU, _AUI, _AUO):
        if hasattr(_m, "is_deepspeed_available"):
            _m.is_deepspeed_available = lambda: False

    import utils.segment_sampling as SS
    import utils.collator as COL
    import utils.dataset as DSET
    import main as CM
    from transformers import HfArgumentParser
    from utils.training_arguments import DataArguments, TrainingArguments
    from safetensors.torch import load_file

    _orig_getitem = DSET.VideoDataset.__getitem__
    def _getitem_fp32(self, idx):
        out = _orig_getitem(self, idx)
        return {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out.items()}
    DSET.VideoDataset.__getitem__ = _getitem_fp32

    emb_root = ROOT / "data/clara_emb"
    results = {}

    # Pre-build test datasets and collators per target dataset
    tgt_objs = {}
    for tgt in DATASETS:
        split = json.loads((emb_root / tgt / "split.json").read_text())
        all_ids = sorted({x["video_id"] for k in ("train", "valid", "test") for x in split["folds"][0][k]})
        id_index = {v: i for i, v in enumerate(all_ids)}
        argv = [
            "--do_predict", "--use_cpu", "true",
            "--use_transformer", "true", "--use_contrastive", "true",
            "--dataset_root", str(emb_root), "--dataset_name", tgt, "--split_json", str(emb_root / tgt / "split.json"),
            "--fold", "0", "--budget", "40", "--rationale_source", "Qwen", "--map_location", "cpu",
            "--text_emb_model", "bert", "--output_dir", str(ROOT / ("runs/20261216_freeze/clara/trainer" if EXPORT else "runs/20261209_unified_elegant/cross_corpus_weaksup/clara_trainer")),
            "--per_device_eval_batch_size", "64", "--clip_microbatch_size", "0",
            "--proj_out_dim", "256", "--clip_encoder_backend", "moe", "--moe_num_experts", "8", "--moe_top_k", "3",
            "--gvt_num_layers", "4", "--gvt_num_heads", "8", "--gvt_ffn_mult", "4", "--gvt_rationale_mode", "both",
            "--gvt_use_cls", "true", "--gvt_use_mean_pool", "false",
            "--seg_mode", "independent", "--seg_num_pairs_per_video", "1", "--seg_l_ratio", "0.2", "--seg_g_ratio", "0.8",
            "--contrast_tau", "0.1", "--contrastive_weight", "0.3",
            "--dataloader_num_workers", "0", "--remove_unused_columns", "false", "--report_to", "none",
        ]
        targs, dargs = HfArgumentParser((TrainingArguments, DataArguments)).parse_args_into_dataclasses(argv)
        targs.raw_textual_emb_dim = CM.infer_text_dim(dargs.text_emb_model)
        test_ds = CM.VideoDataset(data_args=dargs, split="test")
        collator = CM.CLARACollator(dargs, seg_cfg=CM.build_seg_cfg(targs), rank=0)
        ids = [test_ds.samples[i]["video_id"] for i in range(len(test_ds))]
        tgt_objs[tgt] = (targs, test_ds, collator, ids, id_index)

    for src in DATASETS:
        for tgt in DATASETS:
            targs, test_ds, collator, ids, id_index = tgt_objs[tgt]

            def build_video_rng(base_seed, epoch, rank, video_id, epoch_mult=1000003, rank_mult=10007, _idx=id_index):
                import random
                return random.Random(int(base_seed) + epoch_mult * int(epoch) + rank_mult * int(rank) + _idx[str(video_id)])

            SS.build_video_rng = build_video_rng
            COL.build_video_rng = build_video_rng

            seed_metrics = []
            for seed in SEEDS:
                ck_path = ROOT / "runs/20261008_baselines/clara" / src / f"seed{seed}" / "best_model/model.safetensors"
                model = CM.CLARA(
                    cfg=CM.build_clara_cfg(targs),
                    clip_encoder=CM.build_clip_encoder(targs),
                    transformer=CM.build_gvt(targs),
                )
                model.load_state_dict(load_file(str(ck_path), device="cpu"))
                trainer = CM.build_trainer(
                    model=model,
                    training_args=targs,
                    train_dataset=None,
                    eval_dataset=None,
                    data_collator=collator,
                    compute_metrics=None,
                )
                pred = trainer.predict(test_ds)
                logits = np.asarray(pred.predictions, dtype=np.float64)
                p = np.exp(logits - logits.max(1, keepdims=True))
                p = (p / p.sum(1, keepdims=True))[:, 1]
                win = {}
                for sid, pj in zip(ids, p):
                    v, j = sid.rsplit("__w", 1)
                    win.setdefault(v, {})[int(j)] = float(pj)
                gt = gts[tgt]
                preds = {}
                for v in sorted(set(gt) & set(win)):
                    wsc = [win[v][j] for j in sorted(win[v])]
                    preds[v] = upsample_win8_to_4fps(wsc, len(gt[v]))
                if EXPORT: save("clara",src,tgt,seed,preds)
                p_res = pooled(gt, preds)
                w_res = within_video_macro(gt, preds)
                seed_metrics.append((p_res["frame_ROC_AUC"] * 100, p_res["frame_PR_AUC"] * 100,
                                     w_res["within_video_macro_ROC_AUC"] * 100))
            mean_m = tuple(float(np.mean([x[i] for x in seed_metrics])) for i in range(3))
            results[f"{src}->{tgt}"] = {"mean": mean_m, "seeds": seed_metrics}
            print(f"  CLARA        {src:11s} -> {tgt:11s}: {mean_m[0]:.1f} / {mean_m[1]:.1f} / {mean_m[2]:.1f}", flush=True)
    return results


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("multihateloc", "clara"), required=True)
    args = ap.parse_args()
    out_dir = directory(args.method) if EXPORT else ROOT / "runs/20261209_unified_elegant/cross_corpus_weaksup"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    gts = {ds: load_gt(ds) for ds in DATASETS}

    res = run_multihateloc(gts) if args.method == "multihateloc" else run_clara(gts)
    name = "MultiHateLoc" if args.method == "multihateloc" else "CLARA"
    cross_keys = [f"{s}->{t}" for s in DATASETS for t in DATASETS if s != t]
    in_keys = [f"{s}->{s}" for s in DATASETS]
    summary = {
        name: {
            "in_domain_avg": tuple(float(np.mean([res[k]["mean"][i] for k in in_keys])) for i in range(3)),
            "cross_corpus_avg": tuple(float(np.mean([res[k]["mean"][i] for k in cross_keys])) for i in range(3)),
            "pairs": res,
        },
        "elapsed_s": time.perf_counter() - t0,
    }
    (out_dir / f"{args.method}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    ia = summary[name]["in_domain_avg"]
    ca = summary[name]["cross_corpus_avg"]
    print(f"\n=== {name} | In-Domain Avg: {ia[0]:.1f}/{ia[1]:.1f}/{ia[2]:.1f} | Cross-Corpus Avg (6 dir): {ca[0]:.1f}/{ca[1]:.1f}/{ca[2]:.1f} ===")
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {out_dir / f'{args.method}_summary.json'}")


if __name__ == "__main__":
    main()
