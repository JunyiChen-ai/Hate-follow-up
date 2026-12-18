"""CPU-only label-free supplemental comparisons. References are frozen before evaluation."""

import argparse, json, os, socket, time
from pathlib import Path
import numpy as np
from run import (
    ROOT,
    load_source,
    rank_normal,
    pooled_lag1_autocorr,
    upsample,
    window_frame_weights,
    zero_mean_deviation,
    hmm_symmetric_1chain,
    centered_rank,
)

OUT = ROOT / "runs/20261214_supplement"
OLD = ROOT / "runs/20261209_unified_elegant"
BACKBONES = (
    "q3vl-2b",
    "q3vl-4b",
    "q3vl-8b",
    "q25vl-7b",
    "internvl35-8b",
    "llava-ov-7b",
    "gemma3-12b",
)


def read(file, base, ds, width=8):
    rows = sorted(
        [r for r in map(json.loads, file.open()) if r["dataset"] == ds],
        key=lambda r: r["video_id"],
    )
    for r, b in zip(rows, base, strict=True):
        assert (
            not r.get("error")
            and r["video_id"] == b["video_id"]
            and abs(r["duration"] - b["duration"]) < 1e-6
        )
        ws = r["extra"]["windows"]
        assert len(ws) == max(1, int(np.ceil(r["duration"] / width - 1e-9)))
        assert all(
            abs(w["start"] - i * width) < 1e-6
            and abs(w["end"] - min((i + 1) * width, r["duration"])) < 1e-6
            for i, w in enumerate(ws)
        )
    return rows


def zscore(x):
    x = np.asarray(x)
    assert np.isfinite(x).all()
    return (x - x.mean()) / max(x.std(), 1e-12)


def decode(x, lam, mu):
    ok = np.isfinite(x)
    return hmm_symmetric_1chain(
        np.where(ok, -0.5 * (x + mu) ** 2, 0),
        np.where(ok, -0.5 * (x - mu) ** 2, 0),
        lam,
    )


def score(rows, mu=1.0, joint=False, controls=False, keep_speech=None, *, global_frames=20, local_fps=0.5):
    wins = [r["extra"]["windows"] for r in rows]
    gs = zscore([r["extra"]["z_video"] for r in rows])
    vs = [
        np.array([w["z_joint" if joint else "z_visual"] for w in ww], float)
        for ww in wins
    ]
    ss = [np.array([w.get("z_speech", np.nan) for w in ww], float) for ww in wins]
    assert all(np.isfinite(v).all() for v in vs)
    if keep_speech is not None:
        ss = [
            np.array([w.get("z_speech", np.nan) for w in r["extra"]["windows"]], float)
            for r in keep_speech
        ]
    lv = pooled_lag1_autocorr(vs)
    ls = pooled_lag1_autocorr(ss) if not joint else None
    vref = np.concatenate(vs)
    sref = np.concatenate([s[np.isfinite(s)] for s in ss])
    m = zscore(
        [
            np.fmax(v, s).mean() if not joint else v.mean()
            for v, s in zip(vs, ss, strict=True)
        ]
    )
    budget = np.array([local_fps * r["duration"] for r in rows])
    keys = (budget * m + global_frames * gs) / (budget + global_frames)
    vals = {}
    for i, (r, v, s) in enumerate(zip(rows, vs, ss, strict=True)):
        fw = window_frame_weights(r)
        p1, p0 = decode(rank_normal(v, vref), lv, mu)
        if joint:
            p = np.exp(p1)
        else:
            s_norm = np.where(np.isfinite(s), rank_normal(np.where(np.isfinite(s), s, 0.0), sref), np.nan)
            q1, _ = decode(s_norm, ls, mu)
            p = np.exp(np.logaddexp(p1, p0 + q1))

        def add(name, a):
            vals.setdefault(name, []).append(a)

        def centered(x):
            return zero_mean_deviation(x, fw)

        delta = centered(p)
        add("full", keys[i] + delta)
        if controls:
            for label, x in [
                ("visual", np.exp(p1)),
                ("speech", np.exp(q1)),
                ("max", np.maximum(np.exp(p1), np.exp(q1))),
                ("mean", (np.exp(p1) + np.exp(q1)) / 2),
            ]:
                add(label, keys[i] + centered(x))
            for lam in [0, 0.25, 0.5, 1, 2, 4]:
                add("lambda_" + str(lam), keys[i] + lam * delta)
            add("global_only", np.full(len(p), gs[i]))
            add("window_only", np.full(len(p), m[i]))
            add("local_only", delta)
            add("global_local", gs[i] + delta)
            add("raw_p", p)
            add("no_global", m[i] + delta)
            add("equal_1to1", 0.5 * (gs[i] + m[i]) + delta)
            add("rank_local", keys[i] + centered_rank(p))
    return vals, dict(lam_v=lv, lam_s=ls, mu=mu)


def write(dest, rows, vals):
    cfg = {}
    for name, seq in vals.items():
        arm = dest / "results" / name
        arm.mkdir(parents=True, exist_ok=False)
        with (arm / "predictions.jsonl").open("x") as f:
            for r, v in zip(rows, seq, strict=True):
                y = upsample(r, v)
                print(
                    json.dumps(
                        dict(
                            method=name,
                            dataset=r["dataset"],
                            video_id=r["video_id"],
                            duration=r["duration"],
                            score_curve=y.tolist(),
                            intervals=[],
                        ),
                        allow_nan=False,
                    ),
                    file=f,
                )
        cfg[name] = len(seq)
    return cfg


def main():
    args = argparse.ArgumentParser()
    args.add_argument("ds", choices=["HateMM", "HateClipSeg", "DeHate"])
    args.add_argument("stage", choices=["cpu", "backbone", "windows", "context"])
    args.add_argument("--folder", default="windows")
    args.add_argument("--name")
    a = args.parse_args()
    ds = a.ds
    d = OUT / (a.name or a.stage) / ds
    d.mkdir(parents=True, exist_ok=True)
    print(socket.gethostname(), flush=True)
    (d / "run.pid").write_text(str(os.getpid()))
    base, source, _ = load_source(ds)
    config = dict(
        source=str(source),
        host=socket.gethostname(),
        code="experiments/20261213_hatespan_fix/supplement.py 2026-12-14",
        args=vars(a),
        runs={},
        development_selected=True,
    )

    def record(label, rows, file, **kwargs):
        start = time.perf_counter()
        vals, params = score(rows, **kwargs)
        elapsed = time.perf_counter() - start
        if label != "full":
            vals = {label: vals["full"]}
        config["runs"][label] = dict(
            source=str(file),
            seconds_decode=elapsed,
            arms=write(d, rows, vals),
            **params,
        )
        (d / "config.json").write_text(json.dumps(config, indent=2))
        print(label, elapsed, params, flush=True)

    if a.stage == "cpu":
        record("full", base, source, controls=True)
        for mu in [0.25, 0.5, 2]:
            record("mu_" + str(mu), base, source, mu=mu)
        for label in ["no_transcript", "no_prefix_frames", "no_isolation", "joint"]:
            file = (
                OLD
                / "ablation_reader_gpu"
                / ("DeHate" if ds == "DeHate" else "main")
                / label
                / "predictions.jsonl"
            )
            rows = read(file, base, ds)
            record(label, rows, file, joint=label == "joint")
            if label == "no_transcript":
                for r, b in zip(rows, base, strict=True):
                    r["extra"]["z_video"] = b["extra"]["z_video"]
                record("visual_no_transcript", rows, file, keep_speech=base)
        file = (
            ROOT
            / "runs/20261101_reader_ablation"
            / ("DeHate" if ds == "DeHate" else "merged")
            / "no_stance/predictions.jsonl"
        )
        rows = read(file, base, ds)
        for r, b in zip(rows, base, strict=True):
            r["extra"]["z_video"] = b["extra"]["z_video"]
        record("no_history", rows, file)
    elif a.stage == "windows":
        for width in (8, 2, 4, 16):
            file = OUT / a.folder / ds / f"w{width}.jsonl"
            rows = read(file, base, ds, width)
            if width == 8:
                for row, b in zip(rows, base, strict=True):
                    assert row["extra"]["z_video"] == b["extra"]["z_video"]
                    for v, w in zip(
                        row["extra"]["windows"], b["extra"]["windows"], strict=True
                    ):
                        assert v["z_visual"] == w["z_visual"] and v.get(
                            "z_speech"
                        ) == w.get("z_speech")
            record(f"w{width}", rows, file)
    elif a.stage == "backbone":
        for tag in BACKBONES:
            old = ROOT / "runs/20261101_backbones" / tag / "merged"
            ext = OLD / "backbones_dehate" / tag
            file = (
                ext / "alone_predictions.jsonl"
                if ds == "DeHate"
                else old / "alone/predictions.jsonl"
            )
            rows = read(file, base, ds)
            label = tag + "_local_joint"
            write(
                d,
                rows,
                {
                    label: [
                        np.array([w["z"] for w in r["extra"]["windows"]]) for r in rows
                    ]
                },
            )
            config["runs"][label] = dict(source=str(file))
            if tag == "q3vl-8b":
                record(tag, base, source)
            elif ds == "DeHate":
                file = ext / "full_predictions.jsonl"
                record(tag, read(file, base, ds), file)
            else:
                file = OUT / a.folder / ds / (tag + ".jsonl")
                record(tag, read(file, base, ds), file)
    else:
        raise ValueError("unsupported")
    print("SCORING_DONE", flush=True)


if __name__ == "__main__":
    main()
