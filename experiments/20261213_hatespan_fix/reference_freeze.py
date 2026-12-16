"""Frozen 8 s model, fitting every population parameter on the stated unlabeled pool."""

import sys, os, socket, json
from dataclasses import dataclass
import numpy as np
from run import (
    ROOT,
    load_source,
    rank_normal,
    pooled_lag1_autocorr,
    decode_video_or,
    zero_mean_deviation,
    window_frame_weights,
    upsample,
    GLOBAL_FRAME_BUDGET,
    LOCAL_FPS,
)

datasets = ("HateMM", "HateClipSeg", "DeHate")


@dataclass
class Video:
    row: dict

    def __post_init__(self):
        e = self.row["extra"]
        self.id = self.row["video_id"]
        self.g = e["z_video"]
        self.v = np.array([w["z_visual"] for w in e["windows"]], float)
        self.s = np.array([w.get("z_speech") for w in e["windows"]], float)
        self.m = np.fmax(self.v, self.s).mean()
        self.weights = window_frame_weights(self.row)
        self.budget = LOCAL_FPS * self.row["duration"]


class Reference:
    def __init__(self, videos):
        g = np.array([r.g for r in videos])
        m = np.array([r.m for r in videos])
        self.stats = dict(
            g_mean=g.mean(),
            g_std=g.std(),
            m_mean=m.mean(),
            m_std=m.std(),
            lv=pooled_lag1_autocorr([r.v for r in videos]),
            ls=pooled_lag1_autocorr([r.s for r in videos]),
        )
        assert all(np.isfinite(list(self.stats.values())))
        self.v = np.concatenate([r.v for r in videos])
        self.s = np.concatenate([r.s[np.isfinite(r.s)] for r in videos])
        assert len(self.s) and np.isfinite(self.v).all()

    def predict(self, r):
        q = self.stats
        g = (r.g - q["g_mean"]) / max(q["g_std"], 1e-12)
        m = (r.m - q["m_mean"]) / max(q["m_std"], 1e-12)
        key = (GLOBAL_FRAME_BUDGET * g + r.budget * m) / (
            GLOBAL_FRAME_BUDGET + r.budget
        )
        z = np.full(len(r.s), np.nan)
        ok = np.isfinite(r.s)
        z[ok] = rank_normal(r.s[ok], self.s)
        p = decode_video_or(rank_normal(r.v, self.v), z, q["lv"], q["ls"])
        return upsample(r.row, key + zero_mean_deviation(p, r.weights))


def main(ds):
    print(socket.gethostname(), flush=True)
    out = ROOT / "runs/20261216_freeze/reference" / ds
    (out / "run.pid").write_text(str(os.getpid()))
    pools = {}
    cfg = dict(
        code="reference_freeze.py 2026-12-16",
        dataset=ds,
        gt_read=False,
        inputs={},
        runs={},
    )
    for source in datasets:
        rows, path, _ = load_source(source)
        pools[source] = {r["video_id"]: Video(r) for r in rows}
        cfg["inputs"][source] = str(path / "predictions.jsonl")
    target = pools[ds]
    ids = sorted(target)
    frozen = {
        r["video_id"]: r["score_curve"]
        for r in map(
            json.loads,
            (
                ROOT
                / "runs/20261213_hatespan_fix"
                / ds
                / "results/full/predictions.jsonl"
            ).open(),
        )
    }
    assert target.keys() == frozen.keys()

    def emit(name, source, pool, exclude=None):
        path = out / "results" / name
        path.mkdir(exist_ok=False, parents=True)
        assert len(set(pool)) == len(pool)
        ref = Reference([pools[source][v] for v in pool])
        if source != ds:
            assert set(pool).isdisjoint(ids)
        selected = set(pool)
        if exclude:
            assert exclude not in selected
        cfg["runs"][name] = dict(
            source=source, pool=list(pool), replacement=exclude, stats=ref.stats
        )
        with (path / "predictions.jsonl").open("x") as f:
            for v, r in target.items():
                if exclude and v in selected:
                    local = [x if x != v else exclude for x in pool]
                    assert v not in local and len(set(local)) == len(pool)
                    cal = Reference([target[x] for x in local])
                else:
                    cal = ref
                curve = cal.predict(r)
                if name == "full":
                    np.testing.assert_allclose(curve, frozen[v], atol=1e-12, rtol=0)
                print(
                    json.dumps(
                        dict(
                            dataset=ds,
                            video_id=v,
                            duration=r.row["duration"],
                            method=name,
                            intervals=[],
                            score_curve=curve.tolist(),
                        ),
                        allow_nan=False,
                    ),
                    file=f,
                )
        (out / "config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False))
        print(name, len(pool), len(target), flush=True)

    emit("full", ds, ids)
    for source in datasets:
        if source != ds:
            emit("from_" + source, source, sorted(pools[source]))
    for n in (10, 20, 50, 100):
        for seed in range(5):
            rng = np.random.default_rng(seed)
            pool = rng.choice(ids, n, replace=False).tolist()
            rest = sorted(set(ids) - set(pool))
            extra = str(rng.choice(rest))
            emit(f"pool_{n}_{seed}", ds, pool)
            emit(f"exclude_{n}_{seed}", ds, pool, extra)
    print("SCORING_DONE")


if __name__ == "__main__":
    main(sys.argv[1])
