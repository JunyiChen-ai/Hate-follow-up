"""CPU-only replay of frozen postprocessors on previously stored model readouts."""

from pathlib import Path
import os, socket, time, json, csv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from vllm_common import L
from corevad_q3vl import parse_config, position_weight, refine
from probevad_q3vl import clip_score
from anyanomaly_k4 import curves
from smooth_grid import smooth

R = Path("runs/20261214_supplement")
B = Path("runs/20261113_lf_baselines")
out = R / "cost/post"
out.mkdir(exist_ok=True, parents=True)
print(socket.gethostname())
(out / "run.pid").write_text(str(os.getpid()))
panel = [
    x["video_id"] for x in map(json.loads, (R / "preflight/timing/HateMM.jsonl").open())
]
assert len(panel) == len(set(panel)) == 12
config = "prob_lrc1_tau0.05_g9-5_pos1"
core = parse_config(config)
probe_sigma = json.loads((B / "probevad/HateMM/s4/raster_stats.json").read_text())[
    "configs"
]["sig5.33333"]["sigma_s"]
k4 = json.loads((B / "anyanomaly_k4/summary.json").read_text())["selected"][
    "k4_grid_per_corpus"
]["HateMM"]
(out / "config.json").write_text(
    json.dumps(
        dict(
            panel=panel,
            code="panel_post.py 2026-12-14",
            core=config,
            k4=dict(w=k4["w"], sigma=k4["sigma"]),
            repeats=11,
        ),
        indent=2,
    )
)


def load(p):
    rows = {
        r["video_id"]: r for r in map(json.loads, p.open()) if r["video_id"] in panel
    }
    assert set(rows) == set(panel) and not any(r.get("error") for r in rows.values())
    return rows


def replay(name, items):
    output = {}
    for v, r, u, z, feat in items:
        n = L.n_frames(r["duration"])
        a = [x["start"] for x in u]
        b = [x["end"] for x in u]
        if name == "naive/vlm":
            y = L.units_to_4fps(a, b, [x["z"] for x in u], n)
        elif name in ("mars", "eventvad"):
            vals = z["z" if name == "mars" else "score"]
            if name == "mars":
                fill = float(np.median([x for x in vals if x is not None]))
                vals = [fill if x is None else x for x in vals]
            y = smooth(L.units_to_4fps(a, b, vals, n), 5, "raw")
        elif name == "corevad":
            raw = 1 / (1 + np.exp(-np.asarray(z["z"], float)))
            refined = refine(
                raw,
                *(feat[k].astype(float) for k in ["image", "text_full", "text_body"]),
                core,
            )
            y = position_weight(L.units_to_4fps(a, None, refined, n))
        elif name == "probevad":
            raw = np.array([clip_score(x["z"]) for x in u])
            y = L.units_to_4fps(
                [x["centre"] for x in u],
                None,
                gaussian_filter1d(raw, probe_sigma / 4),
                n,
            )
        elif name == "anyanomaly":
            arr = np.stack(
                [
                    L.units_to_4fps(a, None, [x[k] for x in z["scores"]], n)
                    for k in ("key", "wa", "tc")
                ]
            )
            y = curves({v: (r["duration"], arr)}, k4["w"], k4["sigma"])[v]
        output[v] = y
    return output


times = []
for name, leaf in [
    ("naive/vlm", ""),
    ("mars", "s5_raw"),
    ("eventvad", "s5_raw"),
    ("corevad", config),
    ("probevad", "sig5.33333"),
    ("anyanomaly", "k4_grid_per_corpus"),
]:
    folder = B / name / "HateMM"
    if name in ("corevad", "anyanomaly"):
        folder /= "u8"
    if name == "probevad":
        folder /= "s4"
    key = {"mars": "windows", "eventvad": "events"}.get(name, "units")
    rows = load(folder / (key + ".jsonl"))
    z = load(folder / "readout.jsonl") if (folder / "readout.jsonl").exists() else {}
    p = (
        (B / "smooth" / name / "HateMM" if leaf == "s5_raw" else folder)
        / leaf
        / "predictions.jsonl"
    )
    ref = load(p)
    items = []
    for v in panel:
        f = None
        if name == "corevad":
            with np.load(folder / "clip" / (v + ".npz")) as feats:
                f = dict(feats)
        items.append((v, rows[v], rows[v][key], z.get(v), f))
    for v, y in replay(name, items).items():
        np.testing.assert_allclose(y, ref[v]["score_curve"], atol=1e-10, rtol=0)
    samples = []
    for _ in range(11):
        t = time.perf_counter()
        replay(name, items)
        samples.append((time.perf_counter() - t) * 1000 / len(items))
    times.append([name, np.median(samples), p, *samples])
    print(name, times[-1][1], flush=True)
with (out / "post.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        ["method", "median_ms_per_video", "checked_against"]
        + [f"ms{i}" for i in range(11)]
    )
    w.writerows(times)
print("DONE")
