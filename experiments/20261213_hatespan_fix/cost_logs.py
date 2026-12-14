"""Replay only CPU scoring. Extract stored GPU timings on matching video IDs."""

import os, socket, json, re, csv, time
from pathlib import Path
from supplement import OUT, OLD, BACKBONES, score, read, load_source, upsample
import numpy as np

base = Path("runs/20261113_lf_baselines")
out = OUT / "cost/logs"
out.mkdir(parents=True, exist_ok=True)
print(socket.gethostname(), flush=True)
(out / "run.pid").write_text(str(os.getpid()))
(out / "config.json").write_text(
    json.dumps(
        dict(
            code="cost_logs.py 2026-12-14",
            calibration="original unlabeled prediction pool",
            gt=False,
        )
    )
)


def write(file, rows):
    with (out / file).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def seconds(r):
    t = r["extra"]["standalone_seconds"]
    assert np.isfinite(t) and t > 0 and not r.get("error")
    return t


def index(rows):
    m = {r["video_id"]: r for r in rows}
    assert len(m) == len(rows)
    return m


comparisons = []
legacy = []
timing = []
for ds, n in [("HateMM", 215), ("HateClipSeg", 118), ("DeHate", 1151)]:
    panel = json.loads((OUT / "timing" / ds / "infer.json").read_text())
    assert len(panel["records"]) == 12
    timing.append(
        dict(
            dataset=ds,
            n=12,
            reader=panel["stages"]["reader"],
            post=panel["decoder_seconds"],
        )
    )
    base_rows, source, _ = load_source(ds)
    ids = set(Path(f"runs/20261008_baselines/cohort/{ds}.txt").read_text().splitlines())
    assert len(ids) == n
    for tag in BACKBONES:
        direct = OUT / "plain" / ds / (tag + ".jsonl")
        if tag == "q3vl-8b":
            path = source / "predictions.jsonl"
            rows = base_rows
            b = None
        else:
            path = (
                OLD / "backbones_dehate" / tag / "full_predictions.jsonl"
                if ds == "DeHate"
                else OUT / "bb" / ds / (tag + ".jsonl")
            )
            rows = read(path, base_rows, ds)
            b = index(list(map(json.loads, direct.open())))
            assert b.keys() == ids
        a = index(rows)
        assert ids <= a.keys()
        if b is not None:
            assert all(a[v]["duration"] == b[v]["duration"] for v in ids)
        start = time.perf_counter()
        vals, _ = score(rows)
        curves = [upsample(row, x) for row, x in zip(rows, vals["full"], strict=True)]
        elapsed = time.perf_counter() - start
        actual = index(
            list(
                map(
                    json.loads,
                    (
                        OUT / "backbone" / ds / "results" / tag / "predictions.jsonl"
                    ).open(),
                )
            )
        )
        for row, curve in zip(rows, curves, strict=True):
            np.testing.assert_allclose(
                curve, actual[row["video_id"]]["score_curve"], rtol=0, atol=1e-12
            )
        comparisons.append(
            dict(
                dataset=ds,
                tag=tag,
                n=n,
                reader_s=np.mean([seconds(a[v]) for v in sorted(ids)]),
                direct_s=np.mean([seconds(b[v]) for v in sorted(ids)]) if b else "",
                post_ms=1000 * elapsed / len(rows),
                post_pool=len(rows),
                reader_log=str(path),
                direct_log=str(direct) if b else "",
            )
        )
        print(ds, tag, flush=True)
    for name in [
        "naive/vlm",
        "mars",
        "corevad",
        "eventvad",
        "anyanomaly",
        "probevad",
        "cogvadu",
    ]:
        folder = base / name / ds
        if name in ("corevad", "anyanomaly", "cogvadu"):
            folder /= "u8"
        if name == "probevad":
            folder /= "s4"
        log = (folder / "infer.log").read_text()
        assert "DONE infer" in log

        def lasttime(text):
            return int(re.search(r"(\d+) s(?: \(batched.*)?$", text.strip()).group(1))

        chunks = re.findall(
            r"chunk (\d+)/(\d+): (\d+) videos, [^\n]*? (\d+) failed videos, (\d+) s",
            log,
        )
        if name == "probevad":
            total = lasttime(log)
            assert f"{n} / {n} videos" in log
        else:
            assert (
                chunks
                and sum(int(c[2]) for c in chunks) == n
                and all(
                    int(c[3]) == 0 and int(c[0]) == i and int(c[1]) == len(chunks)
                    for i, c in enumerate(chunks, 1)
                )
            ), (name, ds, chunks[-1:])
            total = sum(int(c[-1]) for c in chunks)
        ro = (
            lasttime((folder / "readout.log").read_text())
            if name not in ["naive/vlm", "probevad"]
            else 0
        )
        emb = lasttime((folder / "embed.log").read_text()) if name == "cogvadu" else 0
        legacy.append(
            dict(
                dataset=ds,
                name=name,
                n=n,
                infer_s=total,
                readout_s=ro,
                embed_s=emb,
                source=str(folder),
                warning="Includes overlapped decoding waits. Excluded from comparison.",
            )
        )
write("backbones.csv", comparisons)
write("panels.csv", timing)
write("legacy_excluded.csv", legacy)
print("DONE")
