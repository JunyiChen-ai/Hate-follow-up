"""Run native score paths on the existing 12-video HateMM timing panel without media preprocessing."""

import importlib, json, os, socket, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import vllm_common as Q

root = Path("runs/20261214_supplement")
panel = list(map(json.loads, (root / "preflight/timing/HateMM.jsonl").open()))
records = {r["video_id"]: r for r in panel}
assert len(records) == 12
cache = root / "cost" / "inputs"


def directory(v, fps):
    return (
        Path("data/supplement_direct_1fps/HateMM")
        if fps == 1
        else cache / f"fps{fps:g}"
    ) / v


def prepare():
    for fps in [4, 2, 3]:
        for v, r in records.items():
            dest = directory(v, fps)
            if dest.is_dir():
                assert list(dest.glob("*.jpg"))
                continue
            files = Q.decode_frames(r["video_path"], fps, "hs_time_" + v)
            assert files
            dest.parent.mkdir(parents=True, exist_ok=True)
            Path(files[0][1]).parent.rename(dest)
        print(fps, "prepared", flush=True)


def run():
    method, stage = sys.argv[1:3]
    mod = importlib.import_module(
        "naive_prompt" if method == "naive" else method + "_q3vl"
    )
    fps = dict(probevad=2, eventvad=4, anyanomaly=3).get(method, 1)
    # Replace only the input adapters. Preserve ordering, prompts and readout.
    files = {}
    for v in records:
        images = sorted(directory(v, fps).glob("*.jpg"))
        assert images and all(int(f.stem) == i for i, f in enumerate(images, 1))
        files[v] = [(i / fps, str(f)) for i, f in enumerate(images)]

    def lookup(path, rate, key):
        assert rate == fps
        return files[path]

    Q.decode_frames = lookup
    Q.drop_frames = lambda key: None
    Q.L.manifest = lambda ds: {
        v: dict(duration=r["duration"], video_path=v) for v, r in records.items()
    }
    Q.L.cohort = lambda ds: list(records)
    sys.argv = [mod.__file__, stage, "--dataset", "HateMM"]
    if method == "naive":
        sys.argv += ["--arm", "vlm"]
    if method == "corevad":
        sys.argv += ["--config", "prob_lrc1_tau0.05_g9-5_pos1"]
    if method == "probevad":
        sys.argv += ["--sigma", "5.333333333333333"]
    stamps = []

    def tick():
        now = time.perf_counter()
        stamps.append(now)
        return now

    # Native timers start after loading and stop after emitting the last batch.
    mod.time = SimpleNamespace(time=tick)
    out = Path(Q.RUNS)
    assert out.resolve().is_relative_to((root / "cost").resolve())
    result = dict(
        method=method,
        stage=stage,
        n=12,
        fps=fps,
        host=socket.gethostname(),
        pid=os.getpid(),
        command=sys.argv,
        ids=list(records),
        code="cache_benchmark.py 2026-12-14",
    )
    if stage == "raster":
        # Stop at first score curve set (prob), before evaluation and alternative outputs.
        class Scored(Exception):
            pass

        def done(ds, rows, dest, name):
            tick()
            assert len(rows) == 12 and {r["video_id"] for r in rows} == records.keys()
            assert all(
                not r["error"]
                and (r.get("extra") or {}).get("fallback") != "F2"
                and r["score_curve"]
                and np.isfinite(r["score_curve"]).all()
                for r in rows
            )
            result["variant"] = name
            raise Scored

        Q.L.finalize = done
        tick()
        try:
            mod.main()
        except Scored:
            pass
        assert "variant" in result
    else:
        mod.main()
    assert len(stamps) >= 2 and stamps[-1] > stamps[0]
    result["seconds"] = stamps[-1] - stamps[0]
    with (out / f"{method}_{stage}.json").open("x") as f:
        json.dump(result, f, indent=2)
    print("FINISHED", method, stage, result["seconds"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run()
