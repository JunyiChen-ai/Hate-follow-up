"""Matched backbone scope acquisition and plain Direct; one corpus per process."""

import argparse, json, os, sys, socket, time, math
from pathlib import Path
import torch
from windows import (
    ROOT,
    Judge,
    SCOPE_QUESTION,
    frame_paths,
    local_frames,
    load_manifest,
    load_asr,
    aligned_words,
    tick,
)
from src import window_evidence_family as family, stance_cache

MODELS = {
    "q3vl-2b": "Qwen/Qwen3-VL-2B-Instruct",
    "q3vl-4b": "Qwen/Qwen3-VL-4B-Instruct",
    "q3vl-8b": "Qwen/Qwen3-VL-8B-Instruct",
    "q25vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "internvl35-8b": "OpenGVLab/InternVL3_5-8B-HF",
    "llava-ov-7b": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    "gemma3-12b": "google/gemma-3-12b-it",
}
PLAIN = 'Is this video clip hateful? Answer "Yes" or "No".'


def direct(j, folder):
    r = json.loads((folder / "inputs.json").read_text())
    for w in r["windows"]:
        files = [folder / f for f in w.pop("files")]
        text = "Transcript: " + (w.pop("text") or "(no speech)") + "\n\n" + PLAIN
        msg = [
            dict(
                role="user",
                content=[dict(type="image") for _ in files]
                + [dict(type="text", text=text)],
            )
        ]
        rendered = j.render(msg, add_generation_prompt=True)
        images = family.open_images(files)
        try:
            enc = j.encode(rendered, images)
        finally:
            family.close_images(images)
        if family.is_mrope(j):
            j.model.model.rope_deltas = None
        with torch.inference_mode():
            h = j.model.model(**j.model_inputs(enc), use_cache=False).last_hidden_state[
                0, -1:
            ]
            w["z"] = float(j.margins_fp32(h)[0])
            assert math.isfinite(w["z"])
        w["n_frames"] = len(files)
    return dict(
        dataset=r["dataset"],
        video_id=r["video_id"],
        duration=r["duration"],
        extra=dict(windows=r["windows"]),
    )


def scope(j, row, asr, words):
    v = row["video_id"]
    ctx, traces, cache = family.read_video(
        j,
        row,
        frame_paths(row["dataset"], v, 20),
        local_frames(row),
        asr.get(v, []),
        words.get(v),
    )
    wins = [
        dict(
            start=t["bounds"][0],
            end=t["bounds"][1],
            z_visual=t["z_visual"],
            z_speech=t["z_speech"],
        )
        for t in traces
    ]
    del cache
    return dict(
        dataset=row["dataset"],
        video_id=v,
        duration=row["duration"],
        extra=dict(z_video=ctx["global_margin"], stance=ctx["stance"], windows=wins),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["HateMM", "HateClipSeg", "DeHate"])
    p.add_argument("mode", choices=["scope", "direct"])
    p.add_argument("tag", choices=MODELS)
    p.add_argument("dest", type=Path)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    ds = a.dataset
    out = a.dest
    out.mkdir(exist_ok=True, parents=True)
    cfgpath = out / (a.tag + ".json")
    target = out / (a.tag + ".jsonl")
    print(socket.gethostname(), ds, a.mode, a.tag, flush=True)
    if a.mode == "scope":
        assert ds != "DeHate"
        stance_cache.VIDEO_QUESTION = family.VIDEO_QUESTION = SCOPE_QUESTION
        rows = load_manifest(
            ROOT / "data/omsl_v6_inputs/manifests/all_test.jsonl", [ds]
        )
        asr = load_asr(ds)
        words = aligned_words(ds)
        inputs = {r["video_id"]: r for r in rows}
    else:
        inputs = {
            f.parent.name: f.parent
            for f in (ROOT / "data/supplement_direct_1fps" / ds).glob("*/inputs.json")
        }
    assert len(inputs) == dict(HateMM=215, HateClipSeg=118, DeHate=1151)[ds]
    expected = sorted(inputs)[: a.limit or None]
    done = []
    if target.exists():
        for r in map(json.loads, target.open()):
            assert r["dataset"] == ds
            done.append(r["video_id"])
        assert done == expected[: len(done)]
        if done == expected:
            print("ALREADY_COMPLETE", len(done), flush=True)
            return
    import transformers

    torch.manual_seed(0)
    started = time.perf_counter()
    j = Judge(MODELS[a.tag])
    cfg = dict(
        host=socket.gethostname(),
        code="backbones.py 2026-12-14",
        model=MODELS[a.tag],
        torch=torch.__version__,
        transformers=transformers.__version__,
        question=SCOPE_QUESTION if a.mode == "scope" else PLAIN,
        seed=0,
        GT_read=False,
        dataset=ds,
        command=sys.argv,
        load_seconds=tick() - started,
        pid=os.getpid(),
    )
    if cfgpath.exists():
        old = json.loads(cfgpath.read_text())
        assert all(
            old[k] == cfg[k]
            for k in ["model", "torch", "transformers", "question", "dataset"]
        )
    else:
        cfgpath.write_text(json.dumps(cfg, indent=2))
    with target.open("a") as f:
        for i, v in enumerate(expected[len(done) :], len(done) + 1):
            t = tick()
            torch.cuda.reset_peak_memory_stats()
            r = (
                scope(j, inputs[v], asr, words)
                if a.mode == "scope"
                else direct(j, inputs[v])
            )
            assert r["dataset"] == ds and r["video_id"] == v
            r["extra"].update(
                standalone_seconds=tick() - t,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            if i % 10 == 0 or i == 1:
                print(
                    a.tag, i, len(expected), v, round(tick() - started, 1), flush=True
                )
    print("MODEL_DONE", ds, a.tag, len(expected), flush=True)


if __name__ == "__main__":
    main()
