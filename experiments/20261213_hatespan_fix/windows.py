"""Matched Reader windows. Prefix matches unified_verdict and visual_coverage."""

import argparse, json, os, socket, sys, time, math
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.mllm_judge import MODEL, Judge, yesno_question
from src.stance_cache import margin, positions
from src.video_inputs import (
    frame_paths,
    load_manifest,
    load_asr,
    fixed_windows,
    window_text,
)
from src.window_evidence import (
    aligned_words,
    aligned_slice,
    local_frames,
    in_window,
    frames_margin,
)

SCOPE_QUESTION = (
    "Is the hostile or demeaning content in this video aimed at a group of people defined by a protected "
    "attribute (race, ethnicity, national origin, religion, caste, sex or gender, gender identity, sexual "
    "orientation, disability, or immigration status), or at people because they belong to such a group?"
    '\n\nAnswer "No" if it is aimed only at specific individuals, public figures, officials, '
    "organizations, or groups not defined by a protected attribute, or if the video has no hostile content."
    '\n\nAnswer "Yes" or "No".'
)


@torch.no_grad()
def build_unified_cache(j: Judge, frames, segments, question: str):
    """Build shared prefix cache conditioned on a single video-level verdict question."""
    j.model.model.rope_deltas = None
    msgs, files = j.prefix_messages(frames, segments)
    text, enc = j.encode_prefix(msgs, files)
    cache = j.prefix_cache(enc)
    qid, qtext = j.branch_ids(msgs, question)
    z = j.cached_margin(cache, qid, in_place=True)
    stance = "Yes" if z > 0 else "No"
    aid, atext = j.answer_ids(msgs, question, stance)
    j.extend_cache(cache, aid)
    history = [
        {"role": "user", "content": [{"type": "text", "text": question}]},
        j.turn("assistant", stance),
    ]
    ids = torch.cat(
        (enc["input_ids"].to(j.device), torch.tensor([qid + aid], device=j.device)), 1
    )
    p, delta = positions(j, ids, enc["image_grid_thw"].to(j.device))
    assert ids.shape[1] == cache.get_seq_length() and torch.equal(
        delta, j.model.model.rope_deltas
    )
    return cache, dict(
        msgs=msgs,
        files=files,
        history=history,
        head=text + qtext + atext,
        positions=p,
        rope=delta.clone(),
        global_margin=z,
        stance=stance,
        stance_cache_tokens=cache.get_seq_length(),
        stance_cache_logical_start=int(p.max()) + 1,
        prefix_tokens=enc["input_ids"].shape[1],
        image_counts=list(j.img_tokens),
    )


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def read(j, row, segments, rec, widths, inputs=None):
    start = tick()
    torch.cuda.reset_peak_memory_stats()
    frames, global_frames = inputs if inputs is not None else (
        local_frames(row), frame_paths(row["dataset"], row["video_id"], 20)
    )
    cache, ctx = build_unified_cache(j, global_frames, segments, SCOPE_QUESTION)
    prefix = tick() - start
    for width in widths:
        wins = fixed_windows(row["duration"], width)
        records = []
        vtime = stime = 0.0
        for i, (a, b) in enumerate(wins):
            t = tick()
            body = window_text(segments, a, b)
            vq = yesno_question(i, len(wins), a, b, body, "visual")
            inside = in_window(frames, a, b)
            v = (
                frames_margin(j, cache, ctx, inside, vq)
                if inside
                else margin(j, cache, ctx, vq)
            )
            assert math.isfinite(v)
            m = tick()
            text = aligned_slice(rec, a, b, body)
            w = dict(i=i, start=a, end=b, z_visual=v, n_frames=len(inside))
            if text and text.strip():
                w["z_speech"] = margin(
                    j, cache, ctx, yesno_question(i, len(wins), a, b, text, "speech")
                )
                assert math.isfinite(w["z_speech"])
            vtime += m - t
            stime += tick() - m
            records.append(w)
        assert math.isfinite(ctx["global_margin"]) and len(records) == len(wins) > 0
        yield (
            width,
            dict(
                dataset=row["dataset"],
                video_id=row["video_id"],
                duration=row["duration"],
                extra=dict(
                    windows=records,
                    z_video=ctx["global_margin"],
                    stance=ctx["stance"],
                    prefix_seconds=prefix,
                    visual_seconds=vtime,
                    speech_seconds=stime,
                    prefix_tokens=ctx["prefix_tokens"],
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                ),
            ),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=["HateMM", "HateClipSeg", "DeHate"])
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--widths", type=int, nargs="+", default=[8, 2, 4, 16])
    a = p.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    print(socket.gethostname(), flush=True)
    (out / "run.pid").write_text(str(os.getpid()))
    manifest = (
        "data/manifests/DeHate_test.jsonl"
        if a.ds == "DeHate"
        else "data/omsl_v6_inputs/manifests/all_test.jsonl"
    )
    rows = load_manifest(ROOT / manifest, [a.ds])
    assert (
        len(rows)
        == len({r["video_id"] for r in rows})
        == dict(HateMM=215, HateClipSeg=118, DeHate=1341)[a.ds]
    )
    rows = rows[: a.limit] if a.limit else rows
    import transformers

    start = time.perf_counter()
    torch.manual_seed(0)
    j = Judge(a.model)
    load_seconds = tick() - start
    cfg = dict(
        host=socket.gethostname(),
        date="2026-12-14",
        model=a.model,
        manifest=manifest,
        torch=torch.__version__,
        transformers=transformers.__version__,
        widths=a.widths,
        source_fps=0.5,
        global_frames=20,
        scope=SCOPE_QUESTION,
        GT_read=False,
        seed=0,
        code="experiments/20261213_hatespan_fix/windows.py",
        model_load_seconds=load_seconds,
        command=sys.argv,
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    asr = load_asr(a.ds)
    words = aligned_words(a.ds)
    files = {w: (out / f"w{w}.jsonl").open("x") for w in a.widths}
    try:
        for i, row in enumerate(rows, 1):
            vid = row["video_id"]
            for width, r in read(j, row, asr.get(vid, []), words.get(vid), a.widths):
                print(json.dumps(r, allow_nan=False), file=files[width], flush=True)
            print(i, len(rows), vid, round(tick() - start, 2), flush=True)
    finally:
        for f in files.values():
            f.close()
    print("DONE", len(rows), tick() - start, flush=True)


if __name__ == "__main__":
    main()
