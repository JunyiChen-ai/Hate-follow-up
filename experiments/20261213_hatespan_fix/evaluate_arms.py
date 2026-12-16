"""Call the canonical CLI once per arm, without repeating Python startup."""

import json, sys, contextlib, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval.evaluate_four_datasets import main

d = Path(sys.argv[1])
ds = d.name
assert (d / "config.json").exists()
for arm in sorted((d / "results").iterdir()):
    pred = arm / "predictions.jsonl"
    assert (
        sum(1 for _ in pred.open())
        == {
            "HateMM": 215,
            "HateClipSeg": 118,
            "DeHate": 1151 if d.parent.name in ("weak", "direct", "clara", "sage", "multihateloc") else 1341,
        }[ds]
    )
    dest = arm / "metrics.json"
    assert not dest.exists()
    sys.argv = [
        "evaluate_four_datasets",
        "--predictions",
        str(pred),
        "--gt-dir",
        "data/gt_4fps",
        "--out",
        str(dest),
        "--datasets",
        ds,
    ]
    with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
        main()
    m = json.loads(dest.read_text())["per_dataset"][0]
    assert m["n_videos_overlap"] == dict(HateMM=215, HateClipSeg=118, DeHate=1151)[ds]
    print(
        arm.name,
        *[
            round(m[k] * 100, 5)
            for k in ["frame_ROC_AUC", "frame_PR_AUC", "within_video_macro_ROC_AUC"]
        ],
        flush=True,
    )
print("DONE")
