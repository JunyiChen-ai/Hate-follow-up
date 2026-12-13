"""Video-paired bootstrap of prespecified settings with identical support."""

from bootstrap_ci import paired_bootstrap, load_preds, ROOT
import numpy as np
import sys, os, json, socket
from pathlib import Path


def main():
    src = Path(sys.argv[1])
    ds = src.name
    out = Path(sys.argv[2])
    ref = sys.argv[3]
    names = sys.argv[4:]
    print(socket.gethostname(), flush=True)
    (out / "run.pid").write_text(str(os.getpid()))
    (out / "config.json").write_text(
        json.dumps(
            dict(
                source=str(src),
                dataset=ds,
                reference=ref,
                arms=names,
                seed=20261213,
                n_boot=2000,
                code="paired_arms.py 2026-12-14",
            ),
            indent=2,
        )
    )
    with np.load(ROOT / f"data/gt_4fps/{ds}.npz", allow_pickle=True) as g:
        gt = {
            str(i): y.astype(int)
            for i, y, s in zip(g["video_ids"], g["y4"], g["split"], strict=True)
            if s == "test"
        }

    def get(name):
        p = src / "results" / name
        m = json.loads((p / "metrics.json").read_text())["per_dataset"][0]
        assert m["dataset"] == ds
        return load_preds(p / "predictions.jsonl"), np.array(
            [
                m[k]
                for k in ["frame_ROC_AUC", "frame_PR_AUC", "within_video_macro_ROC_AUC"]
            ]
        ) * 100

    a, ma = get(ref)
    for name in names:
        b, mb = get(name)
        assert gt.keys() & a.keys() == gt.keys() & b.keys()
        assert all(
            min(len(gt[i]), len(a[i])) == min(len(gt[i]), len(b[i]))
            for i in gt.keys() & a.keys()
        )
        res = paired_bootstrap(gt, a, b)
        np.testing.assert_allclose(
            [res[k + "_diff_pp"]["point"] for k in ["roc", "ap", "w"]],
            ma - mb,
            atol=1e-9,
            rtol=0,
        )
        (out / (name + ".json")).write_text(json.dumps(res, indent=2))
        print(name, res["n_boot_valid"], res["w_diff_pp"], flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
