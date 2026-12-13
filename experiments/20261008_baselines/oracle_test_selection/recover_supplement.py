"""Reconstruct only the already reported oracle-B weakly supervised predictions."""

from pathlib import Path
import json, sys, socket, os
import evaluate_candidates as e

ds = sys.argv[1]
dest = Path("runs/20261214_supplement/weak") / ds
print(socket.gethostname(), flush=True)
(dest / "run.pid").write_text(str(os.getpid()))
reference = Path("runs/20261008_baselines/oracle_test_selection/oracle_summary.json")
cfg = dict(
    source=str(reference), dataset=ds, code="recover_supplement.py 2026-12-14", items={}
)
for row in json.loads(reference.read_text())["rows"]:
    if row["dataset"] != ds:
        continue
    method = row["method"]
    for seed, s in row["seeds"].items():
        selected = s["oracle_B"]
        branch = selected["branch"]
        tag = selected["checkpoint"]
        (c,) = [
            c
            for c in json.load(open(s["candidates_json"]))["candidates"]
            if c["checkpoint"] == tag and c["branch"] == branch
        ]
        path = Path(c["source"])
        key = method + "_" + str(seed)
        if e.O.METHODS[method]["kind"] == "frame":
            pred, cov = e.C.build_predictions(
                e.C.CORPUS[ds], path, [branch], [c["name"]], int(seed), __file__, print
            )
        else:
            pred, reason = e.window_rows(
                ds,
                c["name"],
                int(seed),
                e.window_scores_for(method, tag, path, branch, int(seed)),
            )
            assert not reason, reason
        target = dest / "results" / key
        target.mkdir(parents=True, exist_ok=False)
        with (target / "predictions.jsonl").open("x") as f:
            for r in pred:
                print(json.dumps(r, allow_nan=False), file=f)
        cfg["items"][key] = dict(
            path=str(path), name=c["name"], source=c["metrics_json"]
        )
        print(key, len(pred), flush=True)
assert len(cfg["items"]) == 27
(dest / "config.json").write_text(json.dumps(cfg, indent=2))
print("RECOVERED")
