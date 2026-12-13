"""Collect completed canonical point estimates, contrasts and provenance in tidy CSVs."""

import csv, json, os, socket
from run import ROOT

R = ROOT / "runs/20261214_supplement"
out = R / "tables"
print(socket.gethostname())
out.mkdir(exist_ok=True)
(out / "run.pid").write_text(str(os.getpid()))
(out / "config.json").write_text(
    json.dumps(dict(code="tables.py 2026-12-14", root=str(R)))
)


def read(p):
    return json.loads(p.read_text())


points = []
pairs = []
for ds in ["HateMM", "HateClipSeg", "DeHate"]:

    def point(group, name, p):
        (m,) = [x for x in read(p)["per_dataset"] if x["dataset"] == ds]
        points.append(
            [
                ds,
                group,
                name,
                m["n_videos_overlap"],
                m["n_videos_defined"],
                *[
                    m[k] * 100
                    for k in [
                        "frame_ROC_AUC",
                        "frame_PR_AUC",
                        "within_video_macro_ROC_AUC",
                    ]
                ],
                str(p.relative_to(ROOT)),
            ]
        )

    for k, p in read(R / "coverage" / ds / "config.json")["paths"].items():
        point(
            "weak_oracle" if k.rsplit("_", 1)[-1].isdigit() else "audit",
            k,
            ROOT / p / "metrics.json",
        )
    for group in ["cpu", "backbone", "direct", "window_scores", "decoder"]:
        folder = (
            R / group / ds
            if group != "decoder"
            else ROOT / "runs/20261213_hatespan_fix" / ds
        )
        for p in sorted(folder.glob("results/*/metrics.json")):
            point(group, p.parent.name, p)

    def pair(group, label, p, data, reference="full"):
        assert data["n_boot_valid"] == 2000
        for k in ["roc", "ap", "w"]:
            x = data[k + "_diff_pp"]
            pairs.append(
                [
                    ds,
                    group,
                    "w8" if group == "window_ci" else reference,
                    label.removeprefix("full_minus_"),
                    k,
                    data["n_videos"],
                    data["n_mixed"],
                    data["n_boot_valid"],
                    x["point"],
                    *x["ci95"],
                    str(p.relative_to(ROOT)),
                ]
            )

    p = ROOT / "runs/20261213_hatespan_fix" / ds / "paired_bootstrap.json"
    for k, t in read(p).items():
        pair("decoder", k, p, t)
    for group in ["ci", "cpu_more_ci", "weak_more_ci", "window_ci"]:
        for p in sorted((R / group / ds).glob("*.json")):
            if p.name != "config.json":
                pair(group, p.stem, p, read(p))
    for p in sorted(
        (R / ("paired_external" if ds == "DeHate" else "paired") / ds).glob(
            "pair_*.json"
        )
    ):
        d = read(p)
        assert not d["cut"]
        pair("reference", d["metrics"], p, d["paired"])
    for p in sorted((R / "backbone_ci" / ds).glob("*/*.json")):
        if p.name!="config.json":
            pair("backbone_ci",p.stem,p,read(p),p.parent.name+"_full")
    for p in sorted((R / "lf_ci" / ds).glob("pair_*.json")):
        d = read(p)
        assert not d["cut"]
        pair("lf_ci", d["reference"][0], p, d["paired"])
for name, fields, rows in [
    ("points", "dataset group arm n mixed roc ap w source", points),
    (
        "contrasts",
        "dataset group reference comparator metric n mixed draws delta_pp low high source",
        pairs,
    ),
]:
    with (out / (name + ".csv")).open("w") as f:
        writer = csv.writer(f)
        writer.writerow(fields.split())
        writer.writerows(rows)
    print(name, len(rows))
print("DONE")
