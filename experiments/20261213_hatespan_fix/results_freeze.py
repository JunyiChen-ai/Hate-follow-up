"""Build the revision workbook from canonical point estimates and paired diagnostics."""

from pathlib import Path
import json, os, sys, csv, socket, re
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

base = Path("runs/20261216_freeze")
supp = Path("runs/20261214_supplement")
dst = base / ("preview" if "--preview" in sys.argv else "tables")
dst.mkdir(exist_ok=True)
print(socket.gethostname(), flush=True)
(dst / "run.pid").write_text(str(os.getpid()))
DS = ("HateMM", "HateClipSeg", "DeHate")
seeds = (234, 2025, 3407)
WS = (
    "mil_bert",
    "mil_wav2vec2",
    "mil_clip",
    "vadclip",
    "dsanet",
    "avadclip",
    "multihateloc",
    "sage",
    "clara",
)
LF = (
    "zs_clip_av",
    "zs_imagebind_av",
    "lavad_av",
    "prism_av",
    "videomind_av",
    "direct",
    "EventVAD",
    "MARS",
    "CoReVAD",
    "AnyAnomaly",
)
keys = ["frame_ROC_AUC", "frame_PR_AUC", "within_video_macro_ROC_AUC"]


def js(p):
    return json.loads(p.read_text())


def csvrows(p):
    return list(csv.DictReader(p.open()))


def same(a, b, t=1e-8):
    np.testing.assert_allclose(a, b, atol=t, rtol=0)


coverage = {ds: js(supp / "coverage" / ds / "coverage.json") for ds in DS}
sheets = {}
paths = {}


def point(ds, p):
    p = Path(p)
    (m,) = [x for x in js(p)["per_dataset"] if x["dataset"] == ds]
    c = coverage[ds]
    assert (
        m["n_videos_overlap"] == len(c["lengths"])
        and m["n_videos_defined"] == c["mixed"]
        and m["n_frames"] == sum(c["lengths"].values())
    ), p
    a = np.array([m[k] for k in keys]) * 100
    assert np.isfinite(a).all()
    return a


def add(ds, group, arm, p):
    v = point(ds, p)
    assert (ds, group, arm) not in paths
    paths[ds, group, arm] = (v, str(p))
    return v


def val(ds, g, n):
    return paths[ds, g, n][0]


def across(g, n):
    return np.concatenate([val(ds, g, n) for ds in DS])


def table(tab, headers, rows):
    assert tab not in sheets and rows and all(len(x) == len(headers) for x in rows), tab
    sheets[tab] = [headers, *rows]


for r in csvrows(supp / "tables/points.csv"):
    same(
        add(r["dataset"], r["group"], r["arm"], r["source"]),
        [float(r[k]) for k in ["roc", "ap", "w"]],
    )
assert len(paths) == 306
for group, num in [("controls", 4), ("reference", 43)]:
    for ds in DS:
        d = base / group / ds
        files = sorted(d.glob("results/*/metrics.json"))
        assert len(files) == num, (group, ds, len(files))
        for p in files:
            add(ds, group, p.parent.name, p)
        same(val(ds, group, "full"), val(ds, "decoder", "full"))
full = across("decoder", "full")
for g, a in [
    ("audit", "fix"),
    ("backbone", "q3vl-8b"),
    ("cpu", "full"),
    ("window_scores", "w8"),
    ("cpu", "lambda_1"),
]:
    same(full, across(g, a))
same(across("audit", "direct"), across("direct", "q3vl-8b"))
for n in ["raw_p", "rank_local", "equal_1to1", "no_global"]:
    same(across("decoder", n), across("cpu", n))
same(across("decoder", "const_video"), across("cpu", "lambda_0"))
headers = [f"{d} {k}" for d in DS for k in ["ROC", "AP", "W"]]
main = []
weak = []
for n in WS:
    vals = [across("weak_oracle", f"{n}_{i}") for i in seeds]
    weak.append(np.mean(vals, axis=0))
    main.append(["弱监督 · oracle-B", n, *weak[-1]])
lf = [across("audit", n) for n in LF]
main.extend([["零标签对照", n, *v] for n, v in zip(LF, lf, strict=True)])
main.append(["冻结版", "HateSpan", *full])
for name, items in [("零标签", lf), ("弱监督 oracle-B", weak)]:
    main.append(["差值 pp", "Full 减最强" + name, *(full - np.max(items, axis=0))])
table("Main", ["组别", "方法", *headers], main)
print("FULL", full.round(3), "vs weak", np.round(main[-1][2:], 3), flush=True)
# Check the existing 19 baseline rows without modifying the source manuscript.
paper = Path("paper/overleaf/sections")
layout = base / "original_layout.json"
if not layout.exists():
    lines = (paper / "experiments.tex").read_text().splitlines()
    paper_rows = [l for l in lines if l.count("&") == 9 and re.search(r"\d+\.\d", l)][:20]
    labels = set()
    for f in paper.glob("*.tex"):
        labels.update(re.findall(r"\\label\{((?:tab|fig):[^}]+)\}", f.read_text()))
    assert len(paper_rows) == 20 and len(labels) == 17
    layout.write_text(json.dumps(dict(rows=paper_rows, labels=sorted(labels)), indent=2))
original = js(layout)
paper_rows, labels = original["rows"], set(original["labels"])
assert len(paper_rows) == 20
audit = []
for line, record in zip(paper_rows, main[:20], strict=True):
    old = [float(re.search(r"\d+\.\d+", s).group()) for s in line.split("&")[1:]]
    for label, x, y in zip(headers, old, record[2:], strict=True):
        if abs(x - y) > 0.05000001:
            audit.append([record[1], label, x, y, "替换"])
print("MAIN CHANGES", len(audit), flush=True)
table("MainChanges", ["方法", "单元格", "原稿", "冻结值", "操作"], audit)
data = []
for ds, c in coverage.items():
    split = js(Path(f"data/weaksup_video_splits/{ds}.json"))
    sets = [{x["video_id"] for x in split[k]} for k in ["train", "val", "test"]]
    assert all(
        len(sets[i]) == len(split[k]) for i, k in enumerate(["train", "val", "test"])
    )
    assert not (sets[0] & sets[1] or sets[1] & sets[2] or sets[0] & sets[2])
    assert sets[2] == set(c["lengths"])
    frames = sum(c["lengths"].values())
    data.append(
        [
            ds,
            *map(len, sets),
            len(sets[2]) - c["positive"],
            c["positive"],
            c["mixed"],
            frames,
            c["positive_frames"],
            100 * c["positive_frames"] / frames,
            np.mean([x["duration"] for x in split["test"]]),
            len(js(base / "reference" / ds / "config.json")["runs"]["full"]["pool"]),
        ]
    )
table(
    "Data",
    [
        "数据集",
        "训练¹",
        "验证¹",
        "评测",
        "正常",
        "仇恨",
        "正负帧兼有",
        "总帧",
        "正帧",
        "正帧 %",
        "平均秒数",
        "Full 无标签池",
    ],
    data,
)
ab = []
blocks = [
    ("Full", "decoder", "full"),
    (
        "Reader",
        "cpu",
        "no_transcript no_prefix_frames no_isolation joint no_history visual_no_transcript",
    ),
    ("Decoder", "decoder", "independent fixed_80s moving_3 gaussian_3 median_3"),
    ("Decoder", "controls", "shared_chain"),
    ("Fusion", "cpu", "visual speech mean max"),
    (
        "Integrator",
        "cpu",
        "local_only global_local no_global equal_1to1 raw_p rank_local global_only window_only lambda_0",
    ),
    ("Integrator", "controls", "mean_key unbounded"),
]
for block, g, arms in blocks:
    for n in arms.split():
        x = across(g, n)
        ab.append([block, n, *x, (full - x).reshape(3, 3)[:, 1:].mean(), g])
table("Ablation", ["模块", "配置", *headers, "平均下降 pp", "来源组"], ab)
sens = []
for label, values in [
    ("μ", [0.25, 0.5, 1, 2]),
    ("λ", [0, 0.25, 0.5, 1, 2, 4]),
    ("窗口秒数", [2, 4, 8, 16]),
]:
    for x in values:
        g, n = (
            ("window_scores", f"w{x}")
            if label == "窗口秒数"
            else (
                "cpu",
                ("full" if x == 1 else f"mu_{x}") if label == "μ" else f"lambda_{x}",
            )
        )
        sens.append([label, x, *across(g, n), g, n])
table("Sensitivity", ["参数", "值", *headers, "来源组", "配置"], sens)
bb = []
for name in [
    "q3vl-2b",
    "q3vl-4b",
    "q3vl-8b",
    "q25vl-7b",
    "internvl35-8b",
    "llava-ov-7b",
    "gemma3-12b",
]:
    a = across("direct", name)
    b = across("backbone", name)
    for k, v in [
        ("Direct", a),
        ("HateSpan", b),
        ("差值 pp", b - a),
        ("Local Joint", across("backbone", name + "_local_joint")),
    ]:
        bb.append([name, k, *v])
table("Backbones", ["骨干", "方法", *headers], bb)
online = []
for ds in DS:
    cfg = js(base / "reference" / ds / "config.json")["runs"]
    ids = cfg["full"]["pool"]
    for protocol in ["exclude", "pool"]:
        for size in [10, 20, 50, 100]:
            vals = []
            for seed in range(5):
                name = f"{protocol}_{size}_{seed}"
                c = cfg[name]
                assert (
                    c["pool"]
                    == np.random.default_rng(seed)
                    .choice(sorted(ids), size, replace=False)
                    .tolist()
                )
                assert (
                    (c["replacement"] in set(ids) - set(c["pool"]))
                    if protocol == "exclude"
                    else (c["replacement"] is None)
                )
                vals.append(val(ds, "reference", name))
            mean = np.mean(vals, axis=0)
            online.append(
                [
                    ds,
                    protocol,
                    size,
                    5,
                    *mean,
                    *np.std(vals, axis=0, ddof=1),
                    *(mean - val(ds, "decoder", "full")),
                ]
            )
    online.append(
        [
            ds,
            "Full",
            len(ids),
            1,
            *val(ds, "decoder", "full"),
            None,
            None,
            None,
            0,
            0,
            0,
        ]
    )
table(
    "Buffer",
    [
        "目标",
        "协议",
        "N",
        "种子数",
        "ROC",
        "AP",
        "W",
        "SD ROC",
        "SD AP",
        "SD W",
        "ΔROC",
        "ΔAP",
        "ΔW",
    ],
    online,
)
transfer = []
recheck = []
for model, g in [
    ("HateSpan", "reference"),
    ("CLARA", "clara"),
    ("SAGE", "sage"),
    ("MultiHateLoc", "multihateloc"),
]:
    vals = []
    diag = []
    if g != "reference":
        if (
            "--preview" in sys.argv
            and len(list((base / g).glob("*/results/*/metrics.json"))) != 27
        ):
            continue
        old = js(
            Path("runs/20261209_unified_elegant/cross_corpus_weaksup")
            / (g + "_summary.json")
        )[model]
        new = js(base / g / (g + "_summary.json"))[model]
    for src in DS:
        for ds in DS:
            if g == "reference":
                label = "full" if ds == src else "from_" + src
                cfg = js(base / "reference" / ds / "config.json")["runs"][label]
                source = js(base / "reference" / src / "config.json")["runs"]["full"]
                assert source["pool"] == cfg["pool"] and source["stats"] == cfg["stats"]
                a = np.array([val(ds, g, label)])
            else:
                a = []
                for seed in seeds:
                    n = f"{src}_{seed}"
                    a.append(
                        add(ds, g, n, base / g / ds / "results" / n / "metrics.json")
                    )
                a = np.stack(a)
                key = f"{src}->{ds}"
                same(a, new["pairs"][key]["seeds"])
                err = np.abs(a - np.array(old["pairs"][key]["seeds"]))
                recheck.append(
                    [
                        model,
                        src,
                        ds,
                        float(err.max()),
                        *np.abs(a.mean(0) - old["pairs"][key]["mean"]),
                    ]
                )
            mean = a.mean(0)
            (diag if src == ds else vals).append(mean)
            transfer.append(
                [
                    model,
                    src,
                    ds,
                    len(a),
                    *mean,
                    *((np.std(a, axis=0, ddof=1)) if len(a) > 1 else [None] * 3),
                ]
            )
    transfer.extend(
        [
            [model, "同域均值", "3 项", None, *np.mean(diag, axis=0), None, None, None],
            [
                model,
                "跨域均值",
                "6 方向",
                None,
                *np.mean(vals, axis=0),
                None,
                None,
                None,
            ],
        ]
    )
    print(
        model,
        "in",
        np.mean(diag, axis=0).round(3),
        "cross",
        np.mean(vals, axis=0).round(3),
        flush=True,
    )
table(
    "Transfer",
    [
        "方法",
        "参考池 / 训练源",
        "评测目标",
        "运行数",
        "ROC",
        "AP",
        "W",
        "SD ROC",
        "SD AP",
        "SD W",
    ],
    transfer,
)
table(
    "TransferCheck",
    [
        "弱监督方法",
        "源",
        "目标",
        "原始种子最大绝对差 pp",
        "均值差绝对值 ROC",
        "AP",
        "W",
    ],
    recheck,
)
if "--preview" not in sys.argv:
    assert len(paths) == 528 and len(recheck) == 27
    assert all(x[3] < 0.05 for x in recheck), sorted(recheck, key=lambda x: -x[3])[:3]
ci = [list(x.values()) for x in csvrows(supp / "tables/contrasts.csv")]
assert len(ci) == 801
for r in ci:
    for i in [5, 6, 7]:
        r[i] = int(r[i])
    for i in [8, 9, 10]:
        r[i] = float(r[i])
    assert r[7] == 2000 and Path(r[-1]).is_file()
for g in ["controls", "reference"]:
    for ds in DS:
        for p in sorted((base / g / ds / "ci").glob("*.json")):
            if p.name == "config.json":
                continue
            d = js(p)
            assert d["n_boot_valid"] == 2000
            for j, k in enumerate(["roc", "ap", "w"]):
                x = d[k + "_diff_pp"]
                same(x["point"], val(ds, g, "full")[j] - val(ds, g, p.stem)[j])
                ci.append(
                    [
                        ds,
                        g,
                        "full",
                        p.stem,
                        k,
                        d["n_videos"],
                        d["n_mixed"],
                        d["n_boot_valid"],
                        x["point"],
                        *x["ci95"],
                        str(p),
                    ]
                )
assert len(ci) == 846
table(
    "PairedCI",
    [
        "语料",
        "分组",
        "参照 A",
        "对照 B",
        "指标",
        "视频数",
        "混合视频",
        "抽样次数",
        "A−B pp",
        "下界",
        "上界",
        "来源",
    ],
    ci,
)
cost = csvrows(supp / "cost/matched/panel.csv")
table(
    "Cost",
    ["方法", "HateMM 条数", "推理 s/条", "后处理 ms/条", "来源"],
    [
        [
            r["name"],
            int(r["n"]),
            float(r["inference_s"]),
            float(r["post_ms"]),
            r["source"],
        ]
        for r in sorted(cost, key=lambda r: float(r["inference_s"]))
    ],
)
case = js(base / "cases/summary.json")
cols = list(case[0]["W"])
table(
    "Cases",
    ["语料", "视频", "时长 s", *cols, "帧级文件"],
    [
        [
            r["dataset"],
            r["video"],
            r["duration"],
            *[None if r["W"][c] is None else 100 * r["W"][c] for c in cols],
            str(base / "cases" / (r["video"] + ".csv")),
        ]
        for r in case
    ],
)
strata = []
for ds in DS:
    t = js(supp / "window_diagnostics" / ds / "summary.json")
    for name in ["full", "direct", "w2", "w4", "w16"]:
        a = t["arms"][name]
        strata.append(
            [
                ds,
                name,
                t["runs"],
                t["lt8"],
                t["lt16"],
                a["all"]["below"],
                a["all"]["tie"],
                a["short"]["n"],
                a["short"]["mean"] * 100,
                a["long"]["n"],
                a["long"]["mean"] * 100,
            ]
        )
table(
    "Diagnostics",
    [
        "语料",
        "方法",
        "正段数",
        "短于8秒",
        "短于16秒",
        "W < 50",
        "W = 50",
        "含短段视频数",
        "含短段 W",
        "其余视频数",
        "其余 W",
    ],
    strata,
)
table(
    "Sources",
    ["数据集", "分组", "配置", "ROC", "AP", "W", "原始 metrics.json"],
    [[*key, *v, p] for key, (v, p) in paths.items()],
)
mapping = {
    "tab:data": ("Data", "更新", "统一实际评测分母与正帧占比"),
    "tab:app_data": ("Data", "更正", "训练和验证只对应弱监督名单，说明 HCS 划分及排除"),
    "tab:main": ("Main", "替换", "19 行基线核对，更新 Full、两组差值与最佳标记"),
    "tab:ablation": ("Ablation", "替换", "取 AP 与 W 子列，六格平均下降基于未舍入值"),
    "tab:ablation_full": ("Ablation", "替换", "与正文同源，删除旧 k、BMA 消融"),
    "tab:sensitivity": ("Sensitivity", "替换", "用 μ、λ 与窗口宽度替代旧候选网格"),
    "tab:app_online": ("Buffer", "替换", "以 exclude 为主，pool 仅用于对照"),
    "tab:app_crosscorpus": (
        "Transfer",
        "替换",
        "六方向等权。弱监督使用原 best checkpoint",
    ),
    "tab:app_backbones": ("Backbones", "替换", "Direct 使用原始分数，Local Joint 单列"),
    "tab:app_efficiency": ("Cost", "替换", "只列推理与后处理，明确 12 条视频"),
    "fig:teaser": ("Cases", "重绘", "使用新曲线，窗口与帧级指标分开"),
    "fig:pipeline": ("Ablation", "重绘", "移除显式时长模型，改为两条 HMM 与居中后验"),
    "fig:backbones": ("Backbones", "重绘", "三项指标按同一输入协议与主表核对"),
    "fig:online": ("Buffer + Transfer", "重绘", "标出五种子波动，避免在线流式推断措辞"),
    "fig:efficiency": (
        "Cost + Main",
        "重绘",
        "代价只测 HateMM 子样本，准确率为全 HateMM",
    ),
    "fig:case": ("Cases", "重绘", "375 和 bit_zsfmIGKVw4JU 按全片 W，标示基线种子"),
    "fig:error_case": ("Cases", "重绘", "572 经四帧画面核对，仅作定性示例"),
}
assert labels == set(mapping), labels.symmetric_difference(mapping)
table(
    "RevisionMap",
    ["现稿编号", "冻结表", "处置", "改稿要求"],
    [[k, *a] for k, a in mapping.items()],
)
notes = [
    [
        "版本",
        "2026-12-16 · HateSpan 冻结修复版 · development-selected · 本次只冻结数值与来源",
    ],
    [
        "范围",
        "HateMM 与 HateClipSeg 为主，DeHate 单列外部验证。所有准确率均为 4 fps 测试结果。",
    ],
    [
        "精度",
        "ROC、AP、W 都是百分数，W 为视频内宏平均 ROC-AUC。差值单位为百分点，先算差再舍入。",
    ],
    [
        "主表",
        "Main 末两行逐指标选组内最高点估计。弱监督 oracle-B 在测试集上选 checkpoint 或分支。",
    ],
    [
        "数据¹",
        "训练与验证数仅对应 SAGE / CLARA 使用的名单，Full 不使用仇恨标注训练。HCS 有 119 条 GT，评测 118 条。",
    ],
    [
        "小缓冲",
        "exclude 从固定抽样池中排除待评分视频并等量补一条，pool 仅对入池视频包含自身。SD 为五个抽样种子的样本标准差。",
    ],
    [
        "迁移",
        "只在源语料估计无标签分布、持续性、视频键均值和标准差。同域与跨域的弱监督均用原 best checkpoint。",
    ],
    [
        "消融",
        "mean 是后验均值融合，mean_key 是视频键里按窗口取两路均值。global_local 去窗口项，no_global 去视频判定项。",
    ],
    [
        "解码",
        "shared_chain 对两路势求和，持续性按模态内相邻对合并估计。unbounded 按池内逐帧偏差标准差缩放。",
    ],
    ["推断", "固定 8 秒窗口，μ=λ=1。使用全视频上下文，逐视频推断不等于实时因果检测。"],
    [
        "显著性",
        "PairedCI 用固定预测作 2,000 次视频配对重采样，未校正多重比较。旧实验 locked_full 仅供历史对照。",
    ],
    [
        "效率",
        "HateMM 12 条同视频同 GPU。推理列排除预处理，CPU 后处理独立重放。不要写成全量端到端计时。",
    ],
    [
        "案例",
        "Cases 为全视频 W。纯负视频留空。转录及视频画面不放入工作簿，帧分数另存在 cases。",
    ],
    [
        "溯源",
        "Sources 按数据集、分组、配置检索。重复实验行仅供复核，不能累加为独立样本。",
    ],
    ["文件", "本工作簿仅用于改稿，冻结的 CSV 与上游原始文件路径均相对于仓库根目录。"],
]
if "--preview" in sys.argv:
    notes.insert(0, ["预览 · 未冻结", "预览可能缺少跨语料对照，正式工作簿请看 tables/Results_Freeze.xlsx"])
table("Readme", ["阅读指引", "Results Freeze  ·  2026-12-16"], notes)
wb = Workbook()
wb.remove(wb.active)
order = [
    "Readme",
    "RevisionMap",
    "Main",
    "Data",
    "Transfer",
    "Buffer",
    "Ablation",
    "Sensitivity",
    "Backbones",
    "Cost",
    "Cases",
    "Diagnostics",
    "MainChanges",
    "TransferCheck",
    "PairedCI",
    "Sources",
]
assert set(order) == set(sheets)
for idx, tab in enumerate(order):
    values = sheets[tab]
    ws = wb.create_sheet(tab)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "B2" if tab in ("Readme", "Data") else "C2"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.sheet_properties.tabColor = (
        "017D79" if idx < 6 else ("315D85" if idx < 12 else "996136")
    )
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "1:1"
    with (dst / (tab + ".csv")).open("w", newline="") as f:
        csv.writer(f).writerows(values)
    for j, record in enumerate(values):
        ws.append(list(record))
        emph = str(record[1]) in ["HateSpan", "Full", "跨域均值"] or record[0] == "Full"
        bg = (
            "143451"
            if j == 0
            else ("D6F1E9" if emph else ("FFFFFF" if j % 2 else "EFF5F9"))
        )
        ws.row_dimensions[j + 1].height = (
            31 if j == 0 else (36 if tab == "Readme" else 21)
        )
        for c in ws[j + 1]:
            c.fill = PatternFill("solid", fgColor=bg)
            c.font = Font(
                name="Calibri",
                size=11,
                bold=not j or emph,
                color="FFFFFF" if not j else "163347",
            )
            c.alignment = Alignment(
                vertical="center",
                horizontal="right" if c.data_type == "n" else "left",
                wrap_text=tab == "Readme",
            )
            if isinstance(c.value, float):
                c.number_format = "0.000;[Red](0.000);0.000"
    for i, col in enumerate(zip(*values, strict=True), 1):
        lengths = [
            sum(2 if ord(c) > 127 else 1 for c in str(v))
            for v in col
            if isinstance(v, str)
        ]
        width = min(65, max(12, max(lengths, default=0) + 4))
        if tab == "Readme":
            width = 19 if i == 1 else 112
        if tab == "RevisionMap" and i == 4:
            width = 80
        if i == len(values[0]) and tab in ("Sources", "Cost", "Cases", "PairedCI"):
            width = 85
        ws.column_dimensions[get_column_letter(i)].width = width
    if tab != "Readme":
        ws.auto_filter.ref = ws.dimensions
wb.save(dst / "Results_Freeze.xlsx")
check = load_workbook(dst / "Results_Freeze.xlsx", read_only=True)
assert check.sheetnames == order
for tab in order:
    assert check[tab].max_row == len(sheets[tab])
    for expected, actual in zip(sheets[tab], check[tab].values, strict=True):
        for a, b in zip(expected, actual, strict=True):
            if isinstance(a, (float, int)):
                assert abs(a - b) < 1e-9
            else:
                assert a == b, (tab, a, b)
check.close()
(dst / "config.json").write_text(
    json.dumps(
        dict(
            code="results_freeze.py 2026-12-16",
            version="frozen repair",
            development_selected=True,
            counts={k: len(v) - 1 for k, v in sheets.items()},
        ),
        indent=2,
    )
)
print("VERIFIED", len(paths), len(ci), len(mapping), len(order))
