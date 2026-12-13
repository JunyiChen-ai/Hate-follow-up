# 已知 contrast-chain 控制：独立结果审计

结论：**PASS，失败结论与原始结果一致；没有通过共同 whole gate，也没有建立适配必要性。** 本次核查 `report.py`、R1 原始 metrics/reproduction、summary/table、配对 W 区间和 README。没有新实验、重算 bootstrap、读取 GT 或改方法。

独立读取 78 个 canonical metrics 文件的 234 个数值，逐项核对 summary 的指标、相对 lockedFull 的百分点差；39 行 table 的三位小数转录全部一致。两个 reproduction.json 与各自真实 fixed_hmm/signed_global、锁定 hmm_fixed 原始文件比较，六格确实逐值 exact。不是仅相信 all_exact 标志。

`whole_point_gate` 要求两语料各项损失不超过 ROC/AP .5pp、W 1pp，并要求存在**同一指标**在两语料均至少 +1pp；没有把两个语料不同指标的收益拼接。`fusion_point_gate` 比较相同 decoder 的 no_global/raw_posterior 两项 pooled 指标，候选不能比任何一个低超过 .5pp；key-only 为 None。独立重判与所有记录一致，39 个共同配置的 whole 全为 false，pass_both 为空。

这两个字段只是 point screening。报告脚本没有执行 Full-Key AP CI、W 保序、所有 component/strong-simple 必要性 CI、最终独立审查、创新或其他最终门；字段名和 note 没有把它们声称为最终晋级。此次已有 whole 失败足以否定晋级，无须把未做的门推断为通过。之前 proposal 的纯平滑 STOP 继续有效。

主配置 contrast/no_global 的 ROC/AP/W（%）：HateMM 89.029650/69.412103/75.141452；HateClipSeg 75.406644/71.462107/69.586670。对 lockedFull 的差为 -1.197297/-1.287194/-1.755788pp 与 +3.220672/+2.865787/+.800300pp：HateMM 已越过三项损失边界。来源为 `runs/20261213_contrast_chain/r1/<DS>/results/original/contrast/no_global/metrics.json`，baseline 为 `runs/20261213_concerns/final/<DS>/results/full/metrics.json`。

独立检查 24 个配对比较的 source 链接确实指向对应配置，delta 与 canonical W 差在 1e-12 内一致，混合视频数 84/99。原始 `runs/20261213_span_audit/contrast_control/<DS>/intervals.json` 中关键结果如下，均为 contrast−control 的 pp：

| 对照 | HateMM delta [95% CI] | HateClipSeg delta [95% CI] |
|---|---|---|
| mean | -0.552983 [-2.261503, 1.178559] | 0.669362 [-0.361189, 1.801611] |
| shifted | 1.025697 [-1.388964, 3.531583] | 1.239116 [-0.428514, 2.945284] |
| fixed HMM | -1.941426 [-3.910833, 0.019051] | 1.801603 [0.428139, 3.247804] |

mean 在两语料均未达到 +1pp，且 CI 均跨 0；shifted 虽两侧点估计低于主配置，CI 仍均跨 0；HateMM 对 fixed HMM 的点差为负。HCS 对 Gaussian pre/post 的区间下界也为负。因而不能将“比错位好”写成已证实的适配必要性。README 当前失败结论正确；其中 mean 点差写为约 -.5525/+.6697 是小幅转录误差，已通知作者，权威值见上表，不影响决策。本文不改写该 README。

独立证据：`runs/20261213_contrast_chain/independent_result_audit/{check.py,checks.json}`。只审现成证据；不以单语料收益保留未受支持的复杂权重，不将本已知控制计为候选 5 或方法创新。
