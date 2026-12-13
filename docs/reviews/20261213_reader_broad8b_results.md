# Broad-history 原8B参考结果独立核对

结论：**PASS，负结论正确；无共同通过配置，不能宣称稳定局部 AP 贡献或最终目标完成。** 本次只核已有文件，未读取 GT、重跑评测/bootstrap、启动 GPU 或重开方法审查。

独立逐项核对42份 canonical metrics（126格）、summary指标和相对 concerns/final/full 的差、21行 table 三位小数转录。whole 门的 .5/.5/1pp 损失容忍和同一指标双语料≥1pp增益逻辑正确；fusion 门按同 decoder 的 no_global/raw 两项 pooled 最强值比较 .5pp。逐配置重新判定一致，pass_both为空。point gate 仍不包含全部CI/组件/最终审查要求，不是最终晋级认证。

README 主 fixedHMM/noG 数值准确：HateMM 88.953894/68.778180/77.594255%，HateClipSeg 75.327221/71.763775/68.136372%。对 lockedFull 差为 −1.273053/−1.921117/+.697016pp 与 +3.141249/+3.167455/−.649998pp；HMM pooled 损失越界，不能以 HCS 收益补偿。加入 numerical broad G 的同后验读出虽改善 HMM pooled，但 HCS AP 比 noG 低1.601200pp；README未按语料拼接不同配置，失败判定正确。

独立检查10组全指标 paired config 的实际 A 源均是主配置，B 源指向对应保存结果；所有点差与原始 metrics 在1e-12内一致，2000有效样本、seed20261213、总视频215/118、within-defined84/99。14组 W-only 比较的 source/点差/n=84/99同样一致，未重新计算区间。每个decoder的 noG/raw/signed canonical W逐值相同；主配置对raw/signed paired W差和区间均为0。

Full−Key AP 原始结果（pp）：HMM +2.200767 [−.429537,4.255062]，HCS +1.128457 [−.029287,2.626291]，README三位小数转录正确。两侧下界均非正，因此不能声称局部时序对 AP 的稳定贡献。HMM 对 lockedFull ROC 为 −1.273053 [−2.436789,−.124921]，负结论也并非仅缺充分统计功效。

相对当前8B scope-history noG，W差为+.511377 [−1.908719,3.566674] / +.351305 [−1.481881,2.486002]；AP差为−1.226859 [−2.926108,.317032] / +.591098 [−1.802679,3.041994]。与README一致，不支持普遍的 history 改善。两套历史输入的前期来源兼容审查不构成严格 fresh 因果重放，不能超出这一边界解释。

权威来源：`runs/20261213_reader_q35/scored_broad8b/<DS>/results/reader/.../metrics.json`、`paired_broad8b/<DS>/full_*/intervals.json` 及 `runs/20261213_span_audit/reader_broad8b/<DS>/intervals.json`；summary/table/README仅转录。独立证据 `runs/20261213_reader_q35/independent_broad8b_results/{check.py,checks.json}`。

已知历史缓存参考以负结论结束，不计新方法归档或重置预算，不影响正在运行的 Q35 R4；整个原始目标仍未完成。
