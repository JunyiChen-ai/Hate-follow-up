# Global semantics 结果独立审计

结论：**PASS，负结论成立；未过 whole/fusion，不晋级。** 只读取已有预测、canonical metrics、配置和六组 paired intervals，未运行新实验、bootstrap 或读取 GT，未改方法。

两语料各 13 份 metrics 完整。README 主 fixed_hsmm/broad 的 ROC/AP/W 转录正确：HateMM 90.700790/71.127155/76.655011%，HateClipSeg 73.655553/69.614639/67.884301%。相对 lockedFull 差分别为 +.473843/+.427858/−.242229pp 与 +1.469581/+1.018319/−.902070pp。两语料没有同一指标共同提升至少 1pp；独立遍历全部 13 个共同配置，whole point gate 均失败。

主配置 HCS 相对 no_global 的 ROC/AP 为 −1.407999/−1.565937pp，超出 .5pp fusion 容忍值。虽然其 paired CI 跨 0，原 point gate 仍失败；不能借统计不显著将其改判为不劣。fixed_hmm/broad 的 README 数值与相应文件一致，亦不能救回共同门。

独立逐视频检查两种 decoder 的全部 333 预测：broad/scope/no_global 与 raw 的 rankdata 及 ties 完全一致；同 decoder 的 W 不变。两语料每组六个 scope/no_global/raw 输出各三指标，与原 contrast_control 对应 canonical metrics 逐值 exact，累计 36 格；并非只相信 reproduction.json。固定全局输入仅改变跨视频排序，没有恢复局部排序。

六组 paired config 的 A 均指向本次 fixed_hsmm/broad，B 分别是 key_only/broad、fixed_hsmm/no_global、fixed_hsmm/scope；seed20261213、2000 replicates，实际 valid2000，视频数215/118、within-defined84/99。全部 delta 与对应原始 metrics 差在 1e-12 内一致。关键 AP 差及 95% CI（pp）如下：

| A−B | HateMM | HateClipSeg |
|---|---|---|
| Full−Key | 1.889491 [−.352864, 4.266720] | 2.012332 [.790762, 3.201619] |
| Broad−no_global | 1.377832 [−.471702, 3.410681] | −1.565937 [−3.891306, 1.233689] |
| Broad−scope | .297768 [−.804705, 1.390688] | 1.109308 [−.077749, 2.413218] |

因此 HateMM Full−Key AP 区间跨 0，原双语料 AP 局部贡献门仍未通过。HCS broad−scope 的 ROC 差为 +1.582081pp，但 CI [−.205270, 3.635295] 同样跨 0。README 的“improves / explains part”只能指本次历史缓存的点估计关系，不能读成已证实的因果解释或显著收益；其历史兼容性限制和不采用决定已明确。

配置中 local_source 指向原 8B scope-conditioned 缓存，global_source 指向 measure_vl_aligned 产生的同 8B broad 缓存，posterior_source 指向 contrast_chain/r1/<DS>；未指向 Q35、Omni 或新音频来源。此前 source 字节身份/同 runtime 不能由 token 数证明的限制仍有效，不能用这些失败结果声称严格硬件重放的因果试验。未进行 fresh G 不构成对已通过方法的遗漏，因为本配置尚未通过基本保留门。

权威路径：`runs/20261213_global_semantics/r1/<DS>/results/<mode>/<readout>/metrics.json` 及 `runs/20261213_global_semantics/paired/<DS>/<comparison>/intervals.json`。独立逐值/保序证据：`runs/20261213_global_semantics/independent_result_audit/{check.py,checks.json}`。这是输入诊断结果核验，不是新候选、预算重置或最终晋级审查。
