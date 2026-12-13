# Q35 R2/R3 完整负结果独立审计

结论：**PASS，结果转录与失败判定正确；R2/R3 均不得晋级，整体目标尚未完成。** 本次仅审已有输出及报告工具，无新实验、GT 读取或方法修改；不等待或依赖尚在执行的 R3 全指标 paired 分析。

独立检查 R2 42、R3 168 个 canonical metrics 文件，共 630 个数值：summary 的指标、相对锁定 concerns/final/full 差值逐项一致，table 的 21+84 行三位小数转录正确。R3 两语料各 42 个端点文件与原 R1/R2 对应指标严格相等，共 84 文件/252 格；不只相信 reproduction 布尔值。

`history_summary.py` 每个 setting 要求 21 文件、两语料配置集合一致；whole 门要求 pooled 损失≤.5pp、W 损失≤1pp，并存在同一指标两语料都≥+1pp；fusion 门对相同 setting/decoder 的 no_global/raw pooled 指标取较高者作 .5pp 容忍比较。key-only 的 fusion 为 None。独立重判与全部记录一致，R2 的 21、R3 的 84 个共同配置 whole 全 false。组件 delta 也与主配置减对应控制逐值一致。

报告中的 point gate 不包含 CI、组件必要性、最强同模型 baseline、最终独立审查等全部晋级条件。note 明示这一边界；本次基本 whole 已失败，无论其余配对结果是否有局部正收益，均不能宣称整套通过。

| 注册主配置 | HateMM ROC/AP/W % | HateClipSeg ROC/AP/W % |
|---|---|---|
| R2 none/none fixedHMM noG | 90.415107 / 71.612079 / 74.703358 | 75.381250 / 70.864499 / 66.762126 |
| R3 Vnone/Sown fixedHMM noG | 89.679068 / 70.860571 / 77.983274 | 74.248693 / 68.922180 / 66.217269 |

README 的主值正确。R2 相对 lockedFull 的 W 为 −2.193882/−2.024244pp，均超出损失容忍；R3 HCS W 为 −2.569101pp，HMM ROC 为 −.547879pp，也不能共同通过。不是只因没有置信区间才拒绝。

W-only 原始 `runs/20261213_span_audit/reader_q35_{r2,r3}/<DS>/intervals.json` 的 source 路径和全部 point deltas 与对应 canonical W 一致，n=84/99。R3 关键差（pp）与 README 四舍五入一致：

| 主配置−控制 | HateMM delta [95% CI] | HateClipSeg delta [95% CI] |
|---|---|---|
| own/own | .125068 [−1.256294, 1.771641] | 1.112557 [−.522596, 3.281617] |
| none/none | 3.279916 [1.300029, 5.644014] | −.544857 [−1.652795, .536434] |
| matched HSMM | 1.085316 [−.147389, 2.426077] | .528343 [−.332266, 1.410339] |
| Gaussian | 5.208839 [2.010561, 8.367305] | −.060226 [−1.562320, 1.616187] |

这不支持固定模态 history 分工的共同必要性，亦不支持更复杂 decoder 的共同必要性。R2 原有 W-only 控制同样核对完成，未重算 bootstrap。

已完成 R2 全指标 paired 配置、源路径、2000 有效重采样及点差均核对；README 的 CI 转录正确。Full−Key AP：HMM +3.456991 [.854466, 6.057957]，HCS +1.983590 [.567982, 3.583344]，因此该局部门支持两侧 AP 贡献，但不抵消 whole W 失败。HCS 相对 R1 W+1.657414 [−.459333, 4.108289]，相对 lockedFull W−2.024244 [−5.267355, 1.034345]；不能将跨 0 区间改写为不劣。W-only 的 84/99 mixed-video 重采样与全视频 paired 的 215/118 重采样是不同抽样口径，README 已区分，不能混写区间。

R3 是来自已验证 R1/R2 的确定模态读数组装；端点 exact 证明组装/评分一致，不是新部署管线 fresh final run。其 branch 时间是重构成本，不包含两轮采集的全部成本，不能冒充端到端实测。本次不认定 R3 全指标 paired 已完成；后续新增区间不能自行覆盖已失败的 point/whole 条件。

权威来源为 `runs/20261213_reader_q35/scored_r2`、`scored_r3` 的各 canonical metrics 与 `paired_r2`、上述 W-only intervals；summary/table/README 仅转录。独立证据 `runs/20261213_reader_q35/independent_history_results/{check.py,checks.json}`。所有结果继续标 development-selected，不是完成原目标或新方法创新的证据。
