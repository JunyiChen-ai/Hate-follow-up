# 固定时长敏感性：已完成部分结果独立核验

2026-12-13，sc474397。**性能转录、完整性、复现及点门核验 PASS。** 覆盖 native 两语料和 R4 HateMM；R4 HateClipSeg 未完成，因此不判定 R4 双语料稳定性、整体通过或失败。未运行 GPU、评测或重采样，未读取 GT，仅核对既有预测与 canonical 输出。未修改方法或选择 test-best 时长。

## 完整性与端点

权威根为 `runs/20261213_reader_q35/duration_sensitivity_<reference>/<DS>/results`。native HateMM/HateClipSeg、R4 HateMM 各有 27 个 canonical `metrics.json`，共 81 个；逐份 predictions 与对应源成功记录的 ID 集合相等、无重复，分别为完整 215/118/215 视频。每个 run 的三个 80 秒读出均与其 `matched_duration_<reference>/<DS>/results/fixed_hmm` 参考三指标精确相等，重算最大差为 **0**，与 reproduction.json 一致。

## 全部固定八时长范围

以下均为百分数，[最小,最大]，只含固定八时长，不混入 video_length。源为上述根的 `<mode>/<readout>/metrics.json`；native 另与 summary.json 范围逐值比对一致。

| 来源 / 语料 / 读出 | ROC 范围 | AP 范围 | W 范围 |
|---|---|---|---|
| native / HMM / noG | [88.730,89.267] | [68.409,70.095] | [69.613,77.573] |
| native / HMM / signed | [89.918,90.324] | [69.628,71.086] | [69.613,77.573] |
| native / HMM / raw | [86.099,87.865] | [63.559,66.452] | [69.613,77.573] |
| native / HCS / noG | [74.888,75.363] | [70.994,71.342] | [66.099,69.353] |
| native / HCS / signed | [71.968,72.244] | [68.408,68.631] | [66.099,69.353] |
| native / HCS / raw | [74.295,75.394] | [69.017,70.120] | [66.099,69.353] |
| R4 / HMM / noG | [89.679,90.110] | [70.690,71.931] | [71.417,77.226] |
| R4 / HMM / signed | [91.006,91.317] | [71.831,72.833] | [71.417,77.226] |
| R4 / HMM / raw | [86.753,88.094] | [65.860,68.553] | [71.417,77.226] |

README 所列 noG 范围与 canonical 数字一致，native table.md 全 27 行按展示精度一致。每个固定后验的三读出 W 相同；pooled 排序则受 key 影响。

## 共同门与方向

独立由锁定 Full 与每行 canonical metrics 重算 native 全部 27 行的 whole/fusion 点门，均与 summary.json 一致：**whole 全部 false，noG 的 fusion 全部 true，signed/raw 的 fusion 全部 false，故没有共同通过项**。三个读出的 passing_fixed_seconds 均为空，only_80_passes 和合并 gate_flips 均 false；video_length 也未通过 whole。这里 false gate_flips 表示始终没有通过合并门，不代表指标对时长不敏感。

native HMM 的 W 从 32s 的 74.591 经 80s 的 77.083 到 160s 的 77.573，总体受益于更长 dwell，但非严格单调（96s 有回落）。native HCS 则 32s 为 69.353，80s 为 67.785，160s 为 66.099；32s 的 noG ROC/AP 也高于后两者。README 的反向时长偏好描述有数据支持，不能把两语料各自最优值拼成统一配置。

无绝对秒数的 video_length/noG 实际为：

| 来源 / 语料 | ROC / AP / W % |
|---|---|
| native / HMM | 89.278 / 70.034 / 78.064 |
| native / HCS | 74.769 / 70.926 / **65.343** |
| R4 / HMM | 90.136 / 71.976 / 78.002 |

这些数值与 README 一致。以视频窗口数代替绝对秒数没有解决 native HCS 定位下降，且依旧是一种 dwell 假设，不是无需验证的无参数方案。

R4 HMM/noG 的 40/64/80/96/128/160 秒均满足 HMM 单侧 whole 点数值条件；16/32 秒不满足。因此已完成 HMM 数据不支持“唯独 80 秒才能过单侧门”，但也不足以证明双语料鲁棒性。原 80 秒主配置继续冻结；没有以最大 AP/W 替换主结果。

## 成本与边界

cost.json 的三次预测构建总耗时分别为 native HMM 5.153s、native HCS 4.817s、R4 HMM 5.152s，均不含 canonical 评测，零新增 GPU，原 Reader 成本保留。README 约 .58–.64s/模式的描述应限定于非 independent 固定模式及 video_length：16s 精确 independent 快路实际为 .108/.099/.107s，其他模式约 .577–.636s。该小处成本表述已反馈作者，不影响性能/门结论。

独立核验脚本和完整数值在 `runs/20261213_reader_q35/independent_sensitivity_results/{check.py,checks.json}`。本报告是开发期敏感性证据的部分审计；未获得 R4 HCS、最终 CI 和其它最终门时，不得声称任务完成或整体稳定。
