# Q35 R4：HMM 已完成结果独立核验（部分结果）

2026-12-13，sc474397。**结果转录与复现审计 PASS；不作晋级结论。** 本报告只覆盖已完成的 native 两语料 duration 复现和 R4 HateMM。HateClipSeg R4 尚未完成，不据单侧结果判定全家族成功或失败。未运行新模型、bootstrap 或评测，未读取 GT；仅核对既有 canonical metrics、预测身份、配置和区间输出。

## 完整来源与复现

独立逐项打开参考 metrics 重算差值，而非只相信 reproduction.json：

| 输出根（均在 runs/20261213_reader_q35/） | canonical 文件 | 参考数 | 三指标最大差 | 完整视频数 |
|---|---:|---:|---:|---:|
| matched_duration_native/HateMM/results | 21 | 9 | 0 | 215 |
| matched_duration_native/HateClipSeg/results | 21 | 9 | 0 | 118 |
| matched_duration_r4/HateMM/results | 21 | 6 | 0 | 215 |

每份输出 predictions 的视频集合与相应源成功记录一致，未发现丢失、重复或新增视频。native 源为 `runs/20261209_unified_elegant/iter1a_unified_verdict/main` 的原 Qwen3-VL-8B，参考为 `runs/20261213_concerns/final/<DS>/results`。旧参考 config 明确由 `audit_20261213.py` 生成，mu=1、uniform grid-pair prior、dyadic 下界及追加 N、初始相位 .5，与这次注册一致；不是把更早 decoder_clean 的 geomspace/MU0 设置冒充本轮公式。R4 源为 `runs/20261213_reader_q35/r4/HateMM/results`，固定 endpoint 参考为 `scored_r4/HateMM/results/q35/{hmm_fixed,hsmm_fixed}/{no_global,signed_global,raw_posterior}/metrics.json`。

概率与原 R4 log-odds 的逐帧值仍不同，但实际 canonical 三指标严格相等，已通过此前要求的复现门。没有据此声称两份预测数组数值相等。

## R4 HMM 主结果与全部七组配对

主固定 HMM/noG 的 ROC/AP/W 为 **90.078421 / 71.881560 / 76.902330%**。来源 `scored_r4/HateMM/results/q35/hmm_fixed/no_global/metrics.json`。相对锁定 Full 为 −.148526 / +1.182263 / +.005090pp：HMM 单侧点条件满足，但几乎零 W 差不是定位提升证明，两语料门仍待 HCS。

下表为 Full−比较项，单位 pp，括号为 95% 配对区间；原始路径统一为 `runs/20261213_reader_q35/paired_r4/HateMM/full_<比较项>/intervals.json`：

| 比较项 | ROC | AP | W |
|---|---|---|---|
| key_only | +.540 [−.220,1.448] | +3.416 [.493,6.484] | +26.902 [22.149,31.376] |
| locked_full | −.149 [−2.186,1.817] | +1.182 [−3.245,5.491] | +.005 [−2.838,2.614] |
| broad8b | +1.125 [−.866,3.148] | +3.103 [−1.293,7.406] | −.692 [−4.548,2.808] |
| own_r1 | −.600 [−1.436,.129] | −.617 [−2.610,1.192] | −.956 [−3.574,1.281] |
| none_r2 | −.337 [−1.283,.538] | +.269 [−1.890,2.269] | +2.199 [.413,4.322] |
| raw_posterior | +1.993 [.304,3.889] | +3.365 [−.479,7.268] | 0 [0,0] |
| signed_global | −1.215 [−2.690,.032] | −.923 [−3.809,1.959] | 0 [0,0] |

逐项核对了 config 指向的 A/B canonical metrics 与 delta；七组均 215 视频、84 个定义 W 的视频、2000 有效配对样本，固定 seed=20261213。README 当前七组数字按三位小数转录正确。Full-Key 的 AP 正下界只成立于此处 HMM；相对原 8B broad 的三指标区间均跨零，不能声称 checkpoint 替换稳定胜出。相同 posterior 的 raw/noG/signed W 完全相同，符合视频内保序性质。

独立 W-only 路径 `runs/20261213_span_audit/reader_q35_r4/HateMM/intervals.json` 使用 84 个 mixed 视频重采样，不能与上述从 215 视频重采样所得 W 区间混写。其 fixed HMM 减 HSMM/independent/moving/Gaussian/median 分别为 +.133 [−.961,1.193]、+5.486 [1.874,9.270]、+6.009 [2.695,9.583]、+4.828 [1.432,8.428]、+5.331 [1.828,9.185]。README 对这些区间的转录正确：支持本语料上简单时序耦合优于几个简单局部对照，不支持显式 duration/BMA 的必要性。

## 同输入 duration 结果

权威文件为 `matched_duration_r4/HateMM/results/<mode>/no_global/metrics.json`，README 七行 ROC/AP/W 均匹配至展示精度：

| 模式 | ROC | AP | W |
|---|---:|---:|---:|
| fixed_hmm | 90.078421 | 71.881560 | 76.902330 |
| fixed_hsmm | 90.072404 | 71.795784 | 76.769614 |
| bma_k2 | 90.101505 | 71.965703 | 77.172016 |
| map_k2 | 89.989113 | 71.552172 | 75.351142 |
| uniform_k2 | 89.336289 | 67.629690 | 65.554318 |
| bma_k1 | 90.069452 | 71.624776 | 76.200914 |
| bma_k1_grid2 | 90.064792 | 71.743046 | 76.646454 |

审查期间 duration W-only 已完成，来源 `runs/20261213_span_audit/reader_q35_r4_duration/HateMM/intervals.json`。fixed HMM−各项为：

| 比较项 | W 差及 95% 区间（pp） |
|---|---|
| fixed_hsmm | +.133 [−.961,1.193] |
| bma_k2 | −.270 [−1.604,1.045] |
| map_k2 | +1.551 [−.400,3.451] |
| uniform_k2 | +11.348 [6.772,16.437] |
| bma_k1 | +.701 [−1.622,2.925] |
| bma_k1_grid2 | +.256 [−1.602,1.810] |

已从 source aliases 的 canonical metrics 独立核对每个 point delta。BMAk2 的 .270pp W 优势既不足原必要性幅度，也无正方向稳定区间；不能据此升级复杂机制，也不能将这句话外推为所有输入或 HCS 的结论。此结果不修改 R4 主配置。

机器可读核验记录及检查脚本在 `runs/20261213_reader_q35/independent_r4_partial/{checks.json,check.py}`。截至本报告，两语料最终主门、同模型强 baseline 与最终完整声明条件均未因此完成；状态只能为进行中。HCS 后续结果另作正式 addendum。
