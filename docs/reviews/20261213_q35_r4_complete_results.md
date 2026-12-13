# Q35 R4 完整结果独立审计

2026-12-13，sc474397。**结果审计 PASS；R4 整套结果不晋级。** 两主语料均已完整，HCS 的 W 退化阻断 whole 门。此结论关闭 Q35 source family 已用满的三次修订，不授权第五个 prompt，也不表示用户原目标已完成。此前 partial 报告保持原样。本次未改方法/评测器、未重新评测或 bootstrap、未读 GT、未跑 GPU。

## 权威数据与完整性

独立检查 **258 份 canonical metrics** 及其 predictions：

| 根目录（runs/20261213_reader_q35/ 下） | 双语料文件数 |
|---|---:|
| scored_r4 | 42 |
| matched_duration_r4 | 42 |
| duration_sensitivity_r4 | 54 |
| duration_estimated_native | 60 |
| duration_estimated_r4 | 60 |

每份预测的完整视频集合与已验证 Reader 源一致：HateMM 215、HateClipSeg 118，无新增、丢失或重复。R4 HCS 来源 `r4/HateClipSeg/results` 的 completion/verification 记录 118 视频、3591 V 窗、3138 有效 S 窗，官方 Q35 非 thinking、moderation own-history、无跨查询 cache；完整运行结果已落本机，不以远端未回传记录代替结果。

matched_duration 两语料各六份固定 endpoint，与原 R4 三指标精确差 **0**。sensitivity 与四个 estimated run 各三个 80s 参考也精确差 0。四个 estimated run 的原 27 份 predictions 与对应 sensitivity 文件逐字节相同，共 **108** 份，不使用哈希。native 历史九参考复现结论继续保留在此前已冻结审计。

检查脚本和数值记录：`runs/20261213_reader_q35/independent_r4_complete/{check.py,checks.json}`。脚本首次误以为主 scorer summary 含 sensitivity 专有的合并 pass 字段，按实际 schema 改为直接检查重新计算的 whole 门后完成；未改作者代码或结果。

## 主结果与点门

主配置依旧 `q35/hmm_fixed/no_global`，权威为 `scored_r4/<DS>/results/q35/hmm_fixed/no_global/metrics.json`。

| 语料 | ROC/AP/W % | 相对锁定 Full，pp |
|---|---|---|
| HateMM | 90.078421 / 71.881560 / 76.902330 | −.148526 / +1.182263 / +.005090 |
| HateClipSeg | 74.112238 / 70.240874 / 66.518665 | +1.926266 / +1.644554 / **−2.267705** |

独立重算主 summary 全 21 个共同配置的 whole/fusion 点门，与 summary.json/table.md 一致，**没有共同 whole pass**。主配置 fusion 点门通过不抵消 HCS W 下降。HCS W 低于锁定 Full 的容许退化下界 67.786370%，不能以 AP 改善代替该指标。

## 配对区间与定位结论

两语料各七组 `paired_r4/<DS>/full_*/intervals.json` 全部核对：每组 delta 与 config 指向的 canonical A/B 指标一致，2000 有效整视频配对样本；语料数为 215/118，定义 W 的视频为 84/99。关键结果如下，单位 pp：

| 比较（Full−对照） | HateMM | HateClipSeg |
|---|---|---|
| Key AP | +3.416 [.493,6.484] | +1.924 [.585,3.377] |
| 锁定 Full ROC | −.149 [−2.186,1.817] | +1.926 [−1.727,5.811] |
| 锁定 Full AP | +1.182 [−3.245,5.491] | +1.645 [−1.876,5.402] |
| 锁定 Full W | +.005 [−2.838,2.614] | −2.268 [−5.653,.644] |
| 原 8B broad W | −.692 [−4.548,2.808] | −1.618 [−4.504,.902] |

Full-Key AP 的正下界在两个语料成立，说明有超过本身视频 key 的局部 AP 贡献；它不是整套晋级的充分条件。相同 posterior 的 noG−raw/noG−signed W 和其区间均精确为 0。HCS noG−raw ROC/AP 为 +.488 [−1.042,2.141] / +1.599 [−1.023,4.283]；noG−signed 为 +.614 [−1.817,2.742] / −.136 [−3.135,2.180]，未建立统一稳定 pooled 优势。

另外两套 W-only 文件 `runs/20261213_span_audit/{reader_q35_r4,reader_q35_r4_duration}/<DS>/intervals.json` 都已齐，全部 point delta 与实际 source metrics 相等。它们重采样 84/99 个 mixed 视频，不能把区间与上述整视频抽样混用。HCS fixed HMM−independent/moving/Gaussian/median 分别 +.923、+.667、+.249、+1.287pp，区间均跨 0；HMM 上的显著简单时序收益不能外推为双语料必要性。

BMAk2−fixed HMM 的 W 为 HMM **+.270 [−1.045,1.604]**、HCS **+.592 [−.256,1.459]**，两个点差均不足 1pp、两个区间均跨 0。这是将原文件 fixed−BMA 的差及区间正确反向后的数字。既不能证明复杂 BMA 必要，也不足以救回 HCS whole 门；不更换 R4 主配置。

## 时长敏感性和共享 q

独立从 canonical 指标重算 `duration_sensitivity_r4/summary.json` 全 27 行及 `duration_estimated_{native,r4}/summary.json` 各 30 行：转录、六格 whole 门、同 posterior fusion 门均一致，**所有共同配置 whole=false**。各 readout 的固定八时长 min/max 与 canonical 逐值一致，relative/learned 未混进固定范围。

R4 HCS 的固定八时长 W 范围为 **[65.595981,67.060649]%**，最大值仍低于 whole 所需 67.786370%。video_length/noG 为 **74.040564 / 70.210896 / 65.672801%**，learned_q/noG 为 **73.940243 / 70.133861 / 64.839477%**。这两个避免固定绝对秒数的对照也没有解决 HCS 定位下降。native 的相应负结果保持，不选某语料最优时长、不作按语料路由。

四个实际 EM 文件的序列数/transition count 与源窗口数吻合；三起点 trace 单调、均收敛，选中最大无标签 evidence，GT_read=false；原 27 路文件不变。拟合量与成本为：

| 来源 / 语料 | q | 推断 mean 秒数 | fit CPU 秒 | learned noG W % |
|---|---:|---:|---:|---:|
| native / HMM | .0084876895 | 942.542 | .285 | 76.836956 |
| native / HCS | .0174300399 | 458.978 | .077 | 64.299893 |
| R4 / HMM | .0055512165 | 1441.126 | .288 | 76.974081 |
| R4 / HCS | .0167467721 | 477.704 | .120 | 64.839477 |

这些 mean 是拟合诊断，不是新增人为 preset。选择只在同一观测下比较省略 q 无关 Gaussian 常数的 evidence，不作跨模型绝对 evidence 比较；没有根据负结果修改边界、起点或正则项。known control 的失败不重启 source family 修订预算。

## 成本与收尾

独立对完整原始 Reader 各视频 `extra.cost` 求和，与 verification.json 全部字段精确相等，calls 也等于每视频 1G+N_V+N_S：

| 语料 | G/V/S 秒数之和 | 实际调用数 | 输入 token | 图像次数 | 整进程秒 |
|---|---:|---:|---:|---:|---:|
| HMM | 4610.470821 | 7415 | 27609377 | 163017 | 4615.413626 |
| HCS | 4071.538376 | 6847 | 23940485 | 151004 | 4076.924087 |

HCS load=3.487586s、peak=18.688360GiB；正式两语料 verification calls/seconds 均为零，先前 witness 费用独立保留。CPU 对照零新增 GPU，不表示新视频 Reader 免费；EM fit_seconds 已包含在相应整体预测构建计时内，不能重复相加。

最终决策是 **R4/source family 失败收尾，3/3 修订用尽，不晋级、不第五 prompt**。结果中的局部正证据如实保留，当前锁定 Full 不变。同模型 baseline 的准备工作不等于已经完成 Rule14(f)，但当前主门已经失败，不能以未做这些追加实验回避负结论。用户原目标仍 active；本审计不涉及未来 ASR 路线，也不宣称目标完成。

报告完成前再次读取 README 已补齐的 HCS 收尾段：主数、七组配对、duration 表/区间、敏感性范围、learned q/成本及 108 份一致性表述与上述权威输出吻合。新增逐视频 GT 反例段不在本次无 GT 数值审计范围内，不将它作为失败裁定的必要依据。
