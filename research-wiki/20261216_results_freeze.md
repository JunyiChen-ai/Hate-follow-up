# HateSpan 修订用结果冻结 · 2026-12-16

[工作簿](../runs/20261216_freeze/tables/Results_Freeze.xlsx) · [10 张表与 7 幅图逐项清单](../runs/20261216_freeze/tables/RevisionMap.csv) · [来源索引](../runs/20261216_freeze/tables/Sources.csv) · [复现说明](../experiments/20261213_hatespan_fix/FREEZE.md)

本次冻结修复版的数值、比较口径和图表输入，未修改论文。12 月 14 日的补实验清单漏掉了附录的小参考池和跨语料迁移。两组都需要按新方法重新估计参考分布。原始点估计只认 Sources 指向的 metrics.json。下文四舍五入到两位，差值先按原始精度计算。

## 1. 先改主表与数据说明

[主表](../runs/20261216_freeze/tables/Main.csv) · [原稿差异](../runs/20261216_freeze/tables/MainChanges.csv) · [数据分母](../runs/20261216_freeze/tables/Data.csv)

4 fps，development-selected。ROC 和 AP 为 pooled frame 指标，W 为含正负帧视频的宏平均 ROC-AUC。三项均为百分数。主数据为前两行，DeHate 单列外部验证。

| 数据集 | 评测视频 / 可算 W | ROC | AP | W | 相对朴素 Qwen 的 ΔW 和 95% 区间，百分点 |
|---|---:|---:|---:|---:|---:|
| HateMM | 215 / 84 | 89.92 | 70.21 | 77.15 | +15.37 [9.10, 21.80] |
| HateClipSeg | 118 / 99 | 74.21 | 70.08 | 68.60 | +7.42 [3.48, 11.64] |
| DeHate | 1,151 / 222 | 76.73 | 20.19 | 67.20 | +6.69 [2.86, 10.47] |

- 原稿 19 行基线在一位小数精度下均能复现。Full 九格改八格，只有 DeHate W 显示值不变。两行差值和最佳标记一起重算。九格均高于各自最强零标签对照的点估计。DeHate ROC、AP 分别低于弱监督 CLARA oracle-B 0.94、0.28 个百分点。
- 对朴素 Qwen，两个主集的 W 均有明确提升。HateClipSeg 的 ROC 和 AP 差值区间分别为 [−0.14, 7.61]、[−1.84, 7.26]。不宣称各指标均显著。所有区间见 [PairedCI](../runs/20261216_freeze/tables/PairedCI.csv)，均为固定预测的 2,000 次视频配对重采样，未校正多重比较，不能消除开发选型偏差。
- 训练和验证分母注明弱监督名单来源。SAGE / CLARA 的 HateMM、DeHate 验证集分别有 109、668 条。HateClipSeg 排除截断的 yt_NzvfkIYS5Yg 后评测 118 条。DeHate 的 1,341 条用于无标签参考分布，实际评测 1,151 条。

## 2. 两组附录结果

[小参考池](../runs/20261216_freeze/tables/Buffer.csv) 以排除当前查询的 exclude 为主。下表是五次抽样的 W 均值，完整三指标及样本标准差见链接。pool 允许已入池的查询参与估计，作为敏感性对照。

| 数据集 | 10 条 | 20 条 | 50 条 | 100 条 | 同域全池 |
|---|---:|---:|---:|---:|---:|
| HateMM | 74.30 | 76.16 | 76.45 | 76.77 | 77.15 |
| HateClipSeg | 67.05 | 68.50 | 68.75 | 68.61 | 68.60 |
| DeHate | 66.93 | 67.41 | 67.32 | 67.46 | 67.20 |

50 条时九格均值与全池的绝对差最大为 0.70 个百分点，但 HateMM W 的种子间标准差仍有 1.55。10 条时 HateMM W 下降 2.85。可支持有限参考池下逐视频推断，仍需要完整视频上下文。避免宣称因果流式、50 条已收敛或与全池等效。

[跨语料](../runs/20261216_freeze/tables/Transfer.csv) 的六方向等权均值为 **80.10 / 53.44 / 70.21**，同域三组均值为 **80.28 / 53.49 / 70.98**。跨域只用源池估计总体参数。必须同时报告方向差异。以 HateClipSeg 为源、HateMM 为目标时，W 相对同域下降 2.25 [0.51, 4.15] 个百分点。反方向下降 1.87 [0.56, 3.27]。两种异域参考池在 HateClipSeg 上的 ROC、AP 也均有下降。原稿跨域均值及无损迁移措辞均需更新。

[弱监督复核](../runs/20261216_freeze/tables/TransferCheck.csv) 使用 MultiHateLoc、CLARA、SAGE 各自的源域 best checkpoint。每个模型 9 对源目标 × 3 个种子，重新导出预测并统一评测。MultiHateLoc 与 CLARA 逐种子完全一致，SAGE 逐种子最大绝对差为 0.0194 个百分点，冻结表使用重评值。主表 oracle-B 使用测试集选 checkpoint 或分支，不能用来填迁移表的对角线。

## 3. 再改消融、图和文字

1. [消融](../runs/20261216_freeze/tables/Ablation.csv) 与 [敏感性](../runs/20261216_freeze/tables/Sensitivity.csv) 对应双链 HMM 和居中后验。删去旧 BMA、k 网格，80 秒仅留作固定时长对照。相对独立窗口，HateMM W 增益为 7.50 [3.68, 11.22]，HateClipSeg 为 1.73 [−0.57, 4.20]。相对共享链，HateClipSeg W 增益为 3.36 [1.18, 5.74]。两个主集上有界整合相对 unbounded 分别提高 AP 19.72 和 5.58，W 不变。按模块分别说明视频间排序和片内定位。
2. [七个骨干](../runs/20261216_freeze/tables/Backbones.csv) 分开列 Direct 和 Local Joint。[计时](../runs/20261216_freeze/tables/Cost.csv) 只列同一张 5090、同 12 条 HateMM 视频的推理秒数和单独重放的后处理毫秒数，排除预处理。图中精度来自全量 HateMM。
3. [案例](../runs/20261216_freeze/tables/Cases.csv) 用逐帧文件重绘。hate_video_375 和 bit_zsfmIGKVw4JU 的全片 W 为 84.89、78.75。MultiHateLoc 标明种子。错误案例 non_hate_video_572 由时长和四处画面匹配推定，缺原始制图清单，仅作定性示例。纯负视频 W 留空。
4. 最后同步方法、摘要、引言和结论。逐条核对测试集参与开发、外部验证的无标签参考池、弱监督选择协议和计时范围。
