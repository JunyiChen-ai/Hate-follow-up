# Contrast-chain 独立 Rule 4 proposal review

2026-12-13。结论：**STOP 作为新候选方法；命中规则 4 第三项“纯 calibration / 后处理 / 平滑”中的纯平滑。** 可作为已知、保边的同输入平滑对照或简化诊断，不能凭这一运算登记为候选 5 的新科研方法。本审查没有实现、读取候选指标、运行 GPU 或修改 Q35 R2。

审查对象是 `experiments/20261213_contrast_chain/README.md` 的固定初版。判断依据是已定义运算的性质，不是预测它会失败、退化或不可识别；即使它取得实测增益，本次规则分类也不因此改变。

## 实际检索与来源核对

本轮实际网络检索的查询为：`"hateful" "temporal localization" "conditional random field"`、`"hate video" "Potts"`、`"hateful" "contrast-sensitive"`、`"temporal localization" "edge-aware" smoothing hate`、`"HateClipSeg" CRF smoothing`、`"hateful video" "graph cut"`、`"hateful video" "Potts" "GrabCut"`、`"hateful video" temporal localization MultiHateLoc`。前几项返回多项无关结果，不能当作找到先例。检查了下列论文及实际源码：

- [Boykov–Jolly 2001 原文](https://my.eng.utah.edu/~cs7640/readings/boykov_iccv01.pdf)：区域项加非负相邻标签不一致惩罚；相似观测的惩罚大、差异大时小，原任务含交互约束。
- [GrabCut 2004 原文](https://pub.ista.ac.at/~vnk/papers/grabcut_siggraph04.pdf)：式 (4) 的 contrast-sensitive smoothness 与式 (5) 的邻接平方差均值尺度，直接对应本提案保留的部分。原文另说明 gamma=50 来自 15 张图像的 GT 优化。提案不继承交互标签、外观估计或该 GT 选出的 gamma，这点表述正确。
- [OpenCV GrabCut 源码](https://raw.githubusercontent.com/opencv/opencv/4.x/modules/imgproc/src/grabcut.cpp)：`calcBeta` 计算平方差均值倒数尺度；`calcNWeights` 计算 gamma 乘指数差异权重。所提一维公式正是这种已有平滑项在等间距链上的形式。
- [LELA 全文](https://arxiv.org/html/2602.09637v1) 与 [MultiHateLoc 全文](https://arxiv.org/html/2512.10408v1)：前者方法围绕多阶段 prompting/composition matching，后者围绕模态时间编码、对比对齐、动态融合及 MIL；本次检索没有建立它们已使用所提确切 Potts 转移的证据。不把其一般时间建模与本公式混同。

因此只可说“本次检索未证实该确切迁移已有 hateful detection/localization 使用”，不能声称穷尽全部文献或保证首次。

## 四类 STOP 分项

| 规则 4 条件 | 裁定 | 理由 |
|---|---|---|
| 来源已用于 hateful detection/localization | 未建立 STOP 证据 | 上述实际检索没有找到可靠确切先例。 |
| 纯 ensemble | 不命中 | 同一原 8B Reader 的 V/S 与既有 OR，没有加入独立模型对同一信号的判断。 |
| 纯 calibration / 后处理 / 平滑 | **命中 STOP** | 唯一新增机制是从已有标量 unary 的邻接差异计算经典保边平滑强度，再对这些 unary 做链式平滑。没有在该变化之外提出新的任务机制。 |
| 纯工程技巧 | 不另据此 STOP | 不是仅改 prompt、编码器或分辨率；已有概率推断的严谨实现也不自动构成新增科研机制。 |

本案并非因为用了经典部件就被否决。关键是完整增量仍只有平滑：输入、unary、模态关系、OR 和视频读出均保留；变化全部落在标签相邻一致性惩罚。将其写为 conditional path density 或用 exact marginals 代替 MAP，并未增加另一种解释或观测机制。对固定观测，pair potential 的对角为 1、非对角为 exp(-beta_i)；每行归一化得到 switch=1/(1+exp(beta_i))。行归一化因子与标签无关，所以其后验就是同一 unary 下的观测相关、非齐次二状态链平滑。beta=log9 与 fixed HMM 的 .1 切换对应成立，但这是同一平滑器族的关系。

规则 3 允许平滑作为显式部件并做消融，与规则 4 不允许把“纯平滑”作为新候选并不矛盾。每视频无标签尺度也不触犯标签拟合禁令；合法无标签计算不等于通过 novelty 门。

## 可做范围

注册的 mean-strength、shifted-multiset、fixed HMM/HSMM 和 pre/post 简单平滑比较适合作为对照诊断，能够检验平均强度与权重位置的贡献。零新增 GPU 的成本描述合理，仍须计原 Reader 成本。这些优点不能豁免规则 4 第三项。

若作者继续运行，只能明确作为已知 contrast-sensitive Potts 平滑控制或输入不变的 Integrator 诊断，接受既定代码审查和统一评测；不能以改名称、增加消融或得到增益把同一方案重新认作新候选。此报告不设计替代方法，不要求额外变体，不对正在进行的 Q35 R2 作任何变更。
