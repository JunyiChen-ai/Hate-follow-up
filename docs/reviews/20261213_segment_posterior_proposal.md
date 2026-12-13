# Segment posterior：独立 Rule 4 proposal review

2026-12-13。**STOP 作为新科研候选：命中规则 4 第三项“纯 calibration / 后处理 / 平滑”中的分段去噪/平滑。** 可以明确登记为已知 Bayesian segmentation 对照；不能仅凭当前整体定义将它认作候选 5。没有实现、计算候选指标、读 GT、启动 GPU 或设计替代方案。

全文审查 `experiments/20261213_segment_posterior/README.md`，并核对规则 3–4、此前 contrast-chain STOP、context/joint-states 的原机制，以及 coverage §13 的历史区别。用户冻结原 8B Reader/输入的约束得到遵守；停止输入探索并不自动使任意新增 Decoder 成为科研候选。

## 实际检索记录

本轮使用网络工具实际查询：

- `"hateful" "changepoint"`
- `"hate" "product partition" video`
- `"hateful video" "Bayesian" segmentation`
- `"Fearnhead" "hate speech"`
- `"hateful video" "changepoint" segmentation`
- `"hate" "Bayesian segmentation" video`
- `"product partition" Gaussian "denoising" posterior`
- `"hateful" "change point" localization`
- `"Bayesian" "piecewise constant" "denoising" product partition Fearnhead`
- `"hateful video localization" "Bayesian" changepoint`

核对的可读来源及边界：

1. [Fearnhead 2006 的 Lancaster 官方记录](https://eprints.lancs.ac.uk/id/eprint/8189/)明确讨论未知 changepoint 数量、段参数后验独立类模型、递推及 product-partition 关系。已打开官方记录；其链接 PDF 和 DOI 本轮打开失败，因此不声称通读该 PDF，也不凭空归属其具体 prior/求积公式。
2. [Fearnhead 2005，Exact Bayesian Curve Fitting and Signal Segmentation，作者机构 PDF](https://eprints.lancs.ac.uk/8195/1/getPDF.pdf)的搜索索引实际提供第一页内容：未知段数、段模型不确定性与后验推断，用于标准 denoising、piecewise-constant AR 和 speech segmentation。PDF 直接打开失败；这里仅依据实际可读的首页摘要，不延伸为逐式等价证明。
3. [Frécon 等，Bayesian Selection for the l2-Potts Model Regularization Parameter](https://arxiv.org/abs/1608.07739)与其 [PDF](https://arxiv.org/pdf/1608.07739)实际搜索内容将分段常数恢复明确归为 deterministic/Bayesian denoising。它不是本提案 exact estimator 的相同实现；这里用于确认“引入潜在段和 Bayesian 参数不确定性”并不使去噪脱离去噪类别。
4. [Measuring and Characterizing Hate Speech on News Websites](https://ebelding.cs.ucsb.edu/sites/default/files/publications/webscience2020.pdf)在 hateful comments 的周级数量序列上用 PELT。它是话语活动统计分析，**不是 hateful video detection/localization**，也不是所提 exact product-partition sign posterior，不能拿它误判第一项 STOP。
5. 打开 [MultiHateLoc 全文](https://arxiv.org/html/2512.10408v1)与 [LELA 全文](https://arxiv.org/html/2602.09637v1)。前者的方法围绕模态时间编码、对比对齐、动态融合和 MIL，后者为 training-free LLM localisation；本次查阅未建立它们使用当前提案的确切 Bayesian segment-sign 模型的证据。

因此，结论仅为“此次实际检索未证实确切来源方法已用于所指定 hateful-video 任务”，不是穷尽文献或保证首次。新闻评论/Twitter changepoints 与视频片内仇恨定位不能混同。

## 四类 STOP 分项

| 条件 | 裁定 | 依据 |
|---|---|---|
| 来源已用于 hateful detection/localization | 未建立 STOP 证据 | 相近 hate 活动时序分析不等于所要求的视频任务先例。 |
| 纯 ensemble | 不命中 | 原同一 8B Reader 的 V/S；对潜在 partition/q 的 Bayesian 积分不是多个独立模型对同一信号的集成。 |
| 纯 calibration / 后处理 / 平滑 | **命中 STOP** | 完整新增运算是对已有判别 margin 序列的多通道分段常数 Bayesian 去噪，再计算去噪 latent signal 的符号尾概率。 |
| 纯工程技巧 | 不单独据此 STOP | 不是只换 prompt、模型、采样率或常数。exact inference/稳定 log 表示具有实现价值，但不能使上述去噪类别自动变成独立科研机制。 |

## 为什么完整概率模型仍触发第三项

这个判断不是“只要用到平滑就 STOP”。规则 3 允许平滑成为完整方法的部件；需要检查的是**当前完整增量有没有超出去噪本身**。

当前观测始终是原 Reader 已给出的 V/S 标量判别证据；新增模型把它们写成潜在分段常数信号加 Gaussian 噪声。共边界让两通道共享去噪分段，normal-normal posterior 对段内 margin 做收缩及不确定性估计，partition/q 积分平均未知平滑分段。最后的事件仍由原 margin 的零点定义，读取同一去噪信号的正号概率并 OR。所有新增隐变量和积分都服务于这一信号恢复对象，没有在其之外建模另一种观测与 hateful 事件之间的关系。

这比 moving average 或把 Potts beta 换成数据依赖值更完整，也确实改变段内不确定性与共享边界；**不把它说成与那些算法逐式相同**。但“完整的 Bayesian 去噪模型”仍可以属于规则排除的纯平滑家族。来源是通用去噪任务并非问题；问题是当前迁移完整保留的功能也只有对现成 evidence 的去噪与其后验读出。

sign posterior 不只是对所有视频施加一个固定单调函数，它可以因 segment size/uncertainty 改变排序；本审查没有用错误的“完全保序，所以纯校准”论证。它仍是同一 latent signal 的 posterior tail functional，不能单独构成超出去噪的新任务机制。删除 VideoKey、使用统一概率尺度和声称跨视频可比性是输出定义/假设变化，不是已证明的校准，也不会单独豁免第三项。固定零点是已有语义边界，不是标签选择阈值；本审查不指控标签泄漏。

q~Uniform 的积分避免 preset mean seconds，但只是去噪 partition prior 的指定和边缘化。即使求积严格 exact、没有 duration-grid 调参，也不改变上述方法类别。求积误差、常数视频退化、尺度可识别性和长度 shortcut 都应由后续实现/数据判断，**不是本次 STOP 的理由**。

## 与历史及控制的关系

该模型不等同于 context nuisance subtraction：theta 明确作为信号保留，没有把持续正证据当 offset 减掉；也不等同于 joint carrier states 或 coverage 的 video Bayes-factor key。承认这些区别，不等于区别本身足以绕过纯平滑门。

contrast-chain 的 STOP 不是要求恢复旧 HMM，而是拒绝把只改变证据平滑的操作登记为新机制。当前方法从离散标签边惩罚换成连续信号分段后验，仍属于同一规则所覆盖的去噪功能边界。此前 context proposal 的核准针对另一个共同作用于 global/local emission 的 nuisance 解释，不是“凡有连续 latent 都 PASS”的通行证；其后来失败也不是本次否决依据。

singleton、whole-video、fixed-q、separate-partition、posterior-mean、matched unary HMM/HSMM/简单平滑、order permutation 和 constant-video 对照有实质鉴别作用；共同完整门、局部 AP CI 和复杂度必要性门也保留得当。这些保证实验可证伪，不能把同一方案从纯去噪重新分类为新候选。零新 GPU/原 Reader 成本保留的说明合理，算法准确性与运行成本应在获准的对照实现中核验。

## 可继续的范围

本提案可以作为**已知 product-partition Bayesian evidence-denoising / segment-posterior 对照**，若用户授权则按既有代码审查、完整 canonical 评测和全部负结果记录执行；不算 accepted candidate 5，不新增或重置已关闭输入家族预算。是否运行该对照由主任务授权决定，本审查不替作者实施或选择新方法。

不能只改名称、只改 claim、增加一组消融或得到性能增益，就将当前同一机制重新认作已通过的新科研方法。此 STOP 不表示冻结 Reader 下的目标无解，也不提供替代机制设计任务。
