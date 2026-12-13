# Shared recurrent states：独立 Rule 4 proposal review

2026-12-13。**PASS，限完整已注册 HDP-HMM 迁移模型的实施与测试资格。** 本次未建立四类 STOP 中任何一项；不代表效果、论文贡献或最终晋级已成立。未实现、读取 GT/候选指标、运行 GPU 或设计替代方法。原输入冻结，segment_posterior 的 STOP 不撤销。

全文审查 `experiments/20261213_shared_states/README.md`，并核对规则 3–4、twolevel 的 Gaussian EM/§15、LESS 存档代码、joint_states 和 segment_posterior 机制。

## 实际任务先例检索

本轮实际网络查询为：`"hateful video" "HDP"`、`"hateful" "hierarchical Dirichlet"`、`"hate speech" "HDP-HMM"`、`"hateful video" "hidden Markov"`、`Teh Jordan Beal Blei hierarchical Dirichlet processes 2006 HMM shared states pdf`、`"HateMM" "Dirichlet"`、`"HateClipSeg" "HDP-HMM"`、`"hateful video" "infinite hidden Markov"`。

- 提案中的 Oxford PDF 地址打开失败；成功打开并读取作者提供的 [Teh 等 HDP 论文 PDF](https://www.cs.columbia.edu/~blei/papers/TehJordanBealBlei2006.pdf)。共享离散 atoms、不同条件分布的共同成分及 HMM 扩展是原方法的一部分，不能声称由本项目首次发明。其模型对象确实包含共享 latent components 和 state-conditioned transition distributions，而不是只指定一条平滑带宽。
- [Fox 等 sticky HDP-HMM](https://arxiv.org/abs/0905.2592)已有 speaker diarization 应用及 truncated blocked sampling；本提案不含 sticky diagonal，不可借其题名暗示采用了该额外项。该来源不是 hateful-video 先例。
- 搜索命中 [SocialHaterBERT](https://www.sciencedirect.com/science/article/pii/S0957417422024654)，涉及 Twitter 文本、用户关系及 topic modeling；另命中 [code-mixed Hindi–Marathi–English hate speech 的 CHDP 工作](https://journals.sagepub.com/doi/10.1177/1088467X261469651)，摘要涉及文本/emoji 的 topic semantics。它们提醒我们不能声称“Dirichlet process 从未用于 hate”，但不构成当前完整 HDP-HMM 已用于 **hateful video detection/localization** 的证据。
- 搜索出现的 MultiHateClip 聚合页混有其他文章的 HMM audio-keyword 摘要，不能把这种聚合误读为其方法。针对 HateMM/HateClipSeg/infinite-HMM 的查询未提供可靠确切视频任务先例。

因此只能表述“本轮检索未证实指定完整模型的已有 hateful-video 应用”，不能保证穷尽或首次。

## 历史机制核对

**twolevel 已经跨视频共享并学习 Gaussian 参数。** 其 §2 明确在整个语料 EM，学习每模态发射、初态和转移；§15 的 s_noslip 也学习发射/起点/rates。故“首次跨视频统计共享”“首次无标签 Gaussian HMM”“首次学习时长”均不成立。本提案可审查的完整区别是：未预先固定两个语义类或少量 carrier signature，而由共同随机权重、联合 V/S 发射和每状态后继分布发现一个可重复访问的 regime 集合；这些状态在时间上不必连续一次用完，也不只对应预命名的 hate/normal。

LESS 检查到 `archive/experiments/idea_discovery-2026-08/idea_discovery/run_less.py` 为两态 categorical latent-label model 加 sticky decoder；`project_less_hierarchical.py` 为视频 propensity/残差分解。还检查了名字容易混淆的 `project_pos_less_latent_regime.py`：它对视频级几何/共识统计做 KMeans，决定是否替换已有区间，不是窗口级反复重访状态的联合 emission/transition 后验学习。没有发现这些文件已实现当前完整模型；存档程序未执行。

joint_states 的五类 carrier/signature 在运行前固定，额外 J 与 applicability/global 因子参与；当前只用原 V/S，拟合状态发射及后继，不是简单把五类改名。segment_posterior 则每段新建均值，段结束后不保留可复用 state 身份；当前同一 state 的发射与 outgoing transition 会被间隔很远及其他视频的访问共同更新。这是模型依赖结构的改变，不能仅凭同样有 Gaussian 潜变量将二者判为同一提案。

## 四类 STOP

| 条件 | 裁定 | 原因 |
|---|---|---|
| 来源已用于 hateful video detection/localization | 未建立 | 实际搜索的文本 hate/topic 工作不等于指定视频任务的 HDP-HMM 应用。 |
| 纯 ensemble | 不命中 | 单一原 8B 的 V/S；同一生成模型内参数 draws 的积分不是多个独立 encoder/predictor 对同信号投票。 |
| 纯 calibration / 后处理 / 平滑 | 当前完整提案不命中 | 联合估计跨视频可重访的状态集合、其观测分布及有向 successor 结构，不只是对既定 unary 分配局部连续性权重或每视频重新分段去噪。 |
| 纯工程技巧 | 不命中 | 不是只改模型、prompt、采样、常数或状态上限；迁移的是完整共享状态生成模型。 |

通过第三项不是因为用了 HDP 名称、概率公式或更复杂推断。实际区别在于 **共享状态身份、观测分布与后继关系成为联合发现的对象**。其推断当然包含 temporal smoothing，但全部增量不能约化为给既有标量曲线选择平滑强度。最终 sign event 本身没有新意，也不提供额外任务校准保证。

规则允许完整模型从其他任务迁移，不要求 proposal 阶段证明优于历史 Gaussian EM。也不能以“可能只学到两个状态”“可能识别不出 hate”“或许最终仍等价平滑”“可能过拟合语料尺度”提前 STOP；这些是注册的 matched iid、no_sharing、order disruption 和强时序对照要检验的问题。若实际贡献最终只剩简单 unary 变换或平滑，则按必要性门删除/降级，不能凭本次 PASS 保留无贡献复杂度。

## 实施前边界与必要澄清

1. 保留 README 当前披露：K=20 是有限 weak-limit 计算容量，alpha/gamma/kappa 等仍是结构先验，不是“没有参数”或已证合理的 hateful 概念数。条件于已发现状态的转移间接决定 dwell，因此“无显式 preset 秒数”准确，“无 duration 假设”不准确。
2. 共享本身已见于 twolevel，完整未知 regime/successor 迁移才是本次通过范围。不能在结果中把 iid shared emitters 已解释的收益重新归给 successor，也不能把状态数扩展单独称原创。
3. Gibbs/weak-limit、有限 draws、ESS、容量和稳定 event/non-event 汇总属于后续规则 6 实现/数值验收。尤其空语义类或所有 retained draws 同号时，不能以未注册 clipping 掩盖非有限 score；本报告不预判这些现象会出现，也不据此 STOP。
4. 当前原理及 controls 已明确，未要求增加新方法。主输出保持无 VideoKey 的模型 posterior；no_sharing 的真实 refit 成本、参考语料依赖、所有 rejected/nonconverged 情况和全部控制必须如实记录。默认 posterior 不等于经验证的任务校准。

原 whole/fusion、两语料同指标必要性、Full−constant AP 区间、最新同类对照和完整成本门继续有效。此 PASS 仅允许按当前完整提案推进，不能撤销 segment STOP、重开已冻结输入家族、跳过独立代码审查或声称用户目标已经完成。
