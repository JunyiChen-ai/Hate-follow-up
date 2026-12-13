# Shared states posterior/controls 数值加速：独立窄审

2026-12-13。**PASS（数值实现范围）。** 仅审 `fast_posterior.py`、`fast_controls.py` 与原 posterior/controls 的对应关系；未审尚未实现的 mixing 改进，未跑正式拟合、GT、指标或 GPU。当前 run.py 仍导入原 semantic_scores/matched，本报告不声称在跑任务已切换。

scaled forward 沿用原函数。backward 每步按当前向量和归一化，替代原 log-backward 的任意公共缩放；与 normalized alpha 相乘再归一化，公共因子抵消，因此 group posterior 与原模型相同。对每个视频只处理真实长度，padding 不反向影响末帧。event/non-event 直接对相应 states 求和，没有换 semantic 定义。

任何有效时刻的某组质量≤1e-250 或非有限，会将**该视频全部真实时刻**回退到原 log-domain posterior，不是只补坏帧。scaled forward assertion 失败则全部视频回退。原类别为空的 -inf group mass 保留，未用阈值当作概率 floor；跨 draws 汇总及最终 finite-score 规则与原版一致。极端状态权重可能在 scaled 运算中下溢，注册 fallback 的目的就是保住稀有语义组；不能将普通路径称为逐位精确计算。

matched_fast 的 emission 分组、组内 beta 归一化、缺类 prior predictive、HMM/HSMM 转移均未变；数值 fallback 与缺语义类 fallback 分别计数。batch Viterbi 分开处理长度已结束与尚在回溯的视频，argmax 的首索引 tie 规则和原逐视频实现一致，最后仍平均各 draw 的路径。

独立检查：`runs/20261213_shared_states/independent_fast_delta/{check.py,checks.json}`，未复用作者检查脚本或实际语料：

- 30 组四态、长度 1/2/7 ragged 序列；包含普通和幅值约 900 的极端 log-emission。对原 log posterior 的有效帧两组 log mass 最大差 **1.1368683772161603e-13**，极端组累计 23 次 video-draw fallback。
- 空语义类触发整视频 fallback 并保持 -inf；结构零转移造成 scaled forward underflow 的例子也成功回退。
- 5 组合成 Gaussian 参数 draws、长度 1/2/8、含缺 S：full/raw、matched HMM/HSMM 在 1e-12 内一致；MAP 每帧精确相等，零 emission 的并列路径处理也精确一致。

作者另有真实 333 输入×200 draws 的比较记录，本报告不把它当成独立重跑证据。加速前后一般浮点数并非逐字节一致；未来正式评测若要求旧指标复现，仍应按既定实际门核验，不可仅用小数误差界替代排名/tie 的检查。

padding 的返回 log-group 值在 fast 路径置零，原版可能保留未定义 padding 的类别比例；这些不是有效视频帧，当前所有结果切片和诊断 valid mask 都排除它们，因此不改变输出。只有真实长度部分可用于加速等价声明。

本次变更只降低后验/对照计算成本，不改变 Gibbs 链、不增加有效样本，也不解决 HCS long 的 mixing 问题。不能把加速 PASS 当成数值精度验收或允许读取 GT 的许可。
