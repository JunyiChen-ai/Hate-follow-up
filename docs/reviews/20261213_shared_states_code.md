# Shared states：独立 Rule 6 科学代码审查

2026-12-13，sc474397。**PASS，含 no_sharing 数值容量门的窄修复确认。** 范围为 `model.py`、`controls.py`、`run.py`、`check.py`、README implementation clarification 和 CPU launcher。未运行正式 Gibbs 拟合、真实指标或 GPU，未读 GT；作者的全 333 输入 benchmark 不冒充本次独立检查。

## Gibbs 条件及真正进入分数的机制

weak-limit 容量 K、beta 的 gamma/K 基础质量和 alpha=1 与注册一致。每视频起点作为一个额外 restaurant；转移和起点 counts 都进入 table augmentation，table Bernoulli 概率 beta_j/(beta_j+l)，beta 条件为 Dirichlet(1/K+列 table 总数)，随后各 transition row 和 pi 用 counts+beta 更新。不存在跨视频的首尾相接转移。

Gaussian 条件更新匹配 Normal–InverseGamma：kappa=1+n、mean=sum/(1+n)、shape=2+n/2、rate=s_m²+.5*(sumsq−sum²/(1+n))；未观察通道保留 prior，不将 padding/缺 S 当零观测。发射参数、全 A 和 pi 后验样本进入 FFBS 及最终 log-domain path marginal；最终对每个 draw 按其 joint V/S mean 的正号 OR 划分 states，再积分 event/non-event probability。没有把学习出的状态只存为诊断而绕过到旧分数，也没有添加 G、VideoKey 或 rank 截距。

Table augmentation 在给定路径下对 A/pi 边缘化后更新 beta，再抽 A/pi，是相应部分折叠 Gibbs 顺序；它不是遗漏对旧 A 的条件项。iid_shared 分支改为共享 finite weak-limit mixture 的 assignment count 更新，无 transition 信息。no_sharing 使用相同 corpus scales 分别 refit；order_permuted 同时重排 V/S 和 missingness，拟合后用逆置换恢复时间，未改变源读取规则。

Dirichlet 的 1e-300 numerical floor 会改变浮点极小样本，已事前声明并累计记录；不能把它当成零数值近似误差。实测影响量、容量和 mixing 仍需在读取指标前检查。本审查不是正式链收敛证书。

## 同发射控制

raw 为每个 full draw 的 beta-weighted state mixture，event/non-event 按同一 mean sign 定义。binary 控制对两类内 beta 权重各自归一化，使用同一 draw 的 Gaussian likelihood；缺类 fallback 是注册的 unconditional NIG prior predictive。其 df=4、scale=s_m 对应 a0=2、b0=s_m²、kappa0=1，不是额外任意温度。

fixed HMM 使用 .9/.1；HSMM 用共享 `build_chain` 的 A 与初态 block，CELL×10 抵消内部单位，k2 mean=10 窗。posterior 在 log 域保留 HSMM structural zeros。MAP 是逐 draw 的固定二态 Viterbi，再平均路径，不是把 averaged marginal 逐点阈值化；README 已准确标明其有限比例读出和 endpoint ties。简单滤波作用于 raw log-odds，已在实施前明确，不能误报为滤波 probability。

constant_video 从真实 4fps 覆盖长度加权的 event/non-event log sums 求均值后 odds，不是等权窗口均值。这个常数沿全视频重复，符合对应时间排序删除控制。

## 独立关键算术验证

`runs/20261213_shared_states/independent_code/{check.py,checks.json}` 不调用作者 check.py，独立执行：

- 三状态、长度 3/1 ragged 序列及缺失通道的完整路径枚举；Gaussian emission 与 scipy density 一致，marginal 最大差 **3.3306690738754696e-16**，边际 evidence 与逐链枚举总和一致。
- semantic OR 的 log odds 与直接求状态 posterior 质量一致；同发射 fixed HMM/HSMM 各自独立构造转移并枚举，对 posterior 与 MAP 路径均匹配。
- 使用可记录的随机数接口，独立核 NIG 条件均值/方差、强制 table Bernoulli 成功时 beta 的参数及起点 restaurant 对 A/pi 的影响；count 矩阵不含视频边界。
- 17.1 秒的部分尾窗映射及 frame-weighted constant posterior 公式一致。测试中遇 structural-zero 路径的 log(0) 警告是枚举的零概率路径，不是实现产生非有限输出。

作者 `check.py` 另含 10000 次 FFBS 经验检验；本次没有把作者采样次数写成独立采样证据。静态核对 FFBS 条件为 filtered alpha_t×A[:,z_(t+1)]，ragged last/ongoing 分开处理，符合 backward sampling 条件。

## 发现问题与窄修复

初版 run.py 仅在共享分支执行“超过 5% retained draws 占满容量则拒绝”的注册 gate，no_sharing 分支没有同样验收，会允许容量不足的 per-video 消融生成正式预测。已反馈作者；当前抽出共同 diagnose，逐 no_sharing fit 保存 trace/draws/ESS/half-difference/capacity 后执行同一拒绝条件。

独立 `capacity_check.py` / `capacity_checks.json` mock 仅替换首视频 fit 与 score detail，使占满比例为 1；实际 run.py 读取 native 无标签 geometry 后拒绝，保存 diagnostics，无 results、无 SCORING_DONE。该修复未改 Gibbs 数学或主配置。容量 gate 不能代替 ESS/mixing 判断，现有诊断仍须后续数值检查。

## 数据、运行与评测边界

原 8B 源模型、完整唯一 215/118 ID 数量被检查；排序后的 rows、seqs、输出与 permutation 逆映射一致。源身份依据已有冻结 native 审计；本代码不另读取 GT 来选 cohort。4fps 使用 floor(duration×4)、帧中心和覆盖恰一次断言；缺失 S 是 NaN likelihood omission，V 要求有限。

模型/控制/run 不导入评测器或 GT。`launch/cpu.sh` 只运行该 CPU scoring，显式单线程和独立输出；canonical 评测保持后续单独 CLI，不能仅见 SCORING_DONE 就声称指标或晋级完成。output 仅允许预建 run.log/launcher.pid，其他已有文件拒绝；保存本轮源码快照而不计算哈希。cost 记录总 scoring、各 fit elapsed、无新增 GPU 和保留 Reader 成本；正式报告不得拿缓存 CPU 时间代替新视频全流程时间。

完整注册消融、同输入 readout/fusion 比较、必要性及最终门仍须真实两语料结果检验。本次 PASS 仅确认当前实现可进入正式数值检查/实验，不认证 model calibration、采样充分性或研究目标完成。
