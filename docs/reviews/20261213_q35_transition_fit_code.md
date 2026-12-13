# 单一共享 transition EM：独立窄代码审查

2026-12-13，sc474397。**PASS。** 审查 `transition_fit.py`、`duration_sensitivity.py --fit-transition`、`summarize_duration.py` 可选 learned_q 路径及 README 注册。没有运行真实语料拟合、真实指标、GT 或 GPU；仅独立合成 CPU 验证。该项是已知 HMM 对照，不构成新方法或替换原 80 秒主配置。

## 边际似然与 EM

固定观测 LLR x=2u，对两状态使用相对 emission [1,exp(x)]，减去 max(x,0) 后计算并在 log-evidence 中加回 offset。它与固定 Gaussian ±1/unitvariance 的证据只差一个与 q 无关的观测常数，适用于同一数据上的 EM 单调性及三起点比较；日志中的 log_evidence 不应当成带完整 Gaussian 常数的绝对密度值。

初始状态固定 [.5,.5]，T=[[1−q,q],[q,1−q]]。xi 的分母是下一步 forward scale，backward 递推匹配；期望 off-diagonal 总数除以实际 sum(length−1)，正是对两个模态、所有视频共享的单一 q 的 M-step。未更新 emission、初态或不同状态的独立 rate。缺 S 为 neutral x=0；不为其引入标签或人工正负观测。全 neutral 段可以影响 EM 迭代速度，但不增加 q 的观测证据。

pack 保留每条视频/模态链为独立 batch 行，padding emission=[1,1]。随机转移矩阵使 neutral padding 的边际因子为 1，backward 从尾部返回常数；switch 只累计 `t+1<length`，分母也排除 padding。视频边界没有被当成转移。双模态同视频仍是两条条件链，共享的是拟合参数。

三起点 [.1,.5,.9]、最多 200 次、绝对 q 差 1e-8、数值 clip 1e-12 均与注册相同。每步检查 likelihood 不显著下降；最终在所有起点中选最高无标签 evidence，并要求获胜 fit 已收敛，否则拒绝评分。选择依据不是性能/GT，未收敛不会静默回退为另一个已收敛起点。起点顺序只用于数值 evidence 精确相等时的 tie。

## 独立 CPU 检查

记录位于 `runs/20261213_reader_q35/independent_transition_review/`：

- `math_check.py` / `math_checks.json`：对长度 1/2/4 的 ragged 序列及 q=.01/.1/.5/.9/.99，独立枚举全部隐藏路径，计算 marginal evidence 和 expected switches。最大差 **1.3322676295501878e-15**。batch 结果与分别运行单链再求和相同；再加三格 neutral padding 仍相同。
- 全 neutral 序列的三个起点均收敛且 q 保持不变；persistent/alternating 强信号分别拟合到 clip 的下/上边界，所有 trace 单调、获胜 fit 收敛。临时将测试中的迭代预算降为 1，确认未收敛获胜 fit 会拒绝输出，而非继续打分；未改作者常数。
- `route_check.py` / `fix_checks.json`：215 个合成视频，含 2/4 窗及缺 S，实际执行默认与可选 CLI 的预测路径，仅 mock canonical evaluator。默认 native/r4 各 27 路，可选拟合 **30 路**；可选拟合的原 27 份 predictions 与默认文件逐字节相同。拟合序列数为 430，transition count 与两模态各视频实际长度之和吻合。80 秒及独立极限检查继续通过。
- `summary_check.py` / `summary_checks_optional.json`：27/30 两种汇总、learned_q 不进入固定八时长 min/max、两语料只一侧存在 learned_q 时拒绝，均通过。首次检查脚本对此前已改成 59 的 synthetic signed 上界误写预期 60，修正测试预期后通过；作者汇总代码未改。

上述 metrics fixture 明确为 mock，不构成任何性能观察。没有拟合真实 native/R4 输入。

## 下游、成本与历史边界

新增 flag 默认 false，只有显式开启才在同一 rank 输入上 fit，并追加 mean_windows=1/q 的 learned_q 三读出；既有模式、key、OR、4fps 映射和统一 evaluator 调用不变。输出根拒覆盖，80 秒三 canonical 参考仍要求 atol=1e-12、rtol=0；真实运行还须验证原 27 路端点数值一致。fit_seconds 单列，prediction_seconds 的总体计时已包含拟合，汇报时不能把两者再相加重复收费。零新 GPU 不免除原 Reader 成本。

summarize 要求两个语料同时有/无 learned_q，数量为 3×模式数。learned_q 可占三条完整双语料记录，但不混入八固定时长的范围、passing_fixed_seconds、only80 或合并 gate-flip 标识。点门仍不等于最终晋级门。

历史区别核对了 `experiments/20260926_twolevel/README.md` §15.2、§15.7–15.8 及 `slip.py`：s_noslip 属于 4s cell/pair-state、verdict-conditioned 模型，学习 emission、初态和非对称 phase rates；其跨模型 robustness 曾失败。当前只拟合固定 8s window emission 下的一个共享对称 q，确实不是原完整 s_noslip 的逐项重跑。此区别允许作为具体已知控制记录，不提供 novelty，也不能抹除历史负结果或宣称无建模假设。
