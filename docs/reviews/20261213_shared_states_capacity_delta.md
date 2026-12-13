# Shared states 容量扩展：独立 numerical delta 审查

2026-12-13。**PASS。** 仅审查 K20→K40 参数传递、诊断和 launcher 的数值变更，不重开提案/方法审查；未运行真实拟合、GT、指标或 GPU。旧 code review 不改。

`run.py --k` 默认仍为 20，仅接受预注册 20/40；config 正确记录实际值。共享 full、iid_shared、order_permuted 及 no_sharing 每视频 fit 都传 `k=args.k`，不存在只扩大主模型、消融仍静默使用 20 的情况。`launch/cpu.sh` 第四位置参数默认 20，显式传递为 `--k "$CAPACITY"`；K40 重试须按注册给新的 numeric_k40 输出路径，已有结果的拒覆盖逻辑不变。

`model.py` 的总 gamma=1、transition/initial alpha=1 保持；beta 基础 Dirichlet 每项 1/K，所以 K 变大不使总浓度翻倍。变化包括有限状态支持以及 initializer 请求的 cluster 容量，不能把它表述为同一个有限模型的逐值相等；初始化算法、seed、emission prior、1500 sweeps、burn500、thin5 未改。没有引入新 duration、sticky weight 或 GT 选择。

诊断 `fraction_at_capacity` 比较实际 `info['k']`，共享及 no_sharing 都使用同一 >5% 拒绝条件；不是把判断常数遗留在 20。常数 trace 的 ESS 返回 None，JSON 保存 null，避免把零方差占用数误解为 200 个独立有效样本。旧 R1 已保存字段不被改写，这一点与 README 一致。

独立 CPU fixture：`runs/20261213_shared_states/independent_capacity_delta/{check.py,checks.json}`。用 mock fit 截获实际 CLI 的 2 容量×4 分支共八条调用，全部收到预期 K；各 config 的 alpha/gamma、迭代预算一致。20/40 的占满诊断均为 1，常数 occupancy/loglik ESS 序列化为 null；未注册 K30 在创建输出前拒绝。fixture 读取原 native 的无标签窗口用于实际分支准备，没有执行任何模型拟合或评测。

结论仅是容量重试的代码正确。增加 K 不保证容量充分或链混合改善，不能用此次 PASS 抹去 R1 容量拒绝和半链差异。K40 两语料仍须在读取 GT/指标前检查容量及数值稳定性；当前不据此评价科研假设成功或失败。
