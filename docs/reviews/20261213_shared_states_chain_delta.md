# Shared states 长链 numerical profile：独立窄审

2026-12-13。**PASS。** 仅核对 numerical profile 参数传递与默认兼容性，不重开科学提案/一般代码审查；未真实拟合、读 GT、评分或运行 GPU。

`run.py --numerics` 只接受 initial/long，默认 initial。initial=1500/500/5，long=15000/5000/5，分别保留 200/2000 draws。配置记录 numerical_profile 与实际 sweeps/burn/thin；full、iid_shared、order_permuted 及每个 no_sharing fit 均收到同一预算，没有消融分支遗漏。diagnose 按 fit info 的 burn/thin 取 trace，与 retained draws 对齐；未残留固定 500 的索引。

`model.py`、`controls.py` 与当前已提交版本逐字节相同，未修改 Gibbs 条件、semantic posterior 或 matched 控制公式。K 仍由独立 --k 指定，本次两语料长链注册为 40；prior、seed、source 不随 numerical profile 改变。长链重新以同一 seed/init 拟合，不是接着旧 1500 的状态续链，应按新的完整运行计费。

launcher 第五位置参数默认 initial，显式转为 `--numerics`；第四参数仍为 capacity。`/usr/bin/time -p` 记录进程 wall/user/system，包括失败退出，不改变推断。numeric_long 必须使用注册的新输出目录，拒覆盖规则保留。

独立检查 `runs/20261213_shared_states/independent_chain_delta/{check.py,checks.json}` 用 mock fit 截获省略 profile、显式 initial、long 各四分支，共 **12 条实际 CLI 路由**；实际参数及 config 全部一致，省略与 initial 相同。没有运行真实模型拟合；旧源码比较未用哈希。

README 的 mean half-difference≤.005、p90≤.02、conditional-loglik ESS≥20 是评测前的经验数值检查目标，当前不是 run.py 内自动拒绝条件。正式执行者必须在调用独立 canonical evaluator 前检查；仅产生 predictions/SCORING_DONE 不代表达到目标。占用数 ESS 的 null 继续表示常数 trace 无法给出该诊断，而不是充分混合。即使全部目标通过，也不能宣称理论收敛或任务概率校准。
