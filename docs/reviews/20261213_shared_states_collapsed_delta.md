# Shared states collapsed MH：独立 numerical delta 审查

2026-12-13。**PASS。** 范围为 `collapsed.py`、`collapsed_fit.py`、`run_inference.py`、`launch/collapsed_cpu.sh` 及 README 对应注册。核对目标后验、更新顺序和集成，不重开方法审查。仅使用合成 CPU 拟合/枚举与 mock runner；未真实语料拟合、读 GT、跑指标或 GPU。

## 目标后验与 proposal

`log_joint` 条件于 beta，积分每个 A row 和单独 initial restaurant 的 Dirichlet 参数，以及各 state/modality 的 Normal–InverseGamma 发射参数。transition 项为 ordered path probability 的 Dirichlet 积分：没有 multinomial combinatorial factor；alpha=1 时每行 Gamma(1) 的常数为零，分母 Gamma(1+行 count) 正确。emission 项保留 kappa、shape、rate、2π 常数，空 state/missing modality 的积分为 1。每视频首态只增加 start row 一次，不产生视频间转移。

每次更新将该视频统计从 total 扣除，proposal 只依赖其余视频和当前 beta，使用相应 Student-t posterior predictive 与 transition/initial posterior mean。对于这一视频的 old/new path，proposal 是同一个固定 HMM，其观测 normalizer 因而相消；`path_logproposal(old)−path_logproposal(new)` 与精确 collapsed target 差组成正确独立 MH 比率。proposal 没有建模当前视频内 reinforcement，但 MH 校正正好承担这一差异，不能将 proposal 本身误称目标条件后验。

逐视频接受后更新 total/per-video stats，下一个视频看到的是当前其余路径；拒绝时原路径和 total 保留。接受同一路径计入 accepted、但不计 changed_accepted，日志可以区分无实际移动的接受。

## 更新顺序与 iid

collapsed sweep 条件 beta、边缘化 A/pi/mu/var；其后立即执行原条件参数和 table/beta 更新，再做普通 FFBS，然后才保留参数 draws。因此没有在 collapsed 改变路径后沿用已失效的旧 sampled emissions/transitions 输出。该部分折叠顺序作用于同一联合目标，不新增先验、状态定义或 duration 权重。每 10 sweeps（含第 0 次）加一步，seed/init 与 registered model 一致。

iid_shared 明确调用原 mixture sampler，不错误应用 Markov collapsed transition target。正式模型中已有极小 Dirichlet 数值 floor 仍沿用；“目标不变”是算法的解析 posterior 指向，不是承诺所有浮点运算无近似或相同随机轨迹。

## 独立关键计算

记录 `runs/20261213_shared_states/independent_collapsed_delta/{check.py,checks.json}`：

- 两状态、当前长度 3、另视频长度 2、含 missing S，枚举 **8 条**当前路径。独立使用 scipy multivariate-t 积分 NormalIG 观测及 Beta 函数积分 transition/start rows，对 collapsed log_joint 最大差 **3.552713678800501e-15**。
- 将八路径的 proposal 和 target 显式归一化，构造全 MH 转移矩阵，逐项检查详细平衡，最大误差 **1.734723475976807e-17**。
- 原 iid fit 与新 fit(iid=True) 在相同短合成输入/seed/参数下所有 retained draws 精确相等。
- 在真实合成短 fit 中记录函数调用顺序，collapsed 第 0/10 次之后都先参数重抽，再完成后续步骤；保存 draws 数正确。不是正式 1500/15000 链的混合证据。

这些检查由独立脚本完成，未将作者实际 333 软件 benchmark 的 moves 数当成本审查独立重复结果。

## Runner、精度门与成本

新 runner 使用已审 `semantic_scores_fast` / `matched_fast`，旧 run/launcher 路径保持独立。full/order/no_sharing 用新 kernel，iid 用原 mixture；K/profile 参数到所有 fit 一致。同一 source、scale、4fps、输出结构、控制计算不改；canonical evaluator 仍是独立 CLI，不进入拟合路径。

`require_adequate` 现在自动核 capacity≤.05、half mean≤.005、half p90≤.02、conditional-loglik ESS 非 null 且≥20。共享和每个 no_sharing fit 都先保存 draws/fit/diagnostics，再验收，失败在 write_scores 之前退出。独立阈值反例分别测试四类条件（含 null ESS），均拒绝。

`route_check.py` / `route_checks.json` mock 参数拟合并实际执行四条 runner 分支，使诊断的 likelihood ESS 为 null：四者均保存诊断、无 results/cost.json、无 SCORING_DONE；Python 正常退出后四份 execution.json 均存在、scoring_complete=false、elapsed 非负。只读取 native 无标签 geometry 进行路由准备，未真实拟合。atexit 成本记录覆盖正常 Python failure，不保证进程被强杀/机器故障时仍能写出；launcher 的 time 日志与原失败日志仍须保留。

`collapsed_cpu.sh` 固定 K40，第四位置参数为 initial/long（与旧 launcher 的第五 numerics 位置不同，当前命令正确），显式指定新 runner 和独立输出，不会静默替换旧运行。额外 MH、后验/控制时间仍是 CPU 成本，零新 GPU 不免除 Reader 成本。

此 PASS 证明本次数值 kernel 和集成没有发现改变目标后验或验收结论的 bug；不证明 mixing 已改善，也不把接受次数当有效样本数。正式两语料必须实际通过注册数值门后才进入 canonical 性能评测；失败保持数值证据，不据此评价研究假设。
