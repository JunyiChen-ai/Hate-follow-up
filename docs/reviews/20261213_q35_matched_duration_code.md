# 同 Reader duration comparator 独立代码审查

2026-12-13，sc474397。**PASS（代码及独立 CPU 数学检查）**。未发现阻断问题；完整 native/R4 canonical 复现尚待实际执行，不能把本报告视为那些复现已通过。没有运行 GPU、读取 GT 或生成新完整性能指标。范围是已知 matched comparator，不是新方法、第五轮 prompt 修订或更换 R4 主配置的授权。

审查 `experiments/20261213_reader_q35/duration_controls.py`、README 事前注册，以及 `src.temporal`、同目录 `score.upsample` 和历史 `audit_20261213.py` / `decoder_clean.py` 的实际公式。新实现没有跨实验 import，也没有复制评测器。

## 数学与输入

- `build_chain(k,CELL*d0,CELL*d1,.5)` 取未增广子状态矩阵 A、初态前 2k 项和 hb，得到 q=1−k/d；初始每子状态质量为 1/(2k)。固定 d=10 表示当前 8 秒窗口网格的平均 80 秒，没有误用共享基础设施的 4 秒物理单位。
- 每模态在当前语料所有有效窗口值上独立 average-rank normal transform，缺失 S 不进入 rank 池、填 u=0。Gaussian 均值 ±1、方差 1 的 emission LLR 是 2u，与已有 fixed decoder 的输入一致。缺失的共同 Gaussian 常数对各 duration chain 相同，不改变 BMA 权重；该约定也与历史 audit 相同。
- 两个 duration 轴独立取相同 dyadic grid，追加 max(lower-bound,N) 并去重。k2 的 BMA、MAP、uniform 使用完全相同的网格及每个 chain 的 posterior；BMA 权重为归一化 likelihood，MAP 取最大 likelihood，uniform 平均 posterior。k1/grid1、k1/grid2 两个历史约定分别保留。不是优化新的时长常数。
- 比较的直接历史权威公式是 `audit_20261213.py` 的 mu=1、dyadic、end_n 版本；`decoder_clean.py` 提供子链/FB 构造，其较早的 MU0=1.28155、geomspace 六点方案并非本次声称复现的版本。新实现与 audit 的对应关系成立。
- V/S 分别求后验后 noisy-OR；window meanmax、标准差、global 标准差均来自同一 Reader 语料，三个 readout 不混入旧模型读数。源 config 检查 native 8B 或 R4 Q35，成功记录要求唯一 215/118；源完整身份/几何沿用此前 Reader 输出审计，单独记录数检查不是额外全 cohort 身份验证。

## 独立 CPU 证据

在 `runs/20261213_reader_q35/independent_duration_review/check.py` 独立构造循环子状态转移并枚举所有路径，未调用作者的 brute-force 检查：N=1/3/4、所有五种 grid/fixed 定义共 **43** 个 chain 实例；联合 likelihood 加权的 BMA、MAP、uniform 都与实现一致，最大差 **4.440892098500626e-16**。另验证：

- fixed k1/k2 posterior 与 `expit(fixed_binary_logodds(2*u,k))` 在 2e-14 内相同；
- 多种 N 的全 neutral 输入在全部七模式下为 .5；
- N=7/k2 网格为 [2,4,7]，N=1/k2 下界为 [2]；
- 17.13 秒、三个连续窗口的 4fps 映射得到 68 帧、各 32/32/4 帧，无重叠或遗漏。

机器可读结果在同目录 `checks.json`。这是 GT-free CPU 数学检查，没有完整语料性能。

## 输出、复现与结论边界

七模式乘三个 readout 正好 21 路，每路单独 predictions，输出根拒绝覆盖。同目录 upsample 使用 floor(duration×4)、帧中心与窗口覆盖断言。生成结束后才 import/call 唯一 canonical evaluator；无标签进入 rank、key、duration 或 posterior 计算。

native 复现检查覆盖七个 signed-global endpoint，加 BMAk2 的 no-global/raw，共九份 canonical references；R4 检查 fixed HMM/HSMM 各三个 readout，共六份。每份三指标严格 atol=1e-12、rtol=0，任何失败阻止 DONE/reproduction 完成，不得静默放宽。

R4 原 `score.py` 的 raw_posterior 实际保存 OR **log-odds**，本 comparator 保存 OR **probability**。它们是同一后验的单调表达，理论上三项排序指标相同，但逐帧数值不相等；浮点舍入产生的 ties 仍可能影响严格复现，因此保留现有实际 canonical 门是必要的。noG/signed 的 rank 在真实文件上的一致性也需通过该门，而不能仅由短链测试推断。

运行顺序按预注册先 native 两语料复现，再 R4 comparator；CLI 本身不自动强制前一 run 已完成，执行者须遵守此顺序。零新增模型调用不表示新视频 Reader 成本为零，config/cost 保留这一区别。控制结果仅回答同输入 decoder 比较，不能据此更名替换冻结 R4 主配置或宣称整体任务完成。
