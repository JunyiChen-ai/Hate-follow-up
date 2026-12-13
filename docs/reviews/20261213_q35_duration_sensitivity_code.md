# 固定时长敏感性诊断：独立窄代码审查

2026-12-13，sc474397。**PASS，含发现问题后的窄修复确认。** 范围为 `duration_sensitivity.py`、同次新增 `summarize_duration.py`、README 注册与指定历史出处。未运行真实指标、GPU 或 bootstrap，未读取真实 GT。此诊断不改变原 80 秒/noG 主配置，不构成新方法或新增科学修订。

## 计算与来源

八个固定时长 [16,32,40,64,80,96,128,160] 秒分别传入 mean_windows=seconds/8。共享 k1 链的退出概率为 1/mean_windows=8/seconds，stay 为其补数；与 duration_controls 中用 q 表示 stay 的符号习惯不同，但实现没有混淆。video_length 使用 N 个实际窗口作平均 dwell，退出概率 1/N；N=1 没有跨窗转移。这是视频相对时长假设，不应称无任何建模选择。

normal-rank 每模态池仅含该语料有效读数，缺 S 不入池、LLR 为 0。使用 2u、两个独立条件链后 OR、原 meanmax/global keys、同目录 4fps upsample。源 config 要求 native 8B 或 R4 Q35，成功记录唯一 215/118；输入身份依赖已完成的源审计，不重新拟合标签或选时长。全部预测写完才调用唯一 canonical evaluator，后验和 key 的计算路径没有 GT。

历史出处核对成立：`experiments/20260922_til/README.md` 常数表明确 80s 是 development-selected，§6 记录 8s 步长 stay=.9 及 40/160s 扫描；`experiments/20260926_twolevel/README.md` §16.1 明确 mean 和 shape 都曾在 test 上选择。旧输入、4s cell 链及融合的历史稳定性不能证明当前 Q35 的稳定性；本轮 README 正确披露这一限制。

## 实际发现与修复

初版对 16 秒的数学 independent 极限仍执行 FB。独立小例 V LLR=[.2,.2,−1,.2]、S=0，直接 OR 的 rank=[3,3,1,3]，冗余 FB 的浮点误差使其变成 [4,2.5,1,2.5]；rank 将极小误差放大为实际排序差。这会影响诊断观察，已及时反馈作者。

修复仅在本诊断 `d==2` 时直接使用输入 LLR，涵盖固定 16s 和 video_length 的 N=2。共享 solver、80s 及其他参数不改。独立重新检查当前文件后，这两类输出均与原 scorer 的 independent 分支**逐帧精确一致**（全部三个 readout）；不是仅 allclose。修复及原因已在 README 登记。

## 独立 CPU 证据

检查目录 `runs/20261213_reader_q35/independent_sensitivity_review/`：

- `check.py` / `checks.json`：独立枚举 N=1/2/4 与八固定时长、video-relative 共 27 个短链；posterior 最大差 **2.220446049250313e-16**。
- `fix_check.py` / `fix_checks.json`：当前修复版，215 个合成视频，包含 2/4 窗、缺 S 与重复值；分别执行 native/r4 两条 CLI main 路由，mock 仅替换 canonical evaluator。各生成并路由 27 份预测，reference 解析与三读出复现检查正常。当前 seconds_80 的三路预测与未修改原 `score.py` HMM 分支逐帧精确相等；seconds_16 和 N=2 relative 与 independent 精确相等。
- 这些 fixture 的 metrics 是明确的 mock 值，不是性能证据；未读取真实 GT。真实完整执行仍须通过三份 80s canonical 参考的 atol=1e-12、rtol=0 复现门。

## 汇总工具与解释边界

`summarize_duration.py` 要求每语料 27 个 canonical 文件，显式读取九模式×三读出，输出 27 行双语料表及权威路径；没有重实现评测。whole point gate 要求六格在原噪声下限内不退化，且同一指标两语料均至少 +1pp；fusion point gate 比较同 duration 的 noG/raw 两个 pooled 指标，允许 .5pp。不把不同语料各自最好时长拼成一个方法。

八固定时长的各项 min/max 排除 video_length；passing_fixed_seconds 为两点门同时通过的固定时长集合，only_80_passes 检查该集合恰为 [80]。`gate_flips` 表示**合并的 whole-and-fusion 点门**在八个固定时长之间发生变化；单独 whole/fusion 真值均保留在每行记录中，不应把此 flag 解释为所有单独门的翻转清单。

独立 `summary_check.py` / `summary_checks.json` 用合成 canonical-schema 文件验证：27 行、only80 与合并 gate-flip 正例、relative 极值不污染固定范围、以及 whole 通过但 signed 分支 pooled 落后 >.5pp 时 fusion 拒绝。全部通过。

后续必须报告全部时长、最差范围及门翻转，不按 test-best 换掉 80 秒主配置。点门不包含最终 CI、组件必要性和同模型强 baseline 门；当前代码通过不代表时长鲁棒性已经得到实验证明。
