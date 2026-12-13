# onebest 完整源验收：独立窄代码审查

2026-12-13，sc474397。**PASS，含 completion 成本检查的窄修复确认。** 审查 `experiments/20261213_local_asr_onebest/verify_full.py` 与实际 Reader、native、projected manifest、已完成 smoke schema。没有运行 GPU、读取 GT 或修改推断。此报告不声称正在运行的完整源已经验收通过。

验收强制模型/原 scope question、GT_read=false、verify=false、limit=0；输出完整唯一 ID 集合必须等于 native 和投影来源，分别 215/118，completion 视频数匹配。native 是已审冻结来源；该工具比较当前文件，不重新证明模型实际看到了哪些像素/文本，后者由独立 GPU witness 及来源 preflight 负责。

逐视频核 duration、G、stance、prefix/cache token 数和 source_asr_record；逐窗核 i/start/end、V 精确不变，available 文本非空且新 S 有限，unavailable S 与 native 完全相同（省略键与 None 等价）。合成 z 与 V/S max 一致，曲线长度 ceil(duration×4) 且有限；这是原 Reader 输出约定，下游 canonical scorer 的 4fps 使用不由本验收改动。

计数对应实际 schema：collection=3+available，production=3+N_V+N_S，cached V 和 fallback S 分别计数；正式运行不允许 replay calls/seconds。整体五项预期分别为 HMM 3768/3439/209/120/3648、HCS 3591/3141/322/128/3463，与注册一致。逐视频成本有限非负，peak 有限非负；collection 与 production 不应混为同一实测费用。cached V/G 控制采集仍不等于 fresh 整流水线部署，旧 ASR/Reader 成本不得当成免费。

审查发现初版只检查 completion.videos，漏验实际 schema 中 model_load_seconds/process_seconds，会接受非有限或负的总体成本。已反馈作者；当前文件补齐两项 finite、非负及 process>=load，仅修改审计。独立 fixture 对 NaN process 和负 load 均确认拒绝，不要求重跑推断。

独立 CPU 检查文件位于 `runs/20261213_local_asr_onebest/independent_complete_audit/{check.py,checks.json}`。以真实 215 视频 native geometry 和 projected available/fallback 定义构建明确的合成 acquisition fixture，替换新 S 和成本，不调用模型：完整 fixture 可通过。分别篡改 limit、verify、视频缺失/重复、model、scope、GT 标志、global、visual、geometry、calls、verification cost、peak、score_curve、fallback S 及上述 completion 成本，均被拒绝。

实际 `smoke_retry1/HateMM/results` 的 config 为 verify=true、limit=2，completion.videos=2；直接调用本 verifier **被拒绝**，未写其 verification.json。不能将真实 smoke PASS 偷换成完整源 PASS。后续完整 HateMM/HateClipSeg 仍必须各自通过本脚本，才可作为正式 canonical scoring 的输入。

本工具不重新验证投影 beam 的选择算法，也不核对 raw score_curve 每个值与窗口插值完全相等；前者由已完成 source audit 负责，后者不是后续 scorer 的输入证据通道。验收范围与实际方法调用边界一致，没有复制评测逻辑或把 GT 带入源检查。
