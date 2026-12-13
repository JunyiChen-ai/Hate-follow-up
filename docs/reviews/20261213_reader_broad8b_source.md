# 原8B broad-history 缓存参考：来源与调用窄审

结论：**PASS，允许按注册 CLI 作历史缓存参考重评分；不等于 fresh 整流水线或新方法通过。** 本次只检查来源、接口与 summary 的 view delta，没有生成正式性能、读取 GT、运行 GPU或改变 Q35 R4。

V 来源确认：`measure_vl_aligned.py` 的 vl_text_aligned 逐窗取 `placement_controls_main/adjacent_local` 的 z_visual。该 visual producer 使用同一 Qwen3-VL-8B、native20/full ASR 的 `src.stance_cache.build`，即 VIDEO_QUESTION broad own-answer history；local0.5fps 图像带时间标记放在当前 visual question 前，空 local 保留普通 visual 分支。不是当前 scope-conditioned V。

S/G 来源确认：measure_vl_aligned 构建同一 broad build，G 为 ctx.global_margin，S 用普通 speech yesno_question 配合 forced-aligned midpoint slice，无 alignment 时 proportional fallback。与当前 `src/window_evidence.py` 已提升的 adjacent_local V / aligned S 构造一致；aligned_slice 的实际选择公式也相同。V、S 来自分别采集的相同8B broad context，未混 Q35、Omni 或 scope 读数。

独立实际缓存核对333 ID集合、duration、窗口 i/start/end 和 S缺失，与当前 native 完全一致，prefix_tokens 相等。逐窗 V 与 adjacent_local 保存值 exact、S 与历史 records 的 z_aligned exact，G/stance 与该次 build records exact；另外 adjacent_local 与 aligned source 的 G/stance 在333视频均没有差异。source config 明确 Qwen/Qwen3-VL-8B-Instruct/GT_read=false，逐视频 records 同样 GT_read=false。窗口数3768/3591。证据 `runs/20261213_reader_q35/independent_broad8b_source/checks.json`。

已审 generic local_asr_onebest/score.py 的输入条件满足：source目录有原8B config，rows 提供 z_video/windows/duration/ID；legacy record 缺 model 字段时由该明确 config 兼容。以同目录之外的 CLI 调用不构成跨实验 import。无 --shift-speech 时原样执行已冻结6decoder×3readout+3constant=21/语料；无需特殊 broad 数学或混合来源。后续原 canonical evaluator 才读 GT。本次未运行正式 score，因此没有把接口可用当成指标完成。

追加窄查 summarize.py：--view 默认 q35，只允许 q35/reader；每语料21项且所有首层 view 必须一致，主键改为对应 view/hmm_fixed/no_global，三指标、whole/fusion 公式未变。独立合成21×2 fixture 的默认输出与 HEAD旧脚本 JSON 完全相同；reader 模式生成正确21项主键，reader目录用默认q35会被拒绝。证据同审查目录 `summary_check.py`、`summary_checks.json`，全为合成数据，不覆盖真实 summary/table。

该来源是历史缓存的原模型匹配参考：相同算法构造和数值对应不证明历史媒体/token字节同一、当前 runtime exact，不能声称已 fresh 运行完整 broad8B pipeline。源 V/S 分开采集的实际成本仍保留；新视频需原20global/fullASR/alignment/local0.5fps和全部 G/V/S查询，零增量GPU重评分不代表免费部署。本参考不重启任何模型/prompt家族预算，不影响待运行 onebest 或 Q35 R4，不取代最终 same-model baseline/whole/fusion/CI/fresh-run审查。
