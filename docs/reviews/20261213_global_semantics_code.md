# Global semantics 缓存输入控制：独立窄审

结论：**PASS，仅限缓存输入语义诊断。** 审查 README、score.py 和历史 source 路径，独立执行只读缓存/生成检查，以 mock canonical evaluator 阻断 GT 读取。未计算真实指标，未改方法、论文或委派子任务。本研究不是 novelty 候选，不重置已关闭音频研究的 revision 预算。

## 来源与规则 3

实际历史链路为 `measure_vl_aligned.py` 导入 `src.mllm_judge.MODEL`，构造 `Judge(VL_MODEL)`，以 native20 frames/full ASR 调 `src.stance_cache.build`；build 首次 global branch 使用 `VIDEO_QUESTION`，保存 `global_margin`。同目录 `measure_audio.prediction` 将它写为 `extra.z_video`。此处函数名/目录带 audio 不意味着读数来自 Omni：该具体 vl_aligned 路径是 Qwen/Qwen3-VL-8B-Instruct。当前 `unified_verdict.py` 同样使用共享 MODEL/prefix API，但 global question 为 SCOPE_QUESTION。

新评分只从历史 broad source 取 z_video；局部均值来自当前 8B V/S，局部 posterior 直接读取已审 fixed HMM/HSMM raw 曲线。没有引入历史 broad-conditioned 局部读数，也没有混入独立模型或同时相加 broad/scope 两个 G。数值 key 二选一，当前 local 中原 scope history 固定。因此符合当前同模型多问题控制边界；不能称删除了局部 scope conditioning。

独立遍历两侧实际缓存，333 ID 集合、duration、prefix_tokens 全部一致。相同 token 数不是相同 token 内容或历史媒体字节的证明，现有代码检查不能排除其他历史运行差异。README 已明确这一限制及 promising 后必须 fresh 同 runtime 完整重采 broad G 的最终门；现阶段只可作为历史缓存诊断，不能据此声称严格只改变问题的硬件重放实验。

## 输出、保序与评测

两种 fixed posterior 各生成 broad/scope/no_global/raw 四路，再加三种 key-only 和 broad/scope 两种 global-only，准确为 13 路/语料。key 为当前 meanmax/std 加所选 G/std，无系数搜索或拟合。新 broad 不进入 posterior 推断；除 raw 路外只把既定 raw 转成 centered frame rank，再加每视频常数，保留视频内顺序和 ties。帧数/映射沿用已审 posterior，duration 和视频集合一致断言保持对应。

独立使用实际 333 缓存执行 score.main，分别输出 13 路；用记录器替换 canonical main，检查 26 次唯一调用的 dataset、GT-dir、out、ID 集合及有限性，不加载 GT。对两个 decoder、两语料所有视频，scope/no_global/raw 曲线与既有对应文件逐值 exact；broad/scope/no_global 的 rankdata 与 raw 逐值 exact。此检查直接验证预测级保序和复现，不依赖 mock 指标得出数值结论。

代码在所有输出文件关闭后才调用唯一 `src.eval.evaluate_four_datasets.main`，没有本地评测复制或前置 GT 计算。真实运行随后对每语料六个参考输出各三指标作严格相等检查（scope→signed_global、no_global、raw × k1/k2），未通过就不能写 DONE。此次 mock 写入的 .5 仅是接口 fixture，不能作为真实复现门或真实性能证据。

## 成本与保留边界

诊断复用缓存，新增模型调用/GPU 为零；部署仍需要原 scope-conditioned Reader 加一次独立 broad global query/视频，即两次视频级问题。README/config/cost 明确计入新增一次，未将其隐藏成免费新视频推理。后续 fresh acquisition 的实际成本需要另记。

未发现改变此次注册观察的阻断 bug。PASS 不授予最终系统晋级、创新或预算重置；原 whole/fusion/component/CI 等门保持，历史缓存 alone 不满足最终输入确认门。

独立证据：`runs/20261213_global_semantics/independent_review/{check.py,checks.json}`。该目录下 HateMM/HateClipSeg 的 metrics 为 mock fixture，不可引用为实验指标；原始输入及既有 posterior 未修改。
