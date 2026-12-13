# Q35 matched-baseline runtime：独立代码与 CPU 协议审查

2026-12-13，sc474397。结论：**PASS（代码/CPU 范围）**。未发现阻断当前适配的实质 bug；此结论不代表真实预训练 BF16 GPU 见证通过，也不授权绕过主线完整结果门启动 baseline。未读真实 GT、未生成正式指标、未运行 GPU，未修改算法或评测器。

审查对象为 `experiments/20261113_lf_baselines/{Q35_ADAPTATION.md,run_q35.py,q35_runtime.py,q35_cpu_check.py}` 及实际被调用的原 baseline、共享 Judge/Scorer 接口。按规则 6 检查输入、读出、模型隔离、成本和评测调用，不重做方法提案审查。

## 实际调用链

- wrapper 在导入四个原 baseline 模块前替换 `Q.Engine`、`Q.Scorer` 和 `src.mllm_judge.Judge`；Scorer 构造时的局部 import 因而取得 Q35Judge。naive 的 `vlm`/`vlm_text` 同时改为 Q35，拒绝 standalone LLM arm。四个原算法文件与当前已提交版本逐字节相同；未修改 CoReVAD refinement、AnyAnomaly 三上下文、MARS 四阶段及各自读出位置。
- 五个独立 CPU 进程的 mock-main 路由检查实际导入原模块，验证上述替换、独立 `LF_RUN_ROOT`、模型字段、参数传递和 completion 元数据。结果全部通过；没有执行原模块的推断阶段。
- 原方法从各自新 run 的生成结果建立自己的答案前缀再读出，不使用旧 8B 答案。独立 root 是运行协议的必要部分；现有算法的分阶段恢复行为仍保留，不能把旧 baseline 目录当成新 Q35 输出目录。
- ASR 实际调用为四个模块中的 **`L.span_text`**，即 `src.lf_baselines.span_text` 的 proportional word slicing；没有替换为 `Q.span_text`。因此适配文档对 naive proportional speech 的描述正确。审查过程中提出过相反疑点，已按实际调用链撤回，无需改算法或文档。

## 模型、图像与缓存

Q35 从指定本地权重路径加载官方模型类，BF16、SDPA，missing/mismatch/error 非空即拒绝；unexpected 仅允许 `mtp.*`。官方 processor template 强制 `enable_thinking=False`。继承的 request 构造保留原图像与文本、system/prefill；encode 检查图像 grid 数、image token 数及实际 patch 像素上限。可选 proof 保存实际输入文本、token IDs、grid 和 PIL 图片，未以源文件名代替输入证明。

每个请求重新 encode 并清空 rope_deltas；generate 不接收上一请求 cache，结果删除后不作为下一分支输入。`use_cache=True` 只用于一次生成内部的普通自回归解码；不是此前失败的跨问题前缀优化。Scorer/naive 的标签读出仍完整 forward，使用选定标签 embedding 的 FP32 head。MARS 的答案标签位置、AnyAnomaly 的数字位置和 CoReVAD 自己生成的答案上下文仍由原程序决定。

独立检查使用真实官方 processor 和**实际 Q35 hybrid 模型类的小型随机 CPU 模型**，不是仅 mock forward：图像请求 A、纯文本请求 B、再次 A 的生成 token/text 精确一致；prefill 与 nonthinking 模板保持；实际数字读出 seam 工作；选定标签 FP32 读出与完整词表 head 的最大差为 **0.0**。测试生成 3 次、9 个新 token，记录 6 次输入 proof、12 次模型 forward；未使用预训练权重或 BF16 GPU。这验证接口与位置逻辑，不能推断真实权重的答案质量、吞吐或数值重复性。

独立检查文件：

- `runs/20261213_q35_baselines/independent_runtime_review/check.py`
- `runs/20261213_q35_baselines/independent_runtime_review/checks.json`
- `runs/20261213_q35_baselines/independent_runtime_review/wrapper_case.py`
- `runs/20261213_q35_baselines/independent_runtime_review/wrapper/{corevad,anyanomaly,mars,vlm,vlm_text}/runtime/`

## 标签、评测与成本边界

新 runtime 不读取 GT。推断 cohort 使用原固定清单；原 baseline 后续 raster/evaluation 路径未被替换，继续调用统一评测器。原流程的 GT 长度读取属于后续输出网格/评测路径，不能被描述成整个程序从不访问 GT；它不进入生成、答案读出或参数拟合。当前审查没有执行这些阶段。

runtime 记录实际 checkpoint、HF/torch、主机、命令、加载报告、生成/输入 token、图像出现次数、forward 次数、加载和生成耗时，并保留总体阶段耗时。legacy 输出方法名仍存在，但明确标记为别名；汇总必须按实际 Q35 标注。`peak_gib` 是进程 CUDA allocator 的累计峰值，不能把多 instance 的值相加；`generation_seconds` 不包含全部输入准备、CLIP、答案重读和评测成本，不能单独充当端到端时间。现有阶段日志/整体 elapsed 与未来真实 smoke 必须一并使用；文档要求的更细成本分项不能声称已由当前 CPU 测试获得。

最后的共享改动 `src.lf_baselines.git_version()` 仅移除运行日志中的 Git 标识查询，返回可读源路径；Q35 wrapper 再覆盖为 adapter 路径/日期。检查确认没有改变输入、数学、网格或评测，不要求重算历史结果。

后续若主线结果值得继续，仍需单独真实 BF16 GPU 输入/生成/自生成答案位置/重复性与成本见证；本报告没有完成该步骤，也没有声称 Rule14(f) 的完整同模型 baseline 结果已经获得。
