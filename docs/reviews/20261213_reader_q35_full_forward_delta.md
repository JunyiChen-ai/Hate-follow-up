# Qwen3.5 full-forward 路径：独立窄 delta 审查

2026-12-13。**PASS，允许另一实例执行新的真实权重BF16 full-forward GPU witness。** 仅确认 `full_read.py`、`cpu_full_check.py`、`launch/server_full.sbatch` 与对应登记；不放宽旧cached/full容差，不重开方法提案，不修改旧报告或作者代码。未执行GPU、真实权重推理或GT/指标计算。

此前真实BF16 witness明确失败：第二视觉窗cached/full绝对margin差 `0.1375751495361328 > 0.1`。报告 `20261213_reader_q35_gpu_witness_retry2.md` 和job2815结果继续有效。当前切换移除cache优化，不能说已证明差异由某一种具体内部原因导致，也不能称此前cached路径已通过。此次没有新性能指标之后择路。

## 当前执行路径

server_full.sbatch实际调用full_read.py；后者只从engine导入模型loader、模板/图片辅助与常量，**不调用build、local_margin、clone_cache、prefix_cache或crop**。每次forward完整render对话并重新encode所有图片，先将model.rope_deltas清为None，调用model.model且 `use_cache=False`，不传past_key_values，并断言返回past_key_values为None。上一问题即便留下rope属性，下一个forward也先清除；没有复用任何recurrent/KV状态或history缓存。

global也是完整prefix+scope问题的一次forward，不再由cached global分支产生。它自身的margin符号决定own Yes/No stance。每个local对话重新包含同一system/policy、native20图片、完整ASR、scope问答历史以及本窗问题。官方非thinking模板直接处理完整历史，无手工裁剪think块或history token suffix。局部visual内容由query_messages按实际PTS标签添加native local图片，files严格按global后local顺序传入；speech不添加local图片，仍具有同一全局context，问题文本为原aligned_slice（失败时旧fallback）。这与此前登记的full reference语义一致。

每次检查图片数=grid数、展开image token数与grid/merge相符，全部图像像素预算不超过旧MAX_PIXELS。实际HF multimodal token types和位置编码来自同一已审model_inputs/完整processor路径，重新计算位置，不沿用cached suffix的位置偏移。V/S/G只由同一Qwen3.5产生；无旧模型margin、音频模型或GT进入输入。

缺失/空aligned speech直接append None且不作S forward；非空则正常读取。V/S长度最终必须等于窗口数。沿用原native图/ASR、8秒窗、问题措辞及源video ID/duration，window_prediction继续只输出原始Reader记录；最终score与统一评测实现未被本delta改变。

## 检查开关与成本

verify模式对每个global/local问题立即用完整同输入再forward一次，要求margin和完整proof字典精确相等，容差0；proof含expanded input IDs、grid、文件路径和rendered text，能由执行reviewer检查实际token/image/word绑定。作者cpu_full_check另检查插入其它问题后首个问题的replay；本次静态确认其调用的是新的full_read.forward，旧cache函数虽仍被导入但没有执行。

正式calls=1global+每窗V+非空S，不再伪计三次prefix forward。正式input_tokens/image_occurrences逐query累计，包含反复处理global context的实际成本；verify_calls/tokens/images另计，同样问题重读一次，因此verify开启时各自等于正式计数。global/visual/speech与verification时间分列，total覆盖完整过程；真实部署仍需实测全量成本，不能继续沿用cached吞吐预测。load_seconds与whole_process_seconds单独记录。

Slurm新脚本仍是local-sc448960、GPU1、4CPU、32G，目标仓库与日志路径不变；非零limit强制verify，新out目录要求不存在。shell语法及实际CPU CLI `full_read.py --help`通过。脚本没有直接绕开Slurm跑GPU或改旧阈值。

## 独立CPU验证

另设seed53，实际Qwen3.5混合模型类、小随机FP32 CPU权重与真实processor，使用non_hate_video_8的native20/局部图片、ASR与三个实际窗口。调用新的read_video完整路径，仅将CUDA同步/显存计时函数替换为CPU no-op；模型实际forward用wrapper检查每一次kwargs：use_cache=False、未传入cache、调用前rope=None、返回cache=None。

真实输入例得到7正式+7验证forward，exact replay通过；逐forward的token数和grid图片数之和分别精确等于所记录正式+验证总成本。proof的IDs长度、files数、grid数一致，每个speech只包含20张global图，每个visual包含global及本窗local图。再使用空aligned words控制，不改变全局ASR输入，确认每个S被省略、正式调用数变成1+窗口数，verification_calls=0。

证据 `runs/20261213_reader_q35/independent_full_review/checks.json`。这独立于作者cpu_full_check，不是实际预训练BF16语义或数值证据。未发现当前delta的实质bug；新的实际GPU witness仍须检查strict loading、每query exact repeat、完整输入proof及实际资源成本。通过前不得把此CPU PASS当作全量Reader运行的GPU放行证明。
