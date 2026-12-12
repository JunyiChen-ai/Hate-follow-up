# Visual coverage 数据核验与报告工具：独立窄审

2026-12-13。**PASS。** 只审 `verify_inputs.py`、`verify_readings.py`、`summarize.py` 中影响数据对应、成本与点估计门的逻辑，不重开已审输入/评分实现。未修改代码或冻结报告，未读取 GT，未运行正式输入核验全程或 GPU。

## 输入核验

verify_inputs 从固定 manifest 选完整 HateMM/HateClipSeg，断言 215/118 或合计333。逐视频检查 dense dataset/ID/duration/GT_read 标记，对照旧 native 完整 decoded entries、origin/count，并要求 native selected indices 是 dense 子集。dense selected 不允许重复；每张 selected PNG 都实际 load，检查 PNG 格式与 metadata 尺寸。重合 native 图片逐像素比较 RGB，不使用 hash；每个语料累计视频数、dense 图片数、native 对照对数及解码耗时。报告只在全部循环通过后写出，按全量或单语料分别落位。

它验证当前缓存的元数据一致性、图片可解析性与重合像素；integer-target 选择算法的正确性仍依赖已审 prepare/read 及先前小例，不应把它描述为重新解码所有源视频的独立验证。此限定不影响其已登记用途。

## Reader 输出核验

三视图 ID 集都要求等于固定旧 reader 成功记录 ID 集；逐视频 dataset、duration、窗口数与每个窗口边界匹配旧记录。G 要求等于本次 native；S 用 get 读取，三视图逐窗相同，缺省 speech 字段正确视为 missing。所有实际 V/S 观察检查 finite。native 对旧缓存同时核对 S missing pattern、G/V/S 绝对差；记录 maximum_native_delta 与 native_exact，并在非 exact 时失败阻止 DONE。dense/shifted changed_windows 只计 V 是否改变，不把浮点变化数量误当性能改善。

成本从每视频 native 的共享 coverage 字段累计一次，不将三个分支重复计费；prefix、各分支、isolation replay 分项分别累计，peak 取最大。collection_seconds 与 calls 包含已启用 replay，不能直接当独立 dense 部署端到端成本。native_exact 失败时 verification.json 仍保存 false/差值供诊断，消费者必须检查该字段与进程成功，不能只凭文件存在认定通过。

## canonical 指标转录与门

summarize 仅读取 canonical metrics 的 per_dataset 条目，不加载 GT 或重新实现指标。顺序是 ROC/AP/within，乘100转为百分点；每语料恰60条且两语料配置键一致。固定 Full baseline 指向 `runs/20261213_concerns/final/<DS>/results/full/metrics.json`。

whole_point_gate 要求两语料六格同时满足 ROC/AP 损失不超过0.5pp、within损失不超过1pp，且存在**同一个指标**在两语料同时提升至少1pp。不是两语料各自挑不同指标。fusion_point_gate 对同 view、同 decoder 的 no_global 与 raw_posterior 分别取 ROC/AP 的较强值，要求候选两语料两指标都不低于它0.5pp；不拿 signed_global 当 local control。key_only 的 fusion 为 None，不能进入 pass_both。上述逻辑与本轮登记一致。

原始 JSON 保存完整精度和每条 metrics 路径；Markdown 只格式化到三位小数，不参与决策。pass_both 明确仅为点估计筛选，不证明 paired CI、融合/组件必要性或最终晋级；报告中的 note 保留此边界。主候选固定 dense/hmm_fixed/no_global，未按语料改配置。

## 独立小例与证据

实际执行 summarize.main，使用两语料各60条合成 canonical-schema metrics：检查 within 恰损失1pp且共同 ROC+1pp可过、AP损失0.6pp被 whole 拒绝、全门通过但比 local/raw AP 低0.6pp被 fusion 拒绝、key_only 不进入 pass_both。另读取历史 reference_scored 的一个 canonical metrics，逐值核对 metric() 转录完全一致，没有读取标签。

实际执行 verify_readings.main 的合成 fixture：原生与旧记录都省略 z_speech，正常通过；dense/shifted V 改变正确计数，collection成本累计一次；随后仅向 dense 添加不一致 S，验证断言拒绝。fixture故意保留这一失败输入，不能将其当真实结果。

证据 `runs/20261213_visual_coverage/check/reporting_independent/result.json`。未发现本次范围内会改变数据对应或门判断的实质 bug。正式全量输入验证及真实 reader exact 检查仍须以各自成功日志/结果为准；本审查不替代这些正在进行或待运行的检查。
