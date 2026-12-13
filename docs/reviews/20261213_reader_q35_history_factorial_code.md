# Q35 history factorial：独立窄代码审查

结论：**PASS，仅限注册的同模型输入组织诊断。** 审查 `assemble_history.py`、README R3 注册及原 `score.py` 接口；未读真实 metrics/GT、未运行 GPU、未改方法。不是 novelty 审查或 revision 重置。

组装固定遍历 own/own、none/none、none/own、own/none，每窗口 V 只取指定 history 的 z_visual，S 只取另一个指定 history 的 z_speech，不平均、不跨模型、不按视频或语料选择。G 固定取 own；之前源核对要求 G/stance exact，因此不是混合两个 G。输出 z 重新取可用 V/S max。缺 S 用 get 判定，省略和 null 等价，缺失时不产生 S 值或增加 S 调用数。

两源固定 215/118、ID 唯一且集合相等；duration、窗口 i/start/end、缺 S、prefix_tokens、model、non_thinking、cache_policy、G/stance 对应断言齐全。要求同 Qwen3.5-9B 非 thinking。原 full-forward 与真实输入正确性仍来自已完成的独立 GPU/verify_full/history 审计。组装只检查 history_comparison 文件存在，**不替代**那些完整来源核验；应按注册先完成真实 HCS 核验再组装。本次使用合成 marker 只测试代码路径，不能算 HCS 真实核验。

逐视频要求 own/none 调用相同且为 1+N_V+N_S，图像次数相同，tokens 差为 119×(N_V+N_S)。每臂 tokens 从 own 总数减去所选 none 通道的 query 数×119；calls/images 不变，保留 G。重构 seconds=own G seconds+所选 V seconds+所选 S seconds，标记 fresh_runtime_benchmark=false。故 none/none 的 G 时间也来自 own 测量，不应宣称等于 R2 的独立端到端运行时间；这是明确的 branch 成本重构。采集两轮全部成本不能被这一单臂重构数字抹去。

原 score.py 只需要 extra 中 model/non_thinking/G/windows 等字段，不使用 top-level 空 score_curve 或原单一 scope_history，所以可直接接收四臂。它在所选读数上重新建模态秩池与 native key，按原 6 decoder×3 readout+3 key/global-only 输出 21 路；这也意味着混合臂的 key 会随选中 V/S 改变，符合“原公式不变”，不应声称 key 数值冻结。

独立 CPU 检查实际 HMM 215 条源，逐窗口核对四臂选中值、missingness、max，以及每臂 token/call/image/seconds 累计。随后用未修改 score.main 配合 mock canonical 入口生成 84 路，调用参数对应正确。own/own 与 none/none 的全部 42 个 predictions 文件逐记录与既有 scored/scored_r2 的预测完全一致，覆盖 method、ID、duration、整条曲线等字段；不读取其中的 metrics。真实 canonical 指标复现门仍应正式记录，不能把 mock 运行当作真实评测。

另用合成 HCS118 输入完成四臂组装，验证另一固定 cohort 路径；没有读取尚在采集的真实 HCS R2 结果。证据为 `runs/20261213_reader_q35/independent_history_factorial/{check.py,checks.json}`；该目录 scored 输出未产生真实指标。

未发现改变注册观察的阻断问题。PASS 不代表主 Vnone/Sown 的收益、whole/fusion/component/CI 通过或可最终采用。保持同一跨语料选择、原 revision2/3 预算及最终完整运行/独立审查要求。
