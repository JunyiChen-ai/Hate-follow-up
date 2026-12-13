# R2 输出审计缺 S 表示修复确认

结论：PASS。只复核 `compare_history.py` 将窗口字段直接索引改为 `get(k)` 的修复；不重开其他范围，不修改已冻结报告。

实际 Reader 的缺 S 窗口可省略 `z_speech`，此前独立 fixture 只覆盖显式 null，因此遗漏了这个实际输入表示并导致首次完整审计 KeyError。失败记录保留于 `runs/20261213_reader_q35/r2/HateMM/history_comparison_failure.txt`。这属于报告工具兼容性错误，不是推断或评分变动。

独立 CPU 检查执行实际 `main()`：omitted/omitted、omitted/null、null/omitted、null/null 四种组合全部通过，均保留 3 次 local、357 tokens 删除及 V/S 各 1 次变化计数。缺失与 finite（特意用 0，确保不把零误判为空）在两个方向的四种组合全部被 missingness 断言拒绝。缺 S 不增加调用数或改变计数。

证据：`runs/20261213_reader_q35/independent_r2_missing_s/check.py` 和 `checks.json`。本次未读真实 GT/指标、未运行 GPU或重新跑完整语料；作者所报完整 215 对比结果不冒充本次独立执行结果。旧审查关于完整 cohort 依赖 verify_full、逐视频 token 聚合检查的边界不变。未提交。
