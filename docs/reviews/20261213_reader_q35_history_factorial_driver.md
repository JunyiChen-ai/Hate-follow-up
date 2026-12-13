# History factorial 执行 driver 窄审

结论：PASS。仅检查新 `history_factorial.py` 的执行路径、顺序、输出与复现口径，不改变前份已冻结报告；未运行真实评分或读取真实指标。

driver 使用当前 `sys.executable` 先调用同目录 assemble_history.py，再按固定四 settings 顺序调用同目录 score.py，每次 subprocess 都 check=True；没有跨实验 import 或推断数学变更。源写入 r3_sources/<DS>，结果写入 scored_r3/<DS>/<setting>/results。顶层 scored_r3/<DS> 已存在时立即 FileExistsError；组装和评分入口也各自拒绝既有输出。部分失败输出会保留而非被重跑覆盖。

own/own 对照 scored，none/none 对照 scored_r2；保留 q35/<decoder>/<readout>/metrics.json 相对路径，按 dataset 选 per_dataset 行。每臂严格要求 21 份，再对 ROC/AP/W 三字段逐值相等，即 42 份文件、126 个指标值。成功才写 reproduction.json/timing.json 并 DONE；这不是整份 JSON 的元数据一致性检查。混合两臂的 21 路由未改 score.py 保证，不能把它们的指标当作端点复现。

独立 mock 子进程测试：正常路径按序完成一次组装、四次评分，42 项复现 true；任一端点 AP 不同、端点少一文件、子进程失败均拒绝，且不写成功 reproduction。再次执行既有输出目录在调用任何子进程前拒绝。证据 `runs/20261213_reader_q35/independent_history_driver/{check.py,checks.json}`；全部指标均为合成 fixture。

真实运行仍以 HCS 完整 verify_full/history 检查为前提；此 driver 不代替源验证。timing 统计包含评分及 canonical evaluation，未冒充 GPU 推理时间。本次未发现阻断问题，未降低真实复现/whole/fusion/CI 或最终采用门。
