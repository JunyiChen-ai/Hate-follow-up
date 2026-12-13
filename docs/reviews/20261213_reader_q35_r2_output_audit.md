# Q35 R2 输出审计工具窄审

结论：PASS。本次独立 Rule 6 审查仅覆盖 `compare_history.py` 新工具及 `diagnose.py` 的输出根/拒绝覆盖 delta，未重审推断，未运行 GPU、读取真实 GT 或新指标，未提交代码。

`compare_history.py` 对两侧预测分别拒绝重复 ID，并要求 ID 集合相同；检查 dataset、duration、model、own→none 配置及逐记录历史标记、global margin/stance exact、窗口数及 start/end exact、V/S 缺失状态一致、非缺失读数有限。每个非缺失 V/S 计为一次 local query，因此缺 S 不计调用；要求两侧 calls 都为 local+1，图片 occurrence 相等，并逐视频断言旧总 tokens−新总 tokens=119×local。V/S 改变计数分别累计，不作为通过条件，没有 GT、评测器或分数修改路径。

119 来自已完成的真实 GPU 输入见证 `docs/reviews/20261213_reader_q35_r2_gpu_witness.md`：26 次 local 共少 3094 tokens，global proof 不变。当前工具检查的是**逐视频总量**，不从保存的聚合 cost 反推每次 query 的 token 差，也不重新证明逐张图片内容一致。完整 215/118 cohort、原始输入对应及运行完整性仍由已审 `verify_full.py` 检查；本工具是完成该检查后的两轮干预对应审计，不能单独把两个相同的残缺集合认证为完整语料。

独立 CPU 合成记录含两窗口、一次缺 S，共 3 个 local；357 tokens 删除通过，V/S 改变各计 1。独立修改 tokens、global、missingness、时间边界、model、图片数、调用数、ID、重复记录、verify 配置的十个 fixture 均被拒绝。脚本和结果保存在 `runs/20261213_reader_q35/independent_r2_output_audit/{check.py,checks.json}`，未使用实际语料预测。

`diagnose.py --root` 同时决定新方法预测源及 diagnosis 输出，默认仍为 R1 scored；locked baseline 和 GT 路径保持既定仓库位置。通过与 HEAD 源码文本比较，`paths` 定义起至文件末尾完全相同，canonical within 调用、GT 分组及保序断言数学未变。新 `assert not out.exists()` 在打开预测/GT 前执行；在只有已有 diagnosis、没有任何预测输入的合成目录中，实际拒绝且保留原文件内容。输出 purpose 中的“no change to frozen R1”沿用原文，是不修改冻结方法的声明；具体来源应以同一 JSON 的 sources 为准。

未发现会改变本次观察或结论的阻断问题。该 PASS 不代表 R2 性能或晋级结论。
