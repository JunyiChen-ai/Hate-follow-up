# Local ASR one-best 普通 Reader 独立代码审查

结论：**PASS，限进入后续独立实际 GPU 见证；尚未有新读数或性能证据。** 本次审 read.py、原 unified reader 和共享分支函数，执行 CPU/mock fixture，无 GT、GPU、评分或新方法研究。Q35 R4 主线优先级不变。

问题文本从冻结 native config 的 scope_question 读取，同时断言同 MODEL、8s、20 global frames、GT_read=false。build 的 reset rope→prefix_messages/encode_prefix→prefix_cache→global cached_margin→符号 stance→answer extend→positions 流程及 ctx 字段逐步对应原 `unified_verdict.build_unified_cache`；新增的只是 proof 返回。没有改成 broad 问题、lattice wrapper、注意力权重或另一个模型。每视频 fresh G、stance、prefix_tokens 必须与 native exact，否则立即失败。

原 native V 直接保留。available 窗取投影 exact text，套同一个普通 speech yesno_question，仅一次新读数；unavailable 使用 old.get(z_speech)，不将空/缺失变成 0 或虚构新观测。每窗先独立重建当前 native aligned body 并断言其缺失状态与旧 source 相同。source/native/grid 的 i/start/end 均核对，main 对完整 manifest ID 集合和 duration 作匹配。完整 source 的唯一性、可用数和文本选择依据此前已审 project/preflight，不能以本次 limited witness 代替全量投影核查。

verify 模式对每个新 S exact repeat，并保存 selected text、question、实际 branch suffix IDs、完整渲染文本及新/重复 margin；prefix proof 保存实际展开 prefix IDs、image grids/files、global query IDs/answer IDs 和问题。另逐窗重放 native V 及非空 native S 并 exact 比较；V 无 local image 时与原 reader 一样退回 margin。共享 margin/frames_margin 保持隔离，最终 cache 长度与 stance baseline 相同。实际 prefix/suffix proof 的内容正确性还须由独立 GPU witness 重建检查；静态字段存在和 mock 相等不构成真实输入见证。

成本三次基础 forward 为 prefix、global query、answer extension。collection=3+available 新 S+所有验证调用；production=3+N_V+输出实际非空 N_S，后者计入未来需要重新读取的 V 与 fallback native S。两者没有将缓存复用误报为新视频免费。source ASR 59.950735 分钟仍是已注册部署参考成本，Reader 的秒数不能代替它；这是缓存条件下的新 S 收集，非 fresh whole final run。prefix/speech/verification 秒数分别记录。

独立四窗 fixture 覆盖：available/native 有 S、unavailable/native 有 S、unavailable/native 缺 S、available/native 缺 S。输出 S 为指定的新值/原值/缺失/新值，V 原值不变；验证包含新 S 两次 repeat、4 次 native V（含空 V fallback）、2 次 native S，共8 verification。collection13、production10、fallback缓存S1；verify=false 只执行2次新 S，collection5，验证计数0且无 proofs。修改 native G 后 exact 断言拒绝。证据 `runs/20261213_local_asr_onebest/independent_reader/{check.py,checks.json}`，均为 mock 数值。

未发现改变本次注册观察的阻断 bug。不得放宽 fresh/native exact 条件来继续正式收集；如实际 witness 不符，应先记录并处理。输入替换没有创新资格或 Lattice 预算重置，也不豁免原 whole/fusion/CI/最终独立审查门。
