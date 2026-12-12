# Waveform R4 emission factorial：独立窄 delta 确认

2026-12-13。**PASS。** 仅审 `emission_factorial.py` 相对已审 R3 的逐通道发射差异及 README R4 登记，不做新 novelty 审查，不开放额外温度/权重搜索或第五轮。未读取真实 GT/指标、未运行真实语料评分或 GPU，未改作者代码和旧报告。

每通道 R 直接取原始 LLR，系数1；N 独立在该通道全部实际观测值上计算 `2*norm.ppf((average_rank-.5)/count)`。V/S/A 的 entries 分别构造；缺失 S 不加入秩池，raw 和 normal 中该位置都保持0。mode 按 V/S/A 固定字符位置逐通道选择对应数组，X只出现在末位并直接省略A链；无 dataset-specific 选择。选中的每条通道独立调用共享 fixed_binary_logodds k1/k2，再用相同 exact OR 合并。固定输入、对齐、frame映射、GT隔离与统一评测链不变。

全部8个R/N三通道组合与4个V/S R/N加X组合，共12模式；×2k×(5key+raw+5key-only)=264文件/语料、两语料528。positive_native 与R1一致，为原始V/S逐窗max(0,V,S)后视频等窗口均值/跨视频std。原4种key定义保持R3：consistent_raw_OR始终从未变换raw通道OR计算，固定在相同通道集合的所有emitter模式之间，不随R/N变化；noA的consistent排除A。native_window/native_signed/positive_native也不含A。raw_three保留A视频key，因此X/raw_three仍是时序音频删除控制，不是完整信息删除。missing S在raw OR中为中性LLR0，与登记一致。

原始margin、rank池和key尺度仍只读取固定预测缓存，GT仅在输出全部关闭后传给canonical evaluator。实际HateVideo CLI `emission_factorial.py --help`通过。主NRN_k2/positive_native的含义确实为rank V/raw S/rank A，没有位置错配。

独立CPU验证使用此前审查保留的215个合成视频（两窗，含speech缺失和ties），分别实际执行本脚本、R3 native_likelihood 和R1 score，拦截canonical评测入口而不访问GT：

- factorial生成264文件并触发264次canonical调用。
- RRR、RRX与R3 separate、no_audio的k1/k2及所有共同读出逐值完全一致，最大误差0。
- NNN、NNX与R1 separate、no_audio的k1/k2、四个R1 key及raw曲线逐值完全一致，最大误差0；raw_posterior对应R1 raw_logodds命名。
- 独立构造NRN_k2所用的两个normal通道与缺S=0的raw通道，直接调用共享链并OR，逐帧对照误差0。
- 相同通道集合中全部key-only在R/N模式切换后保持精确一致，包括noA的consistent key。

证据 `runs/20261213_waveform_only/check/factorial_independent/result.json`，同目录保存三个合成前馈输出。上述身份检查验证了计算路径，不宣称已完成真实两语料reference指标复现。

未发现本delta引入的实质bug，可运行最后已登记R4。任何后续选择仍须两语料同一配置、完整最终重跑及原共同门；本PASS不改变修订预算或原失败后的归档约束。
