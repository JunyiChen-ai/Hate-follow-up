# Rule 8/14 最新现有对照与 Q35 公平性审计

2026-12-13。结论：**旧 T3AL 数值门不足以代表目前最强 label-free 对照；Q35 同模型强方法重跑仍未完成。** 本次只读仓库 STATUS、baseline README/代码及 canonical metrics，不查找或设计新方法，不运行 GPU、GT评测或修改锁定 Full。HCS R4 尚运行，HMM 单侧满足数值条件不能当共同晋级。

## 证据口径

`runs/20261113_lf_baselines/gate/gate.json` 是 gate 工具汇总，**不是 canonical evaluator 输出**；实际权威为其每格 source 指向的 metrics.json。本审计重新读取 gate.rows() 纳入的现有方法，并核对 saved gate A/B 的主六格逐值一致。gate A–D 原任务是三语料已发表方法逐格上界对朴素 VLM 的9格比较，不是当前两语料锁定 Full 的 whole/fusion/CI 门；原9/9 PASS不能挪用成当前目标完成。这里只报告 HateMM/HateClipSeg，不启动外部数据。

所有56个已纳入 gate 的主语料 prediction 源，逐行检查 ID 唯一、无 error、与当前固定215/118集合 exact；12个各层赢家/朴素参考源也另核对。共333固定视频，未暗换为 HCS119 GT总集合。未读取 GT。详见 `runs/20261213_reader_q35/independent_latest_baseline/{checks.json,coverage_all.json,check.py}`。

## 最新逐格上界（ROC/AP/W，%）

以下均是**逐格最大值，可能属于不同方法**，绝非可拼成一条实际部署模型。每个实际比较行仍须两语料统一配置并完整报告三指标。

| 可比较集合 | HateMM ROC / AP / W | HateClipSeg ROC / AP / W |
|---|---|---|
| 已发表方法，运行前固定配置（gate B/D） | 79.061906 / 53.659908 / 72.932242 | 70.231279 / 66.809803 / 58.670070 |
| 已发表方法，允许共同 test-selected 配置、排除按语料调参 | 82.240735 / 55.919568 / 72.932242 | 70.723917 / 67.900653 / 61.235999 |
| 已发表方法，含按语料 test-grid（gate A/C） | 84.035657 / 56.839884 / 72.932242 | 70.723917 / 67.900653 / 61.235999 |
| 加朴素参考，限运行前固定配置 | 80.987409 / 56.363464 / 72.932242 | 70.562035 / 67.443496 / 61.176139 |
| 加朴素参考，允许共同 test-selected、排除按语料调参 | 82.240735 / 56.363464 / 72.932242 | 70.723917 / 67.900653 / 61.235999 |

路径下述均相对于 `runs/20261113_lf_baselines/`，数值直接来自对应 `metrics.json`：

- AnyAnomaly固定配置：`anyanomaly/<DS>/u8/prob/metrics.json`，占固定 published 集 HMM ROC/AP。
- CoReVAD固定配置：`corevad/<DS>/u8/prob_lrc1_tau0.05_g9-5_pos1/metrics.json`，占全部集合的 HMM W，以及固定 published 集 HCS ROC/AP。
- MARS原始配置：`mars/<DS>/prob/metrics.json`，占固定 published 集 HCS W。
- MARS+Gaussian：`smooth/mars/<DS>/s5_raw/metrics.json`，占共同 selected 集 HMM ROC和HCS W。sigma5是统一设置，但该后处理在看过门失败后加入、不是 release 组件，**必须标 test-selected port addition**，不能因未扫到另一个sigma就改称前验固定行。
- AnyAnomaly共同选择：`anyanomaly/<DS>/u8/k4_grid_common/metrics.json`，占共同 selected published 集 HMM AP。统一一组参数但由 test 选出，须标 development-selected。
- CoReVAD共同选择：`corevad/<DS>/u8/prob_lrc1_tau0.05_g3-1_pos0/metrics.json`，占 selected 集 HCS ROC/AP。全语料同配置，但 position prior off不是 release选项，不能冒充原论文默认。
- AnyAnomaly按语料选择：`anyanomaly/<DS>/u8/k4_grid_per_corpus/metrics.json`，产生最高 published HMM ROC/AP。README记录 HMM/HCS使用不同权重且由各自test选取，只有作为原 release protocol 的单独宽松参考才有效，**不满足当前统一配置约束**。
- 朴素窗口VLM：`naive/vlm/<DS>/metrics.json`，占含朴素且固定集 HMM ROC和HCS三格；朴素文本LLM `naive/llm/HateMM/metrics.json` 的AP56.363464超过共同 selected published AP55.919568，不能遗漏。它不是已发表完整时序方法。

Probe-VAD虽保留更高数值，README §3.1与gate.py明确用户2026-11-15已排除其 baseline资格，**本审计不恢复它**。不能把它的保存指标加入最高格。旧规则8中T3AL `.6091/.3096/.5068`、`.6246/.5645/.5003` 不再足以作为唯一最强门；STATUS保留的11-13“朴素行最强/LAVAD待定”段是历史快照，不能覆盖11-15/16完成的CoReVAD、AnyAnomaly、MARS平滑等结果。LAVAD/Cog-VADU等既有行仍保留，但不占本次主六格最大值。

## Q35 的 Rule14(f)：最低应补的已有方法范围

在假定 Q35 为本次升级 backbone 并据其结果作公平性声明时，至少不能缺以下已有流程的**同 Qwen3.5-9B、完整两语料**版本；这是代码/协议可行性审计，不是新增方法设计，也不授权现在启动：

1. **CoReVAD**：当前最强 HMM W，且占多个 HCS pooled 格。`corevad_q3vl.py` 已有完整生成 decision+description、CLIP视觉/文字编码、local response cleaning、softmax refinement、Gaussian与position流程。必须重新生成 Q35 responses及其实际 answer-position fp32读数；旧8B description或单次global问句不能替代。固定 release 配置应完整保留；若再展示既有共同 selected 行，单列其选择身份，不按语料取优。
2. **AnyAnomaly**：固定 published HMM pooled最强，且 release per-corpus row造成现有最宽松上界。`anyanomaly_q3vl.py` 已有CLIP上下文/选帧、各context的Qwen response及数值读出、固定组合/raster。Q35版本应保留方法所需context与prompt流程；固定/共同参数结果作统一比较，按语料GT搜索仅可额外标注参考，不能作为统一系统。
3. **MARS**：固定 published HCS W和共同 selected ROC/W的来源。`mars_q3vl.py` 已实现四轮 description、正反证据、最终decision，需由Q35生成全部轮次并读自己的最终label位置。原始配置与已经登记的“+Gaussian，非release”辅助行分开；它们不能缩成global-only。
4. **朴素同模型窗口基线**：`naive_prompt.py` 的帧+字幕窗口问题及文本参考，按既有protocol用Q35给出matched证据。保留原plain question、frame/text来源、窗口/raster及readout定义；不能让它继承本方法的scope/history或复杂Integrator后再称朴素。此项补充backbone公平性，但不能替代前三个完整已发表方法。

EventVAD/Cog-VADU及旧LAVAD等本轮不占最强主格，单凭Rule14(f)文字不能据此额外要求所有方法都重跑；也不能以只跑这些较弱行替代上述最强者。完整最终表仍需保留它们已有有效结果和协议说明。是否已足够最终晋级还取决于其余Rule14及用户全部门，而非本最小覆盖表。

现有baseline GPU生成层使用 `vllm_common`、旧Qwen3-VL模型常量和旧vLLM环境；不是改MODEL字符串即可认定Q35兼容。Q35是hybrid recurrent/full-attention，之前裁定full-forward路径与官方nonthinking模板须延续；多轮生成、模板/label位置、图像输入、fp32 readout均要独立实际见证。Q35目前已有完整forward能力，方法均已有保留输入/CPU后端与统一评测入口，未发现算法上的不可迁移理由；**尚无这些baseline的实际Q35生成/读数验证**，不能宣称已完成或不可行。辅助CLIP等源属于原baseline方法本身，应明确保留并报成本，不能删掉后仍沿用其名称。

Q35 global-only、原8B broad-history缓存参考、同源HMM/平滑、key-only分别是消融/输入/decoder控制，都不实现上述方法的生成与refinement机制，因此不足以填补Rule14(f)。当前锁定Full不变，R4完整HCS和共同门未完成；本审计不提前启动或晋级，不宣称原目标达成。
