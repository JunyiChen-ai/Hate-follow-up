# Candidate 4 vocal clock：独立 Rule 4 proposal review

2026-12-13。结论：**PASS，允许实现后进入独立 Rule 6 检查；不等于 novelty 已证实、性能预测或晋级。** 只审完整提案，不代作者设计新方法，不实现、不运行指标/GPU，不改变进行中的 visual R1。审查依据为 `experiments/20261213_vocal_clock/README.md`，包含提交前澄清：missing S 在 raw key 中也用中性 LLR0/conditional .5，而不是删除 speech contribution。

## 四项 STOP 的独立判定

| 条件 | 判定 | 具体依据 |
|---|---|---|
| 来源方法已用于 hateful detection/localization | 未触发，但允许主张范围很窄 | ImageBind、语音活动预处理、动态模态权重都已有 hateful 应用，不能作为创新。实际检索未发现以累计 vocal availability 作为条件 speech 状态的运行时间、再结合 availability-conditioned event 的这一完整机制在该任务使用的明确先例；这不是“证明不存在”。 |
| 纯 ensemble | 未触发 | 注册方案只用一套 native Qwen V/S，另一个模型只读取 waveform，输出非仇恨的声活动偏好。不引入第二个视觉/转录判别器、不平均多个同信号 hate score。ImageBind 的四个固定文本原型属于同一音频匹配模型的类别描述，不是四个独立模型。真实缓存的 waveform-only 来源须在输入预检和 code review 落实。 |
| 纯 calibration / 后处理 / 平滑 | 完整候选未触发；单独 gate/clock/readout 不自动获 novelty | a 不是仅对已有最终分数单调变换或加常数：它改变条件 speech 链的转移时间、发射强度及帧级事件含义；新的声学观察进入推断。完整候选因此不仅是常规平滑。然而 time-change 本身是已知数学工具，单独动态平滑或将完成的 posterior 乘 VAD 不能以新名称获得 novelty。注册的相同 a、相同 key 的简单 gate 强控是决定是否剩下可主张机制的必要实验。 |
| 纯工程技巧 | 未触发 | 与“换四个 prompt/加一个编码器/提高采样率”不同，提案给出了明确的条件状态、时间变换、发射和事件映射，并登记可删除/错位控制。模型换入、四个原型、固定常数与 key 本身不算科研贡献。 |

此 PASS 针对完整注册机制，不是允许把以后删剩的普通 VAD gate 或调过的 key 继续称为 vocal-clock 创新。若 matched simple gate 已解释收益，就应按登记删除 clock、停止该必要性主张；是否还有完整新方法需根据最终实际机制判断，不能仅改 claim 宣布完成原目标。

## 实际网络检索与可核查先例

本轮实际发出16个 query（2026-12-13），并打开/检索下列 primary papers。查询原文：

1. `hateful video localization voice activity detection hidden Markov speech temporal audio`
2. `hate speech detection "voice activity" "Markov"`
3. `hateful video localization "ImageBind" audio silence`
4. `hidden Markov model "operational time" activity time transition`
5. `"hate" "vocal activity" detection localization`
6. `"hate speech" "voice activity detection" localization`
7. `"hateful" "time transformation" Markov`
8. `"hateful" "availability" "ImageBind"`
9. `"MultiHateLoc" arxiv`
10. `"hate" "vocal" "clock" localization`
11. `"hate speech" "continuous-time" Markov`
12. `"An Investigation into Explainable Audio Hate Speech Detection"`
13. `"hate speech" "activity-conditioned"`
14. `"hateful video" "voice activity"`
15. `"speech" "operational time" hidden Markov`
16. `"Modeling nonhomogeneous Markov processes via time transformation"`

- **Time-change 并非新数学。** Hubbard、Inoue、Fann 的工作将非齐次 Markov 过程变换到 operational time，用于疾病过程；它证明这种时间尺度思路有成熟外任务来源，不是本候选首次发明。本次未检索到它以 vocal-time conditional hate state 的形式用于 hateful 视频任务。[Modeling Nonhomogeneous Markov Processes via Time Transformation](https://pubmed.ncbi.nlm.nih.gov/18047532/)
- **HMM+VAD 并非新组合。** 视听 VAD/声源定位已有 HMM 建模语音与静默的研究；其目标是声音活动及说话者空间位置，不是对已观察声活动进行 hate-conditional state 推断。[Voice activity detection and speaker localization using audiovisual cues](https://www.sciencedirect.com/science/article/pii/S016786551100273X)
- **ImageBind 已用于 hateful video detection。** ImpliHateVid 使用图像、文本、音频的 ImageBind 表征及对比学习。因此不能声称“首次把 ImageBind 或音频输入引入 hateful video”。该证据不等于此完整 conditional-clock 方法已出现。[ImpliHateVid](https://aclanthology.org/2025.acl-long.842/)
- **动态模态重要性已有 hateful localisation 先例。** MultiHateLoc 的 modality-aware temporal encoding、dynamic modality selection/cross-modal fusion 是直接相关对照；查看其方法段，未看到 vocal-time Markov chain。不能把“按时间抑制不可靠模态”这一宽泛命题当新贡献。[MultiHateLoc](https://arxiv.org/html/2512.10408v1)
- **Hateful video 的 gating 也不是新概念。** CLARA 使用 clip 表征、专家路由及 source-level gating；读其相关方法段，没有看到累计声活动时间驱动条件 speech 链。[CLARA](https://arxiv.org/html/2608.15905v1)
- **语音/音乐分解和 speech anchoring 已有先例。** LELA 用语音、音乐及视觉/OCR/video captions 做逐帧评分和跨模态 max；不包含本提案的 operational-time 链，不能主张首次区分 speech/music。[LELA](https://arxiv.org/html/2602.09637v1)
- **音频仇恨的时间定位不是空白。** Explainable Audio Hate Speech Detection 提出 WhisperX→文本 hate→音频时间映射与端到端 frame rationale 两路。其方法说明音频时序对齐已有研究，但不是所提 conditional clock。[An Investigation into Explainable Audio Hate Speech Detection](https://arxiv.org/html/2408.06065v1)
- 商业音频 moderation 已明确列出 VAD→transcription→content analysis（包括 hate speech）。它足以反驳“VAD 首次服务于 hate detection”的宽泛说法，但不能据此认定本候选完整机制已被使用。[SafetyKit audio moderation](https://www.safetykit.com/content-moderation-with-ai/audio-moderation)

检索中许多关键词结果只是主题标签或目录共现，没有作为方法相同的证据；也未以“Markov 字样未找到”单独证明差异，而结合了所读方法描述。文献覆盖有限，最终主张仍需随实际保留机制复核。

## 与内部历史及输入边界的区别

已读候选44 `archive/experiments/20261014_m1_speaker_bound/README.md`：其预检/拟议机制围绕 speaker identity、speaker-conditioned reading 及按同一说话人轮次串联链。这里没有身份、重读或说话人归属；同一 speech 状态沿总 vocal 时间演化，且活动偏好进入事件支持。两者都有“非 wall-clock 持续性”的思想，不能掩盖这种联系，但它不是候选44原样复活；旧预检失败也不能作为本候选必然失败的理由。

本地 provenance 在 `data/retrieval_hate_repro/PROVENANCE.md`（父目录，非 imagebind_audio 子目录），记录215/118音频缓存从既有抽取复制及生成脚本。该文字不独立验证本提案假设的2秒时间网格、norm/scaling或全部尾部；README 已将这些列为实现前输入核验。本审查未进行模型调用或完整 shape 检查。若发现实际源含另一模型的视觉/转录判决，则必须重新处理规则3边界；不能仅凭文件夹名保证 waveform-only。

ImageBind softmax 在四描述之间的质量只是模型偏好，不是经验证的 vocal probability；conditional state 与 raw Qwen logit 的概率解释是建模假设。文本原型可能漏掉其他声音、a 可能无区分力、clock 可能有害，都属于实证问题，不能在规则4中以先验失败可能性 STOP。missing ASR 与 physical silence 的区别已在修订登记中保持；后续实现应确实使用中性 LLR而非自动把缺失当无声。

## 放行的准确含义

现有完整机制不符合四类明确 STOP，因此 PASS。注册的 no-clock/no-emission/no-availability、错位、相同输入 gate HMM/HSMM/平滑、raw/local/key-only 和两语料共同门均应保留；不增加新审批门，也不要求实现前理论保证。成本登记区分缓存复用与新视频仍需 ImageBind audio forward，这点合规；5–15分钟只是未测预测，不能当实测成本。后续 code review、全量证据和原最终目标仍独立适用。此报告不通过更改论文 claim 结束研究。
