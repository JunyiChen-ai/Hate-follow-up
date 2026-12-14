# 推理和后处理耗时（2026-12-14）

## 同视频、同设备、同骨干

选取既有计时面板中的 12 条 HateMM 视频，每个时长分位区间取中点。视频平均 134.2 秒。模型推理在 sc448960 的 RTX 5090 上运行，视觉语言骨干为 Qwen3-VL-8B。表中是**每条视频的平均推理秒数**，以及 CPU 后处理每条视频的毫秒数。HateSpan 的 Reader 比 Direct 多 0.86 秒，约 40%。它在这批视频上比另外五套方法都快。

| 方法 | 模型推理（秒/条） | CPU 后处理（毫秒/条） |
|---|---:|---:|
| 朴素 Direct | 2.15 | 0.007 |
| HateSpan | 3.01 | 2.556 |
| CoReVAD | 6.58 | 0.063 |
| ProbeVAD | 7.31 | 0.196 |
| AnyAnomaly | 9.61 | 0.063 |
| EventVAD | 15.02 | 0.030 |
| MARS | 20.93 | 0.038 |

- 排除视频解码、抽帧、音频处理、ASR、对齐、预先计算的事件边界、模型加载和评测。保留读取缓存图片、输入编码、方法自身的模型调用及读出，包括 CoReVAD 的 CLIP 和 AnyAnomaly 的上下文构造。MARS 等方法合计生成、分数读出两个阶段，不把 GPU 读出计入 CPU。各方法保留自己的批大小、采样率与实现，数字反映批处理总耗时除以视频数。没有测单请求延迟或纯 CUDA 内核时间。
- HateSpan 使用 [8 秒缓存读数](../runs/20261214_supplement/windows/HateMM/w8.jsonl) 中相同 12 个 ID 的前缀、视觉和语音耗时。8 秒最先执行，计入完整前缀。原计时面板重跑转录时这 12 条为 2.90 秒/条，改用冻结转录的记录为 3.01 秒/条。三套共 36 条原计时样本的 Reader 总计 121.90 秒，后处理总计 0.0963 秒，平均为 3.39 秒和 2.67 毫秒。详见[原计时明细](../runs/20261214_supplement/cost/logs/panels.csv)。
- 旧实验在后台并行解码，无法拆出等待时间。保留[排除的旧计时](../runs/20261214_supplement/cost/logs/legacy_excluded.csv)作核查。只补测六个方法的 12 条缓存输入，重用已有转录与事件切分。输入边界和相应文本、帧数与旧记录核对通过。MARS 的一次中间回答和 EventVAD 的一次文字分数解析失败，概率读出均完整。没有把新生成的分数用于更新精度表。见[补测输出](../runs/20261214_supplement/cost/2862)、[核查记录](../runs/20261214_supplement/cost/matched/checks.json)。
- CPU 在 sc474397 从原实验读数开始，排除磁盘读取，预热一次再重复 11 次，每次除以 12 后取中位数。HateSpan 包含无标签统计、HMM、融合、Integrator 和 4 fps 映射，12 条单独组成参考池，仅用于计时。MARS 与 EventVAD 用 s5_raw，CoReVAD 用 prob_lrc1_tau0.05_g9-5_pos1，AnyAnomaly 用 k4_grid_per_corpus，ProbeVAD 用 sig5.33333。六个基线的重放都与原预测逐帧一致，绝对误差不超过 1e-10。推理和后处理为分阶段测量，CSV 中相加值为估算。详见[计时表](../runs/20261214_supplement/cost/matched/panel.csv)和[后处理复算](../runs/20261214_supplement/cost/post/post.csv)。

## 已有全量逐视频日志

每格为 Direct / HateSpan Reader，单位为秒/条。三列分别匹配 215、118、1151 个视频 ID。六个骨干的 18 组对照中，17 组 Reader 耗时更长。两主数据都在 sc448960 上计时，DeHate 的 Reader 来自另一台 5090（sc474397）。Qwen3-VL-8B 原 Direct 日志存在解码等待，未用小样本替代全量数字。

| 骨干 | HateMM | HateClipSeg | DeHate |
|---|---:|---:|---:|
| gemma3-12b | 11.49 / 11.99 | 20.22 / 18.78 | 8.14 / 9.11 |
| internvl35-8b | 4.05 / 5.52 | 6.87 / 8.84 | 2.77 / 4.13 |
| llava-ov-7b | 8.37 / 13.11 | 14.94 / 21.83 | 5.93 / 9.83 |
| q25vl-7b | 2.63 / 3.34 | 4.59 / 5.43 | 1.85 / 2.55 |
| q3vl-2b | 1.05 / 1.61 | 1.84 / 2.64 | 0.72 / 1.21 |
| q3vl-4b | 1.46 / 2.26 | 2.55 / 3.68 | 1.02 / 1.68 |

Qwen3-VL-8B 全量 Reader 每条分别为 2.97、4.79、2.30 秒。各骨干后处理用完整参考池重放，逐帧复现原始结果。DeHate 用 1341 条无标签读数进行后处理，Reader 仅在有评测资格的 1151 条上统计。见[全量日志与来源](../runs/20261214_supplement/cost/logs/backbones.csv)。结果为 development-selected，未修改论文。
