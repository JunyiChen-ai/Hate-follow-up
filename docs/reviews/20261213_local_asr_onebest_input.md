# Local ASR one-best 缓存投影独立审查

结论：**PASS，仅限 GT-free 输入投影/来源准备，不是新方法或已通过的 GPU Reader。** 审查 README、project.py、历史抽取/graph 代码和实际保存记录；独立重跑 CPU 文本投影，无 GT、GPU、新证据评分或方法设计。

`path_graph.tokenize_paths` 保留五个原 beam 的 softmax 权重与每个 merged path 对应的原 beam indices。project.py 先在五个 individual beam_weights 上 argmax，再寻找包含该 index 的唯一 path，取保存的 exact text；没有按 merged mass 排序选路径。Python max 的同值行为保留首个原 index。独立逐窗口以排序 (-weight,index) 重算选取并核对文本，全部一致；实际有 **4 个窗口**与 merged-mass argmax 结果不同，当前实现正确区分。实际没有最高权重 ties；另用合成 tied weights 检查首 index，及合并质量高于最高单 beam 的反例，符合定义。

独立执行 project.py 输出到 `runs/20261213_local_asr_onebest/independent_review/projected/`，manifest 与作者 `preflight/manifest.jsonl` 逐记录 exact。实际 native 输入 333 行且组合 ID 唯一，两语料 source 文件数、唯一 ID 集合、dataset、duration、窗口 i/start/end 与当前 native 均吻合。全部 source GT_read=false；可用记录五权重有限、非负、归一化在容差内，所选文本非空且唯一可恢复。不可用记录没有可选 graph paths，输出 text/selected_beam 为 null。

| 语料 | 视频 | 窗口 | 可用 | 不可用 |
|---|---:|---:|---:|---:|
| HateMM | 215 | 3768 | 3439 | 329 |
| HateClipSeg | 118 | 3591 | 3141 | 450 |

manifest 仅包含数据集、ID、duration、source_record 和窗口位置/availability/text/selected_beam。旧 hateful scores 未进入输出；旧 base 仅用作几何匹配。project.py 不实现后续 native fallback 或新 Qwen 阅读，README 的“不可用窗保留当前 native aligned speech”仍需在后续 Reader 代码审查/实际见证中验证，不能把本次准备 PASS 冒充下游完成。

历史 `r1_extract_main/config.json` 记录 openai/whisper-large-v3、beam5、length_penalty1、8s/16kHz、GT_read=false；extract.py 使用 do_sample=False、一次/video 语言识别和实际 waveform crop，availability 由 native 非空语音及实际音频存在决定。保存 beam 分数为序列长度规范分数，经 softmax 后只用于本次确定选择，不能称为校准 ASR posterior。这里没有重新抽取音频或从五个 hateful predictions 做 ensemble。

历史事实核对：`docs/reviews/20261025_m1m3_team/history.md` O5 明确普通 one-best coded/reviewed but never run；归档 `20261004_m1_lattice/README.md` 末尾也明确 R1/R2/R3 已跑后归档，三个控制集只准备/CPU code PASS，未运行完整 controls。现有 lattice run 路径搜索未发现 onebest 结果文件。故可记录为遗漏的普通输入对照，不可复活 Lattice 的结构创新或 revision 预算；不主张穷尽所有可能的仓库外运行。

来源归档记录实际 ASR 59.950735 GPU 分钟；README 仍计作新视频部署成本参考，当前仅投影零新 ASR/GPU 调用。6580 个可用窗的后续新 speech forward、prefix/global 与 native replay 尚未执行，10–30 分钟只能是估计。原 V/nativeASR/alignment 成本也不能删去。当前 scope-conditioned V/G 与该历史新 transcript 的同 runtime/prefix 兼容性需要 fresh native replay，不能仅凭几何相同断言。

证据：`runs/20261213_local_asr_onebest/independent_review/checks.json` 与独立 projected manifest/verification。没有新 metrics；仅输入替换，不计新候选，不影响 Q35 R4 主线优先级，后续所有原 whole/fusion/CI/最终门保持。
