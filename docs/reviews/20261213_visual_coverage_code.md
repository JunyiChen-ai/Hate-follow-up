# Visual coverage input study：独立 Rule 6 窄审

2026-12-13。**PASS：允许进入已登记的 GPU smoke/native reproduction 检查。** 未发现本轮输入实现的实质 bug。本结论不是完整 GPU 复现通过、方法晋级或 novelty 判断。审查 `README.md`、`prepare.py`、`read.py`、`coverage.py` 与直接复用的 src 输入/缓存辅助函数；未改代码或旧报告，未读取 GT，未运行 GPU。

## 输入选择与对应关系

`prepare.py` 从 manifest 对应原视频解码，采用与 native cache 相同的 container origin、decoded index、实际 PTS/time_base；要求 PTS 严格递增，仅保留 `[0,duration)` 帧。对每个整数秒目标取首个不早于目标的 decoded frame；同一帧命中多个目标只保存一次，PNG 不做尺寸/颜色增强。最后完整比较 native 的 decoded entries、origin、decoded count，并要求所有 native selected indices 都在 dense 集中。metadata 最后写入；正式 reader 只接收有 metadata 的缓存。

`dense_frames` 的 shifted 分支重新遍历实际 entries，对 1、3、5… 秒目标取首个 at/after 帧并去重，不按 dense 数组索引奇偶取帧。三分支都通过实际 PTS 的 `[window_start,window_end)` 选择局部帧。跨目标的大缺口可能使多个目标选同一帧；短尾窗/缺口也会使 native 与 shifted 数量不同。因此 equal-count 是正常完整窗口的控制意图，不应宣称每个实际窗口精确等量；输出 `local_counts` 可直接审计该差异。empty window 沿用原 reader 的无局部图片文本问句 fallback，不伪造视觉证据。

`coverage.py` 用原始 reader 的视频集/窗口边界配合原 native selected PTS，统计计数与首尾间隙；无 GT、模型调用或标签选择。其 first/last gap 是采样时间间隙，不是视觉有效内容覆盖的证明。

## 固定部分、隔离与复现含义

独立 AST 比较确认 `build_unified_cache` 与 20261209 原函数完全一致，scope 文本逐字相同。三分支共享同一 Qwen3-VL 模型、native20 全局图片、full ASR、一次 scope margin 及其 own stance；窗口/visual question/语音 midpoint 对齐算法均不变。每窗口只计算一次 S 并原样写入三个输出，G 同样共享。新实验没有导入另一实验目录，没有加载音频分支或把三个 V 输出平均/组合；输入研究本身符合规则 3。

隔离依赖既有 `frames_margin` 和 `margin`：每次读取都记住 prefix cache 长度，finally crop 回该长度，并恢复 ctx 的 rope；图片 suffix 临时增量不保留到下一分支。严格说这是共享 prefix 上的增量回滚隔离，而非每次完整克隆。native 分支在每窗三种 V 中先执行；dense/shifted 不进入 native 的输入。scope/S 是本次**重新计算后共享**，不是强行复用旧 margin 数值。

CPU mock 对新旧 read_video 的 native 分支验证了相同 frames、窗口问题与 S 路径；它不能证明真实 GPU 浮点输出逐位复现。正式 smoke 仍须核对同模型/processor/runtime 下的新 native 与原观察差异、分支次序隔离，以及 G/S 实际共享。只有新 native 复现边界明确后，才能把 dense 差异解释为取帧改变。对旧缓存的跨 runtime bitwise 一致不能由本审查预先保证。

## 输出、成本与评测边界

三个独立 JSONL 都使用共享 `window_prediction` schema，保留原生 V/S/G、window start/end、video ID/duration；无 arm ensemble。现有 helper 的原始 score_curve 仍为旧 reader 的 ceil(duration×4) 展开；同次审查后补入的 `score.py` 不使用它，而从原始 windows 重建 floor(duration×4) 帧中心曲线，并断言每帧恰好覆盖一次。没有新建另一套指标。

实际 collector 成本为共享 prefix + 每窗三次 V + 非空时一次 S。`coverage.all_local_calls` 记录这部分真实局部调用总数，`all_branches_seconds`/`standalone_seconds` 为本视频全部分支总耗时，peak_gib 是本视频 collection peak；不要把同一耗时乘三或将它当单一部署 arm 的耗时。helper 顶层 `calls` 是原单 arm 名义调用数，collection 总成本应使用 coverage 字段并加共享 prefix 的三次步骤。config 记录模型/torch/transformers/host/command，输入 metadata 记录解码成本。没有 GT 或训练/阈值计算入口。

同次审查最终计时增补确认：read_video 新增同步后 `prefix_seconds` 和 `branch_seconds`（native/dense/shifted/speech）累计，仅插入 CUDA synchronize/perf_counter，没有改变选择、问题、分数或缓存处理。可以报告 prefix+目标 V+S 的实测分支时间和，但它是同一次 collection 内的组成测量，非单独部署的端到端实测；帧列表准备等未包含的开销应由 total 区分。README 的隔离描述已改为 crop/rope restoration。

## 独立 CPU 证据

- irregular PTS 小例（含跨多个目标的大间隙）实际调用 dense_frames，odd targets 得到 decoded indices `[6,9,15,18]`，与直接按目标搜索一致。
- 两个已完成真实视频 hate_video_1、hate_video_10：完整 entries/origin 相等，native indices 为 dense 子集；各抽两张重合 PNG，四对像素逐值完全相等，未使用 hash。
- 新旧 read_video 的 CPU mock native 选择/问题/S 一致；三分支 S/G 共用，两个窗口的局部调用总数为 8，符合 3V+S。
- shared prefix AST 与 scope 字符串比较通过。

证据保存于 `runs/20261213_visual_coverage/check/independent/result.json`。这些小例不替代 preparation 的全 333 metadata 完成检查或 GPU runtime witness。不存在需要当前修改的实质 bug；保持上述解释和成本边界后可继续已登记输入诊断。

## 同次审查补充：已登记 score.py

在报告提交冻结前收到评分范围补充，继续同一次审查。**评分代码 PASS**。每个 view 单独构造 V/S 无标签 rank-normal LLR `2u`，缺失语音维度保留 0；没有把其他 view 的输出混入任何一条预测。same-source controls 在同一 view 内共用发射和 key；跨 view 的 V CDF 与 raw V/S local key 会随新观察改变，这是完整输入替换，不能将跨 view pooled 差异全部归因于时序排序。

两条独立二值链用 `logsumexp(lv,ls,lv+ls)` 合成 OR logodds。hmm_fixed/hsmm_fixed 分别调用已审共享 `fixed_binary_logodds` 的 k1/k2（80 秒均值）；independent 直接用单窗 LLR。moving3、Gaussian sigma1/radius3、median3 均作用于 independent OR logodds，边界为 nearest，与登记一致；它们并非平滑 probability。raw_posterior 名称下实际保存 logodds，计划已正确禁止把它当校准概率。

每个 view 的两个固定 key 分别为原始 mean max(V,S)/跨视频标准差，以及再加 G/跨视频标准差；各自加同一 centered withinrank。key-only 直接输出视频常数。六模式 × 三读出 + 两 key-only = 每 view 20、每语料 60，遍历 glob 正确覆盖所有输出。输入验证215/118唯一 ID 数；paired collector 的共同循环保证三视图 ID/时长/G/S 对应，正式 native reference 逐值/指标复现仍应在数据齐全后保存证据。GT 只在全部预测关闭后传给统一 evaluate_four_datasets，未参与分数或统计拟合。

CPU 实际调用 score.main：生成 215 个**合成**三窗口视频以满足固定 cohort 断言，三视图输入相同，含 speech 缺失与 ties，拦截 canonical evaluator 不读 GT。恰有 60 次评测调用；相同输入的全部三视图/六模式/三读出结果精确相同。独立用直接指数和计算 OR，并核对三种 smoothing 与每窗 32 帧展开，最大误差 `2.220446049250313e-16`。证据 `runs/20261213_visual_coverage/check/score_independent/result.json`。未运行真实语料评分；这不替代正式 native reference 数值复现，也不包含未实现的后续 MAP/BMA 控制。

## 冻结前 isolation witness 开关窄确认

静态确认最后新增的 `--verify-isolation` 默认为 false，main 正确传入 read_video；launch 的第四参数为 `verify` 时才加该 flag。开启时，每窗三次 V 与 S 完成后，使用同一 native 帧集合/visual 问题重新读取 native V；有 S 时使用同一 speech 问题重读 S；分别 assert margin 精确相等。回放值不写入正式 V/S，额外调用进入 all_local_calls，时间进入 isolation_replay，总时间包含回放，config 与 coverage 留下开关记录。不开启时无新增推理。该检查可发现跨分支状态残留，但本次只静态确认检查路径，不声称实际 GPU 隔离已通过，也不将它替代旧 native 缓存的独立数值复现。未发现该增补的实质 bug，可以冻结并交执行 reviewer 进行 fresh GPU witness。
