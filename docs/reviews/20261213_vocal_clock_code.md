# Candidate 4 vocal clock：独立 Rule 6 code review

2026-12-13。**PASS，未发现阻断评分的实质 bug。** 审查 `README.md`、`model.py`、`score.py`、`text_inputs.py`、作者 `check_math.py`，及同次补充的 `summarize.py`。本审查独立进行了 CPU 枚举、边界和合成前馈验证；没有读取真实 GT、运行真实候选指标或 GPU，没有修改作者代码、论文、评测器。此前 Rule4 的窄 novelty 边界不变。

## 推断数学与机制进入分数

`clock_logodds` 以均匀二状态初始分布、状态1相对状态0的 LLR 发射，在每条边用 d 对应 T(d) 进行 log-domain forward/backward。diag=(1+.8^d)/2，offdiag=(1−.8^d)/2；offdiag 用 expm1，小 d 不因直接相减丢失精度。d=0 是 identity，禁止跨边换状态，log0=-inf 在递推中正确处理；d=1 恢复既有 q=.1 HMM。所有 emission 和两方向消息都进入最终 posterior odds。

speech d 使用连续窗口中心间 availability 积分差/8；平均 a 使用实际窗口起止积分除真实窗长，包含短末窗。full 用平均 a 乘 speech rank-normal LLR；视觉用原共享 fixed_binary_logodds。missing S 的 evidence 初值0，既不进入 speech empirical pool，也不被伪装成负证据。raw key 的 missing S 同样为 LLR0/conditional .5，与最终登记一致。

`gated_or` 化简为

`logsumexp(v, log(a)+s, v+s) − logaddexp(0, log(1−a)+s)`，

等于 `logit(1−(1−sigmoid(v))*(1−a*sigmoid(s)))`。a=0 时返回纯视觉，a=1 时返回通常 OR；不先将强 LLR 转概率再取 logit，无人为 clipping。独立小值概率对照误差 `2.220446049250313e-16`，±1000端点测试 finite。

## 实际支持、来源与尺度

Availability 强制 feature bins 数等于 ceil(WAV duration/2)。每两秒一个偏好，最后 bin 截至实际音频终点；积分在终点后保持累计值，at(t) 在 `t>=audio_end` 时返回0。因此较短完整音频后的尾部不会 carry-last。整文件缺失、空音频或shape不对应会失败，不被替换成 silent 输入。实际音频结束定义来自已登记 `data/audio16k` 完整解码 WAV，而非 GT。

已读取父目录 `data/retrieval_hate_repro/PROVENANCE.md`、audio16k provenance 与仓库 ImageBind audio baseline 的抽取/打分约定。缓存是既有 waveform AUDIO 分支的2秒1024维输出；文本与视觉另一套模型输出未混入该分支。独立仅抽查每语料一个实际缓存及对应 WAV：feature bins 与 ceil(actual WAV/2) 相等，norm约20。完整333核查是作者的 input_check 证据，**不是本审查重新完成的工作**。

本地 ImageBind `_create_modality_postprocessors` 明确 AUDIO=Normalize+固定scale20，TEXT=Normalize+learned scale；score 把 AUDIO 单位归一化并保留原始 text 输出scale，符合已存在 baseline 约定。真实 prototype 文件 shape(4,1024)，norm约100；没有再乘20或重新归一化文本。text_inputs 严格加载完整 pretrained state 后只保留 text 模块、CPU float32 eval/no_grad，四个固定非 hate 原型没有访问视频/ASR/标签。作者已有一次 CPU模型前馈；本审查没有重复模型前馈。

独立实际 tokenizer 调用验证绝对 BPE 路径有效，得到4×77 tokens。首次误用 HateVLM 环境因缺 torchaudio 在导入时失败；使用作者实际 HateVideo 环境成功，未把前者当代码缺陷。正式脚本应使用已记录的 HateVideo 环境。

冻结前数值澄清已核查：score 显式将 feature/prototype 转 float64，再 norm/dot/logsumexp，避免原float32已观察到的过早a=1舍入；没有改模型提取结果、温度或公式。本审查再次实际跑过该最新 float64 main 的合成前馈。float64并非对任意极端输入“永远不舍入”的理论保证；这里无新增饱和常数，gated_or 同时支持精确0/1端点。

## 时间映射、key与所有控制

原生来源固定215/118唯一ID成功记录；每语料 V/S 独立按全部可用原生窗读数计算 average-rank normal LLR2u，所有 decoder 共用同一池。每视频以 floor(duration×4) 帧中心匹配原窗口，断言每帧恰好一次覆盖，不用插值。activity key 在这些同一帧中心对 raw gated-OR logodds求均值，再除自身跨视频std；这是登记的离散4fps时间平均，不是未说明的连续精确积分。native key与signed key沿用原始等窗口meanmax和原 G/std。视频常数不改变同一 posterior 的 within排序；centered rank保留ties。

16模式×5读出=80文件/语料：full/no_clock/no_emission_weight/no_availability/independent/shifted，加 HMM/HSMM/moving/Gaussian/median 各weighted/unweighted。简单平滑分别作用于各通道LLR，之后使用同一个物理 gate，与最后登记一致。HMM/HSMM 调用唯一 src.shared fixed函数，mean10窗口，k1/k2；Gaussian sigma1/radius3、moving3、median3 均 nearest。

no_clock 固定 d=1但保留 emission weight和物理支持；hmm_weighted 与其是同一个数学模型，独立验证误差约4.4e-16。不能将两者当不同贡献。no_emission_weight 只去发射乘数；no_availability 同时令 frame gate/mean a/d为1，确实删掉完整 availability 机制。shifted 对原2秒a数组半程循环左移，重新用于积分、gate与key，audio support不变；短末bin使按时间加权分布不严格不变，README已如实限定。除这两个明确改变 a 的控制，其余模式 activity key 精确相同；native/signed key始终共用。各模式重复 key_only 是已登记输出计数，不是额外模型。

唯一 GT 路径出现在全部预测句柄关闭后的 canonical evaluate_four_datasets 调用；无标签进入prototype、rank池、时间积分、尺度或评分。真实CLI `score.py --help` 成功，避免此前 visual coverage 实验的脚本目录导入覆盖遗漏。新输出目录要求不存在，不覆盖既有候选或native源。

## 独立验证与汇总工具

- 非齐次 N=1/3/4 全路径直接概率枚举，含d=0、分数d和d>1，最大posterior logodds误差 `4.440892098500626e-16`。
- 独立按分段长度求积分，对照 Availability 边界与终点后零支持；weighted HMM/no_clock 恒等核对通过。
- actual main 用215个**合成**视频、8秒+0.5秒窗、8.2秒音频、缺失S、固定人工prototypes/feature运行；截获80次统一评测入口，不读取GT。全部输出shape/finite通过，未变化a模式的key_only精确相同，音频结束后的最后帧退化为纯视觉；no_clock与weightedHMM原始曲线最大误差 `8.881784197001252e-16`。最后float64版另跑一次合成main，80出口通过。没有跑真实语料指标。
- summarize 每语料要求80条canonical metrics、两语料键一致，转录ROC/AP/within至百分数；whole要求六格损失底线(.5,.5,1)及同一指标两语料+1，fusion比较同mode的raw_posterior/native_key ROC/AP强者，最多损失.5。实际用160条合成metrics验证whole失败及fusion失败例，计数正确。它不计算CI或机制门，pass_both仅点估计筛选。key_only也被转录/计算点门，不能仅凭此把常数控制视为通过机制检验；真实常数曲线within=.5，也会受到whole门约束。

独立证据目录 `runs/20261213_vocal_clock/independent_review/`：`math.json`、`input_samples.json`、`pipeline/result.json`、`final_delta.json`，保留合成输入/输出。作者 check_math 的测试方向合理，但上述结果来自本审查另写的枚举与前馈，不借用作者 PASS 作为独立证据。

允许执行冻结的完整CPU评分。所有最终结果仍须按原共同配置、强简单对照、paired CI、组件必要性和novelty边界判断；代码 PASS 不预判候选有效。
