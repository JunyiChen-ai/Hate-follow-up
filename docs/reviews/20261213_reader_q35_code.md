# Single Qwen3.5 Reader：独立 Rule 6 输入实现审查

2026-12-13。**PASS，允许进入独立真实权重 BF16 GPU witness；不代表该 witness 或全量运行已通过。** 审查 README、engine.py、read.py、cpu_check.py、download.py、launch/server.sbatch，及其直接复用的src输入/YesNo/RoPE辅助代码。独立完成实际processor与小随机权重真实模型类CPU检查；未加载真实9B权重做推理、未运行GPU、未读取GT或产生真实新模型指标，未修改作者代码/论文/评测器。不作novelty审查。

## 模型与加载边界

G/V/S均由同一新 Qwen/Qwen3.5-9B 输出，不混合旧Qwen margin、waveform模型或ImageBind观察。图像路径、native0.5fps、global20、完整ASR、对齐speech slices、8秒窗、policy和问题复用旧source；checkpoint/template/tokenizer改变属于明确登记输入替换。官方模型页与HF文档确认为Qwen3.5图文模型，文档不能证明本任务效果。[官方模型页](https://huggingface.co/Qwen/Qwen3.5-9B)、[Transformers Qwen3.5文档](https://huggingface.co/docs/transformers/model_doc/qwen3_5)

loader显式BF16、sdpa、cuda:0、eval及requires_grad=False，model_type必须qwen3_5；missing/mismatched/error信息非空即拒绝，unexpected只接受mtp.前缀。实际本地Transformers类声明可忽略mtp附加权重，单步主模型不使用它；这不是允许随机初始化主模型参数。下载脚本核对index列出的shard存在且非空，记录路径/大小而非内容hash；下载成功不能替代随后严格模型解析/加载。真实checkpoint的loading_info仍需GPU witness保存。

## 缓存隔离与历史模板

Qwen3.5同时包含recurrent linear-attention与full-attention状态，旧crop回滚不足以恢复前者。新代码对global分支及每个local分支都 deepcopy整个实际cache对象，不调用crop。verify模式递归遍历所有cache tensor，检查值相等且非空tensor storage指针不相同；read_video另在完成build后保存全部基础tensor快照，每窗后精确比较，防止分支残留。所有local调用使用副本，返回后销毁并恢复共享rope。

global query在prefix副本上计算自身Yes/No margin，stance按z>0决定。后续历史不是把generation prefix的空think块硬留在cache中：使用官方非thinking模板，在后续user上下文中编译completed scope+stance历史，通过sentinel确定head，并将这个实际history suffix追加到未受global query污染的prefix。随后每次full-render必须starts-with同head。这保留新模板对历史assistant reasoning的处理，而非用旧模板拼接规则蒙混过关。

独立CPU检查不仅比较浮点margin，也比较processor展开图像token后的 **full input IDs = prefix IDs + history suffix IDs + local suffix IDs**；V/S四条路径精确成立，避免随机小模型数值恰巧接近掩盖token seam错误。scope文字与旧Reader相同，新增模板自然改变token序列，不应声称与旧8B逐token相同。

## RoPE、模态标记与图片绑定

prefix调用前清rope，保存实际prefix delta；history replay前恢复prefix rope，并用拼接完整IDs与global image_grid重新核对位置delta和cache length。视觉suffix用其实际image_grid生成relative多轴位置，加上prefix历史的logical_start；文本suffix由模型根据cached length+rope delta继续。分支结束均恢复ctx rope。full-reference清rope并从完整context重新处理图像，随后恢复ctx。

本地HF5.15实现需要multimodal token types。继承的model_inputs保留processor返回的mm_token_type_ids，缺少而有pixel_values时按image token补充；positions同样按实际模型签名传mm类型。此实验只用静态image，不混入video模态。局部图像数、grid数、展开image token数量逐次对应，完整参考加载global files+local files，顺序与render一致。

输入几何沿用FAMILY_IMAGE_KW的65536/100352像素约束；Qwen3.5 processor默认上限更高，但调用参数显式覆盖，并由encode_prefix检查实际global grid像素上限。图片转RGB无额外增强；local encode使用同一img_kw。checkpoint-specific processor处理仍是换模型的一部分，不能称所有内部视觉特征与旧模型相同。

## Margin、读数、时间与成本

最终score取last hidden，经选定Yes/No输出head权重FP32乘法与两组logsumexp差；不是自由生成后再解析。独立检查新tokenizer的12个大小写/前导空格变体均单token、Yes/No组不相交，继承label_ids取首token在这些实际变体中没有截断多token问题。head为模型原output embedding；无新温度或label校准。

原fixed_windows、window_text、aligned_slice与local_frames使用现有输入；无speech时不调用S并保持字段缺省，有speech时确实读取同新模型。输出window_prediction保持原有schema和原始ceil4fps预览曲线；最终登记decoder的floor4fps/canonical评测属于后续评分阶段，未在这批采集脚本中实现，也不能将原max(V,S)预览当最终方法。无GT/evaluator导入进入本次Reader。

prefix成本明确包含vision prefix/global query/history replay三次forward，局部V/S分别计时，cache deepcopy包含在local耗时。verify额外global full-reference、每个存在的V/S replay+full-reference进入verification_seconds及checks，total包含全部；local_calls只计正式局部调用，不含验证调用，不能用它当smoke全部forward数量。正式无verify路径不执行诊断回放，模型load_seconds另记录。GPU显存峰值由实际运行测量，静态审查不保证32GB足够。

Slurm脚本指定local-sc448960、GPU1/4CPU/32G，目标仓库输出，作业内nvidia-smi和CUDA检查；非零limit自动加verify，正式limit0不回放。EXIT保留日志，失败不伪装DONE。bash语法检查及本地真实`read.py --help`通过。本审查没有提交job；执行端仍须核对实际环境/输入和新输出目录。

## 独立CPU证据与尚待验证范围

独立另建seed41的小随机FP32实际Qwen3_5ForConditionalGeneration，保留3linear+1full-attention层，使用真实processor、另一个真实视频non_hate_video_8的global20/nativeframes/ASR及两个窗口V/S。四条cached/full-reference margin误差均0，重复cached exact；完整expanded-token seam逐条精确一致；所有基础cache tensor不变，主动修改clone tensor不影响原cache。真实tokenizer label组也通过上述检查。

证据 `runs/20261213_reader_q35/independent_review/cpu_witness.json`。它独立于作者cpu_check；作者脚本检查方向正确，但作者已报告的1.2e-7结果不冒充独立证据。CPU日志中的processor文档字段告警不是推断异常；实际CPU检查成功退出。

仍必须由执行reviewer完成已登记的**真实9B权重BF16 GPU** witness：每个global/local cached-vs-full margin差≤0.1、cached replay exact、base全部tensor unchanged、图像/token绑定和loading_info有效。不得用本CPU PASS替代这些条件，或在失败后根据新指标放宽容差。未发现当前实现需要先修改的实质bug，可以进入该fresh witness。

## 同次补入：score.py / summarize.py

报告冻结前收到下游两脚本，继续同一次窄审：**PASS**。score只读指定新Reader source，要求215/118唯一成功记录，每条model必须Qwen/Qwen3.5-9B且non_thinking；没有读取旧margin或其他模态模型。V/S秩池各自只含实际观测，missing S=0。六decoder、OR、三个posterior读出及两个key-only与已审visual_coverage公式相同；新增global_only直接输出本新模型G视频常数。输出网格明确floor4fps、逐帧恰覆盖一次，独立于Reader预览曲线。6×3+2+1=21/语料，输出关闭后统一canonical评测，标签不参与任何分数。

summarize要求每语料21且键相同，whole六格损失底线及同指标两语料+1、fusion同posterior no_global/raw对照ROC/AP差≤.5的定义保持原注册；key_only/global_only不进入fusion通过集。它只转录canonical metrics，不实现评测或CI，固定主q35/hmm_fixed/no_global不变。

独立用此前visual_coverage审查的215个合成记录（补新模型来源标记）实际运行新score，捕获21次canonical调用而不读取GT；20个共同输出与原合成reference逐值完全一致，global_only逐帧精确等于G。另用两语料42条合成metrics实际运行summarize，验证21配置及fusion拒绝例、global-only非晋级候选处理。证据 `runs/20261213_reader_q35/independent_review/scoring/result.json`。正式新模型数据尚未产生，本附加检查不声称新模型性能或输入质量已通过。
