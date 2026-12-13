# Local ASR one-best scorer/launcher 独立窄审

结论：**PASS，仅限已注册输入控制的评分与启动路径。** 审查 score.py 和 launch/server.sbatch；独立使用真实 native 缓存、mock canonical 入口，不读取 GT 或运行真实性能/GPU。

六 decoder 的 unary 秩变换、缺 S neutral0、共享 fixed k1/k2、OR、三种 post smoothing、4fps floor/frame-center 映射及 native/signed/raw 读出与先前冻结公式相同。每次运行生成6×3+3=21路；native、onebest、shifted 三次独立运行构成63/语料、126总数，scorer 本身每次只接受一个 source/shift 标志。所有文件关闭后才调用唯一 canonical evaluator，没有自建指标。

独立两语料 native 21 路分别与 contrast_chain 已有对应原8B预测比较，共42路，ID、duration、整个 score_curve 逐值 exact（method 名称按新 reader 命名，不声称整份 JSON 文本一致）。对应 mapping 为 fixed HMM/HSMM、independent、moving/gaussian/median post 及3 key-only。此为预测级复现，未读真实 metrics。

shift 在建好同一语料 normal-rank evidence 后，仅对每视频有 S 的 indices 作 np.roll(...,1)。不移动缺失位置、V、G；means/globalvals 在移位前从 raw 读数计算，所以 key 固定。独立包裹共享 fixed 推断函数，捕获实际输入，逐视频核对 k1/k2 两支的 V exact、S 等于原 observed 顺序 roll1、observed 多重集相同、缺失位置0。三种 key-only 预测文件 native/shift 逐字相同。alignment_control 记录 observed 数及 changed 数；0/1 observed 或相同值的无效移位可由 changed=0 识别，不应宣称它提供有效对齐干预。

配置必须明确 Qwen/Qwen3-VL-8B-Instruct；记录中存在 model 字段时也必须一致，旧 native 缺字段按其冻结配置兼容。独立将 config 改成 Q35、单条 record 改成 other，均被拒绝。不能把“省略 model 字段”视为任意新 source 的模型来源证明；这里允许的是已审 native legacy source。

独立运行 native/shift 两语料合计84次 mock evaluator 路由，输出各21路；模型错配在调用评测前拒绝，重复输出目录立即 FileExistsError，不触发新评测。输出中 mock 阶段无真实 metrics。尚无新 onebest 读数，本次未声称126真实评分已完成。

launcher bash -n 通过，使用 lab-server 的 local-sc448960、GPU1、CPU4、32G 与同目录 read.py；manifest 指向已审 preflight/manifest.jsonl，输出由第二参给出，第三参非0会同时启用 limit 和 verify；正式0不带重复验证。当前 env、CUDA 检查和 EXIT 日志复制路径明确，没有绕过 Slurm。脚本未提交，本次不改变 Q35 R4 优先级。真实 GPU source 仍须通过 fresh native exact/proof 见证后再评分。

证据：`runs/20261213_local_asr_onebest/independent_scoring/{check.py,checks.json}`。这是无新模型调用的评分控制；缓存来源 ASR、Reader acquisition 与新视频 production 成本仍需单列。PASS 不授予 novelty、预算重置或 whole/fusion/CI 晋级。
