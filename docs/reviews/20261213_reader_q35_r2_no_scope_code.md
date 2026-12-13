# Qwen3.5 R2 去 scope 历史：独立窄代码确认

2026-12-13。**PASS，允许进入独立R2实际GPU witness。** 仅审 full_read.py 的 scope_history delta、server_full.sbatch第四参数及verify_full兼容检查，不重开proposal/泛化审查，不提交、不改论文或作者代码。未运行GPU、真实权重forward或读取新GT。

默认参数为own，合法值限定own/none。唯一进入local输入的变化是ctx.history在none分支设为空列表；prefix msgs/files、scope global query、local question、原生图片/时间与aligned words均保持。global仍先完整forward，计算自身stance并记录z_video；none只是不将其问答历史传给local。各query始终完整forward、清rope、不使用cache，因此上一global计算也不会通过recurrent/KV残留进入local。

none并不删除prefix中的policy或full ASR，也不把global输出从文件中删除。global及其成本保留，支持既定signed/global-only诊断；只有主no_numeric_global读出不在最终key加数值G，不能把所有21个控制统称“完全不含global”。两语料统一none，无按视频、语料或GT路由。

launcher第四参数传 `--scope-history "${4:-own}"`，第三参数仍是limit/verify；未提供第四参数时仍R1行为。config和每行extra记录scope_history。verify_full对两处字段相等作断言，旧R1缺省字段解释为own，none输出必须显式匹配none配置；模型、无cache、完整调用和成本原断言保留。调用数仍1+N+S，全局图片会在每个local完整上下文重复处理，实际token数因删除历史减少；global成本不会隐去。

独立CPU输入验证用真实Qwen3.5 processor/template与non_hate_video_8的global20/native局部图片、真实ASR/aligned words，替换模型forward为可控margin的输入记录器（非模型推断）。执行已提交R1 read_video与新默认own：每个query的messages、rendered text、expanded IDs、文件顺序、grids完全一致，正式窗口输出一致。再执行none：global输入保持原样；所有local messages精确等于own删除scope user和stance assistant两条历史，prefix/local问题/files/grids不变，文本中没有scope问题。

将模拟global margin从正翻为负后，none的全部local输入/输出保持不变，记录stance随global改变，说明没有暗中把答案送回local。七query的调用数、输入tokens及图片累计均含global。最初检查器错误用消息数识别global，而none local恰也为三消息；已纠正为scope问题文本识别后独立重跑通过，无作者代码修复或方法变化。

另实际运行verify_full的215条合成fixture：旧无字段own通过，显式none配置/记录通过；单行误写own被拒绝。launcher shell语法通过。证据 `runs/20261213_reader_q35/independent_r2_scope_review/{input_checks,verification_checks}.json`。

只读 scope_diagnosis 的分组摘要与README关联解释相符：HCS mixed scopeNo31例平均delta约−6.7026pp、Yes68例−2.3045pp；HMM No仅4例。它们是按模型判断分组的观察性差异，混杂于视频内容/难度及模型改变，不能证明scope历史导致within损失，也不等于protected-group scope和GT正例定义相同。README明确承认这一边界，以统一结构删除作后续检验，没有把关联包装成因果结论。

未发现此delta的实质bug。实际预训练BF16的global与R1一致、none proof输入绑定及exact replay仍由新的独立GPU witness验证，本CPU模板PASS不能替代。原全门、共同配置与修订预算保持。
