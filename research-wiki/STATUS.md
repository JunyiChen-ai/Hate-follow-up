# 当前研究状态

- **shared_states 继续同模型精确采样，未GT评测**。原blocked长链HMM达到已登记目标(mean .00426/p90 .01260/loglikESS64.40)，HCS未过。collapsed1500两语料仍precision拒绝(mean .01333/.02925)，失败执行成本71.22/28.30s均保留；独立exacttarget与自动门PASS。现按既定long profile实际启动numeric_collapsed_long/<DS>/full，PID以各run的launcher.pid为准，正式结果须统一采样流程，不把两个算法分别挑语料拼表。旧输入/GPU0/原性能门不变，目标active。

- **shared_states 长链HCS仍数值未过，采用同目标后验的采样修复**。15000sweeps/2000draws mean/p90半链差.03184/.08943、loglikESS6.62，无GT评测。等价scaled FB及batch MAP已独立PASS（actual333/200draws误差<=7.11e-15，MAPexact）；精确collapsed whole-video MH每10轮交替的代码与详细平衡作者检查通过，独立窄审中。模型/先验/状态语义/原输入不变；新run_inference会自动守住precision门，旧长链保留且不改活动launcher。目标active、GPU0、paper未改。

- **shared_states 同配置长链已实际启动**。K40/15000sweeps/burn5000/thin5，两主语料CPU PID3896646/3896647，runs/20261213_shared_states/numeric_long/<DS>/full/。独立长链窄delta PASS、四机代码同步；manual数值精度门在canonical评测之前，不把SCORING_DONE当收敛。原模型/先验/输入固定、无新GPU、无新方法GT指标，目标active/paper未改。

- **shared_states K40解除容量限制，采样仍不稳定，继续数值修复**。HMM占用22–25/HCS25–29；半链mean差.01163/.03318、p90 .03144/.10858，未调用评测器/未读GT。准备同K40/先验/seed延长15000sweeps、burn5000、thin5，独立窄参数核查中，不作科学修订或负结果。HMM原Python完整输出后因作者编辑活动launcher导致Bash尾部unbound变量；已如实记wrapper失败、无第二fit，之后不改活动launcher。所有原输出保留，目标active/无新GPU/paper未改。

- **shared_states 首轮触发数值容量门，未评测**。两语料1500sweeps/200draws全部占满K20，按注册门拒绝输出；HCS两半事件概率mean差.02892、p90 .09664，也尚不稳定。保留r1完整fit/draws/log/源码，未读GT/未产metrics，不能评价idea。准备同模型K40弱极限容量重试（非科学修订、非选test最优），全部refit传入同容量，独立窄delta核查中；常数trace的ESS改null。目标active、冻结原8B输入、GPU0、paper未改。

- **shared_states 完整两主语料 CPU 拟合已启动**。独立 Rule4/Rule6 PASS；joint regime 与 successor 全模型实现，枚举最大3.33e-16，no_sharing漏容量门已修复并独立拒绝路径核验。runs/20261213_shared_states/r1/<DS>/full/ 保存日志/PID/源码快照；先检查1500-sweep链、200draws、容量和有限性再调用canonical evaluator，当前尚无性能。原8B输入冻结、无新GPU、原全部门不变，development-selected、目标active。

- **冻结输入后的 shared_states 核心提案进入独立 Rule4 审查**。跨视频复用潜在 V/S 证据状态、学习共同后继结构，统一输出事件后验；无手工 Video Key、无固定时长、新输入/GPU0。与每段独立均值的 segment_posterior 区分，是否构成实质新机制仍待独立裁定。提案 experiments/20261213_shared_states/README.md；只完成无GT输入/几何核查 runs/20261213_shared_states/preflight/inputs.json，未实现方法/出指标。4个已执行归档数不变，development-selected、目标active、paper未改。

- **统一segment_posterior提案被独立rule4 STOP，未实现**。实际检索未证实任务内先例；STOP依据其完整对象仍是原margin的Bayesian信号去噪及尾概率读出，属于纯平滑/后处理，并非预判退化/性能。提案已归档archive/experiments/20261213_segment_posterior，审查docs/reviews/20261213_segment_posterior_proposal.md；不计已执行候选5、不追加该已知控制、不改名。原8B输入继续冻结，下一机制需超出逐视频去噪/键校准，核心联合推断研究继续；当前无新GPU作业，2827只回收未评分，目标active、paper未改。

- **用户明确转向：冻结原8B输入，开展统一核心推断**。Reader/缓存/提示/采样/ASR全部冻结，基准仍final Full；停止新增模型/音频/ASR/帧率/prompt/上下文探索。2827已自然完成03:48/0:0、215记录全回传，HCS取消未提交，不评分、不作双语料或方法结论。下一候选segment_posterior已注册：潜在连续证据片段的共同边界与幅度后验，直接符号后验提供跨视频分数，无VideoKey/固定秒均值；并非偏移消除、视频BF键或边权平滑。已读历史负结果，原输入无GT尺度/复杂度preflight完成，独立rule4实际检索审查进行，尚未实现/出性能。入口experiments/20261213_segment_posterior/README.md；原性能/机制/审查门不变、development-selected、目标active、paper未改。

- **普通local-ASR onebest实际GPU重验PASS，完整HMM2827运行**。2826 17s/0:0，17V/9nativeS/G/stance/prefix/cache exact，7新S重复/实际输入token/原始individualbeam文本独立核验一致，46前向。模型前失败2825完整保留；缺native依赖已补，全333/35553图片解析通过。prefix/newS/verify1.037/.331/2.427s、peak17.096GiB，权威local_asr_onebest/smoke_retry1与独立报告。当前只替普通ASR文本、cachedV/G成本仍计，HMM全量后同配置HCS；尚无新性能结论、不新novelty、development-selected、目标active、paper未改。

- **Q35 R4完整失败，80秒敏感性和无秒数对照全部完成**。主HMM90.078/71.882/76.902、HCS74.112/70.241/66.519%，HCS W较Full−2.268pp；21共同配置无过门。Full−Key AP区间两语料均正，但整体定位门未满足。BMA相对固定HMM W仅+.270/+.592且CI跨0，复杂机制必要性未成立。16–160秒八值均无jointpass，HCS W最高67.061；video_length/sharedq W65.673/64.839也失败，不能靠换80值结案。HCS2824完整回传/67.859GPUmin/输入核验PASS；权威reader_q35/{scored_r4,matched_duration_r4,duration_sensitivity_r4,duration_estimated_r4}，完整区间/成本/反例在README，独立完整审查PASS（valid negative）。源家族revision3/3关闭，无第五prompt；Q35baseline GPU不启动。下一普通ASR onebest实际smoke2825因缺native config在模型加载前失败，依赖已补且333/35553实际图像解析通过，fresh retry独立重验授权；目标active、development-selected、paper未改。

- **80秒问题追加无标签共享q对照首批完成**。固定emission/initial，仅从无标签读数拟合一个对称转移概率，独立审查PASS，非新novelty。native均值942.5/459.0秒，noG W76.837/64.300，HCS较80秒更差；R4HMM均值1441.1秒、90.052/71.648/76.974%，AP较Full+.949pp未达1点。三初始化均收敛，原81对照文件exact，拟合CPU<.3s/语料/零新增GPU。权威reader_q35/duration_estimated_{native,r4}；HCS继续原配置，不据GT改估计规则、不替换80主、development-selected、目标active。

- **用户80秒concern：历史确为development-selected，敏感性首批完成**。til09-22选择stay.9/8s，twolevel§16.1承认对test选择，不是理论常数。预注册16/32/40/64/80/96/128/160秒和video_length，独立代码PASS；native两语料各27/R4HMM27完成，80端点全exact。native noG W范围69.613–77.573/66.099–69.353%，偏好时长方向不同、全部统一配置无共同门；video_length W78.064/65.343，HCS失败。R4HMM40–160秒多项单边可行，不是仅80，但HCS待完整结果。权威reader_q35/duration_sensitivity_{native,r4}，完整三指标/成本/历史路径见README；不挑test最优、原主80未改、目标active、paper未改。

- **同Reader时长强对照核查进行**。独立代码枚举PASS；native两主语料各21 canonical控制、九参考全部exact。R4 HMM21完成、六固定端点exact；noG BMAk2 W77.172、固定80HMM76.902（仅+.270pp），不足以支持复杂时长必要性，配对区间进行。HCS2824原配置继续，尚无joint结论。权威reader_q35/matched_duration_{native,r4}/<DS>/results；无新GPU、development-selected、目标active、paper未改。

- **最新同模型对照门审计与Q35兼容层CPU审查完成**。旧T3AL门不是最新唯一对照；56个现有baseline源固定215/118，区分统一selected与按语料testgrid，Probe-VAD保持用户排除。若R4共同过门，仍须Q35完整CoReVAD/AnyAnomaly/MARS及朴素窗口/text参考；global-only不能替代。显式可选runtime保留原算法/提示/评测，独立实际小型Q35 CPU生成重放/FP32读出/五路径PASS；无pretrainedGPU见证、无正式Q35baseline。权威docs/reviews/20261213_{latest_baseline_gate,q35_baseline_runtime_code}.md；GPU仅在主结果值得推进后，目标active、paper未改。

- **Q35 R4 HateMM完整完成，HCS2824同配置运行**。HMM主90.078/71.882/76.902%，较锁定Full−.149/+1.182/+.005pp，单语料数值条件满足但尚无joint结论。完整215来源核验PASS，G/V/S全部改变、23硬答案翻转，media/calls保持exact；76.841GPUmin/7415调用/peak18.909GiB。HMM21canonical及7组三指标配对/W-only完成，Full−Key AP+3.416[.493,6.484]pp，固定HMM−HSMM W区间跨0。HCS在查看HMM指标前按同配置提交，标准独立等待/回传。权威reader_q35/{r4,scored_r4}/HateMM，目标active、development-selected、paper未改。

- **原8B broad-history 同配置42对照完成，无共同过门**。主fixed80HMM/noG HMM88.954/68.778/77.594、HCS75.327/71.764/68.136；较锁定Full HMM AP−1.921pp，HCS AP+3.167pp，换回广义历史不能同时解决融合。独立333来源审查PASS，历史同8B V/S/G逐值绑定，缓存非fresh完整流水线；10组三指标配对与W-only完成，Full−Key AP两语料CI均跨0，不支持局部AP稳定增益。权威reader_q35/scored_broad8b/<DS>/results/reader，零新增GPU但部署Reader成本保留。Q35 R4完整HMM2823继续，目标active、development-selected、paper未改。

- **Q35 R4广义审核历史实际GPU见证2822 PASS，HateMM2823完整运行**。34s/0:0，全回传；28实际输入proof和28exact重复、strictloading/cacheNone通过，唯一问题改动已独立核验，正式625图/81067tokens、重复另等量、峰18.302GiB。先完整HMM再同配置HCS，主fixedHMM/noG、全部21控制；R4为最后revision3/3，未有性能结论。权威r4_smoke/HateMM与独立报告；R2/R3结果审计PASS但共同whole均0。目标active、development-selected、paper未改。

- **后备普通local-ASR onebest控制已准备，未新GPU/未新ASR指标**。历史Lattice O5缺少该简单对照；旧333records可恢复6580个available文本，投影与Reader/scorer三项独立审查PASS；native42行仅作软件核验，固定6格exact复现。保留原8B V/G及unavailable时nativeS，只普通读取最佳单beam文本，不恢复lattice结构、不新novelty/预算重置；541个原aligned空窗可获得新文本，正确性未证明。源ASR59.95GPUmin仍计部署成本。Q35 R4完整流程优先；权威准备runs/20261213_local_asr_onebest/preflight，README含成本/验收，无论文修改。

- **Q35 R2完整42行、R3历史因子168行均失败；最后修订R4已注册**。R2 HCS75.381/70.864/66.762，完整118核验PASS；R3主Vnone/Sown HMM89.679/70.861/77.983、HCS74.249/68.922/66.217，84共同配置无whole pass，端点42文件/语料exact。R4只把全局及局部历史问题统一换回原广义VIDEO_QUESTION，主仍noG，不是numeric G控制或novelty；同模型同输入、最后revision3/3，待独立代码/GPU见证，预计约2.4GPUh。权威reader_q35/{scored_r2,scored_r3}及README；目标active、development-selected、paper未改。

- **全局问题语义独立控制26行完成，仍未过融合门**。固定80HSMM+broad全局HMM90.701/71.127/76.655，HCS73.656/69.615/67.884；HCS较scope改善，但较同后验noG ROC/AP仍低1.408/1.566pp。HMM AP较锁定Full仅+.428pp，无共同whole增益。历史同8B缓存333前缀长度/ID/时长一致，独立审查PASS，六路/语料原控制exact；不是历史字节证明、不晋级、不追加G重采。权威runs/20261213_global_semantics/r1/<DS>/results。目标active，Q35 R2 HCS2821继续，development-selected、paper未改。

- **原8B已知contrast平滑对照78行完成，无共同过门配置**。主noG HMM89.030/69.412/75.141，HCS75.407/71.462/69.587；固定HMM/signed六格逐位复现。contrast相对固定HMM W -1.941/+1.802pp，相对等平均强度 -0.553/+0.670pp，不能证明边界适配独立必要。配对W及全部10组三指标区间已完成，Full-Key AP HMM区间跨0；独立结果审计PASS。权威runs/20261213_contrast_chain/r1/<DS>/results/original。独立proposal因纯平滑STOP，仅保留已知强对照，独立代码PASS；不计第5方法候选、不晋级。Q35 R2 HCS2821继续，目标active、development-selected、paper不改。

- **Q35 R2 HMM完整，HCS2821同配置运行**。HMM90.415/71.612/74.703，相对R1 W-3.155、锁定Full W-2.194，统一删scope尚不能解决整体门。完整215输入核查通过且G逐值exact、7200局部query累计只减856800tokens，实际76.630min/peak18.906GiB；初次对比工具缺S省略字段解析失败已修并独立窄审，推断没改。权威scored_r2/HateMM/results及r2/HateMM；配对区间进行、继续完整HCS，development-selected、目标active、paper不改。

- **Q35 R2去scope历史实际GPU见证2819 PASS，HateMM 2820 已启动**。35s/0:0，17V/9S/2G+28exact重复，真实28输入proof重建相符、两G及globalproof与R1精确一致；local只删119tokens的scopeQ/A，其余全保持。formal625图/80381tokens、repeat另等量、peak18.300GiB，全回传r2_smoke/HateMM和独立report。原门槛不变、无R2性能结论，完整HMM 2820运行中，之后同配置完整HCS，development-selected，目标active、paper不改。

- **Q35 R1完整42行未过门，注册R2去硬scope历史（revision1/3）**。HMM90.679/72.499/77.858，HCS72.005/69.258/65.105；HCS W差-3.682[-6.928,-.920]，全部21配置无共同pass。Full-Key AP两语料+3.091[.806,5.257]/+2.074[.846,3.469]，融合局部项有证据但整体定位未解决。正式两语料2.470GPUh/输入完整回传，权威reader_q35/scored、paired与README。HCS新scopeNo混合视频W下降更大仅为关联；R2两语料统一去localhistory的自答scopeQ/A，其他输入/常数/对照全不变，先窄审和实际GPU检查。目标active、development-selected、paper不改。

- **Q35 HateMM 完整21评分及配对区间完成，HCS 2818 进行**。主fixedHMM/noG ROC/AP/W90.679/72.499/77.858，锁定Full差+.452/+1.800/+.961pp，三项比较CI均跨0；Full-Key AP+3.091[.806,5.257]。W相对Gaussian+4.355[.610,8.129]、相对HSMM-.100且CI跨0，支持简单耦合而非更复杂duration必要性。权威scored/HateMM/results及paired/HateMM、span_audit/reader_q35_r1；短尾反例408/短视频347已记录README。HCS完整同配置未完，不能整体过门，development-selected、目标active、paper不改。

- **Q35 HateMM 2817 完整完成，HCS 2818 同配置启动**。HMM 215/3768V/3432S，输入集合/边界/缺失模式核验PASS；7415前向、163017图像输入次数、28247067tokens，正式78.711min、peak18.932GiB，Slurm1:18:52/0:0且全部回传。权威runs/20261213_reader_q35/HateMM/results/{verification,completion}.json。HMM21canonical评分进行；HCS全118未据单语料改配置。等待脚本SSH标准输入问题已修监控，GPU无失败。未有新性能结论、development-selected，目标active、paper不改。

- **Qwen3.5完整前向实际GPU见证2816 PASS，HateMM 2817 正在运行**。17V/9S/2G+28精确重放、28真实输入proof独立重建一致，strictloading无缺失/错误，36s/0:0/完整回传；peak18.326GiB。正式GVS14.910s、重复验证另14.533s；按实际7415/6847调用估计约65.8/60.8min，非实测保证且显著高于旧cached8B。权威full_forward_smoke/HateMM与独立report，当前仅full_read.py，无cache优化。HateMM 2817 已在同server完整运行，随后原配置完整跑HCS118、不据单语料改配置；无新模型性能结论，原目标active、paper不改。

- **Qwen3.5缓存实际等价门失败，改为完整前向并审查**。序列化修复独立PASS后2815 strictloading四字段均空，但HMM首视频第二V窗cached/full差.137575>.1，未放宽阈值/未产性能。新full_read.py彻底禁用cache且global也fullforward，每query重置rope/use_cache=False，保留同语义输入；完整重复读数/实际token与图像proof/calls全记。小随机actualclass CPU真实输入跨query重放PASS，独立delta进行；下一freshGPU测完整前向正确性及更高代价再full。原失败报告/费用保留、原goal与paper不变。

- **Qwen3.5实际GPU见证2812执行失败，模型未加载**。独立code/CPU通过后，实际Slurm在CUDA初始化失败1s/1:0；显卡空闲查询正常不能代替CUDA可用性。失败报告docs/reviews/20261213_reader_q35_gpu_witness.md和slurm_2812.out已回传，本次无17窗验证/指标。已有最小CUDA诊断2813在Slurm内提交，输出新reader目录；不改系统/权重/方法、不算科学revision。目标active，paper不改。

- **2026-12-13 waveform R4完整528行失败，家族关闭revision3/3**。主NRN_k2 positive_native HMM89.793/71.001/77.196、HCS74.488/70.943/69.323；全部无whole过门，去audio W+.105/+.660且CI跨0。NRR_k2 W77.874/69.929的近门槛结果不追加修订。权威runs/20261213_waveform_only/scored_r4/<DS>/results及完整summary/README。下一单Reader Qwen3.5-9B受控替换已注册并下载官方权重；同原图/ASR/问题、无模型混合，非新novelty，先独立实际GPU见证再full。估计18GB/两语料1–3GPUh尚未测，全部原验收门及同模型baseline要求不变。目标active、development-selected、paper不改。

- **2026-12-13 waveform R3完整108行失败，最后R4因子诊断启动（revision3/3）**。R3主HMM89.231/67.691/75.709、HCS74.753/70.112/70.171，无共同过门；去audioW增益CI均跨0，raw/noaudio准确复现历史两通道。实际GT事后反例显示raw↔rank同语料也有双向变化，登记每通道R/N全因子+去A全部264行/语料，NRN_k2/positive_native主配置。独立delta PASS确保RRR/RRX复现R3、NNN/NNX复现R1；日志runs/20261213_waveform_only/scored_r4/<DS>/run.log。无新GPU，不加第五轮同家族救援；目标active、development-selected、paper不改。

- **2026-12-13 waveform原始LLR R3完整CPU启动**。独立窄审PASS docs/reviews/20261213_waveform_native_likelihood_code.md，原LLR系数1/缺S0/k1k2枚举/54输出与真实去音频控制通过。R3两语料各54canonical行，主separate_k1/consistent_raw_OR，全部常数先注册；只作简单观测模型诊断，不新增novelty归档。日志runs/20261213_waveform_only/scored_r3/<DS>/run.log，revision2/3；目标active、development-selected、paper不改。

- **2026-12-13 视觉密度/相位R1完整120行结束，无共同过门**。主denseHMM/noG HMM89.169/69.474/76.147，HCS75.227/71.396/68.141；dense−native W−.935[−1.857,−.110]/+.356[−.552,1.160]，dense−phase−.422/−.112且区间均跨0。两语料native读数全exact，HCS2811 28:45DONE/完整回传；无密度特异增益，后续保留native输入、不按语料选相位。权威runs/20261213_visual_coverage/scored/<DS>/results及summary.json，成本/全部CI在README；不是novelty归档。原始LLR三模态简化诊断已注册并独立窄审中，目标active、development-selected、paper不改。

- **2026-12-13 自主候选4 vocal_clock归档（本轮第4项，revision0/3）**。完整160canonical行主配置HMM80.382/56.327/71.326、HCS72.703/65.406/62.793，无主配置≥1pp增益。对matched固定HSMM W−1.457[−2.624,−.345]/−1.049[−1.890,−.221]；去可用性反而恢复W5.757/4.992pp。声学存在偏好不能充当语义适用性硬约束，不保留clock或gate创新。权威runs/20261213_vocal_clock/r1/<DS>/results/full/activity_key/metrics.json，全部控制/区间/反例及成本在archive/experiments/20261213_vocal_clock/README.md；独立审查PASS不替代效果。视觉R1 HCS2811接近完成，继续新机制/简化诊断，目标active、development-selected、paper不改。

- **2026-12-13 vocal_clock R1完整两语料CPU启动**。独立Rule6 PASS docs/reviews/20261213_vocal_clock_code.md，非齐次枚举/actual音频支持/原型尺度/80输出及canonical路由通过。固定输入nativeQwen+waveform-only ImageBind可用性，原门/常数不变；两主语料各80输出、日志runs/20261213_vocal_clock/r1/<DS>/run.log。尚无真实性能结论，no_clock与weightedHMM数学等价，不能视为不同创新。development-selected，目标active、paper不改。

- **2026-12-13 vocal_clock候选4代码审查准备，视觉R1继续**。独立proposal PASS（仅完整声学时间机制窄范围）；333完整waveform-only ImageBind缓存/实际WAV支持核查，四固定文本原型CPU6.549s完成。非齐次链枚举/固定和零clock恒等/可用性边界检查PASS，尚未candidate指标；80控制输出/语料已冻结。视觉HMM60行完成，denseHMM/noG W76.147，相对native−.935pp、配对CI[−1.857,−.110]；HCS同配置2811进行，不能单语料结案。目标active、development-selected，paper不改。

- **2026-12-13 HateMM完整三臂2810 DONE，HCS2811启动**。30:34/0:0，完整回传后215视频nativeG/V/S全部逐值复现旧cache（maxdiff0），三臂G/S/边界exact；dense3736/3768、phase3764/3768个V变化。collection1821.576s/14736localcalls，peak17.824GiB；分项prefix90.987/nativeV446.890/denseV731.684/phaseV430.126/S118.225s，均为collection内成本。HMM60评分进行；HCS同配置完整118提交2811，不随单语料选择改动。目标active、development-selected，paper不改。

- **2026-12-13 视觉1fps完整333源两端全图核验完成**。总57635densePNG/28895native重合像素pair全exact；HCS118本机验证194.115s，源解码1085.496s，origin兼容修复通过独立审查并保留失败成本。全部数据已传server且HCS完整验证也DONE；HateMM2810已运行至146/215，HCS待其结束后独立完整提交，不chain job。没有新性能结论，development-selected，paper不改。

- **2026-12-13 尾窗秒数加权控制12行负结果**。旧输入/固定后验W全exact不变，fixedHMM AP signed/noGlobal HMM+.051/+.032pp、HCS−.123/−.131pp，key-only AP两语料下降；不并入三路GPU R1、不调权重。来源runs/20261213_visual_coverage/tail_control/summary.json及canonical metrics。HCS采集314/333后发现yt_5yZByxbH8cg容器origin−.007与原cache0差异，绝对PTS/count一致；统一native-origin兼容修复独立确认中，完整entries断言仍保留。HMM2810正常运行，目标active、development-selected，paper不改。

- **2026-12-13 CUDA最小诊断2809成功，同配置HateMM2810重试已提交**。同host/env实际CUDA tensor+mem_get_info+device访问通过，2s/0:0；2808失败原因尚未确定，不能声称已定位修复。未改系统策略/模型/方法，retry1_results新目录保留旧failed results；无预测时不计科学revision。下一步监控实际模型推理成功后继续完整语料。

- **2026-12-13 2808执行故障，未产生预测**。Slurm已分配5090且nvidia-smi正常，但torch2.11在加载模型前CUDA driver initialization failed，11s/1:0。完整失败run已回传HateMM/results及slurm_2808.out；不评价方法、不消耗科学revision。准备Slurm最小CUDA访问诊断，禁止reset/改系统策略；原输入/独立2807见证仍保留，后续新输出路径同配置重跑。目标active。

- **2026-12-13 visual coverage HateMM完整三臂2808已提交**。整215/29339densePNG，两端完整metadata解析+14717native重合像素逐值PASS；本机解码1028.377s、验证196.231s（server验证181.085s），预处理成本保留。GPU witness2807/native exact先行、四lab代码同步、server idle/153Gfree后提交，HCS输入继续。不切语料、不改配置；尚无dense性能。新报告工具独立窄审PASS，不能仅以verification.json存在判通过。paper不动、development-selected、目标active。

- **2026-12-13 visual coverage GPU独立见证PASS**。2807/34s，2视频17窗三路G/S/边界一致，nativeG/V/S与旧cache逐值相同，17V+9S回放断言通过；collection10.239s/86localcalls含26replay，peak17.096GiB。全量原PNG采集中，未主指标。reference scoring首次因coverage.py影射numba依赖而在打分前失败，已改名inventory_frames.py并保留失败日志/启动retry，科学路径未改，独立窄修复确认中。paper不动、development-selected、目标active。

- **2026-12-13 visual coverage独立code PASS，实际GPU小样2807启动**。lab-server空闲/159G、四lab同步确认；已有HateVLM=torch2.11+HF5.15与原Reader一致，无环境更改。独立执行实例依README单次提交两视频全窗/三臂/nativeV与S exact replay，尚无性能结论。1fps原PNG完整采集约86/333，后续全部图像解析和native重合像素精确比较。完整与tail分组表明7空窗中5在残窗、2在HCS完整窗；不把采样研究说成修复广泛缺帧。目标active、development-selected，paper不改。

- **2026-12-13 同Reader视觉采样配对研究启动准备**。experiments/20261213_visual_coverage/README.md已登记native偶数秒0.5fps、奇数秒同帧数0.5fps、dense1fps，模型/prefix/S/问题全部相同；只改V实际输入，不claimnovelty。7359窗仅7空窗，不归因为大量缺帧。1fps原PNG/PTS采集进行，完整decoded metadata逐值对照native，代码独立审查进行中，尚无GPU/性能；预计三臂采集30–90GPUmin未测。继续目标、development-selected，paper不改。

- **2026-12-13 waveform binding完整16行完成**。aligned separate_k1−rolled W +8.542/+4.398pp，CI [3.584,13.861]/[0.874,7.955]；−no_audio仅+1.554/+0.476pp，CI均跨0，不能以时间关联代替独立增益。权威 runs/20261213_span_audit/waveform_binding/<DS>/intervals.json；全部三指标在binding/<DS>/results。音频暂不作为创新保留，不调系数，转视觉覆盖输入诊断；目标active，development-selected，paper不改。

- **2026-12-13 waveform-only R2完整36行仍失败，时间绑定诊断启动**。separate_k1/full HMM89.630/71.122/78.637、HCS74.453/71.012/68.261；HCS同后验native_window ROC75.184，高0.731pp，融合门失败，不调全局系数追门。全部16个时序W精确保持R1，记录 runs/20261213_waveform_only/scored_r2/within_preservation.json；权威 scored_r2/<DS>/results/.../metrics.json。独立binding代码审查PASS后启动8臂/语料：固定V/S/key，音频半视频移位、原始audio及零音频常数，检查真实时间对应贡献；日志 runs/20261213_waveform_only/binding/run.log。移位是完整原片段重分配，不声称帧级CDF或相邻关系不变。目标active，development-selected，paper不改。

- **2026-12-13 waveform-only R1完整88行未过门，R2已注册**。真波形333/7359读数全部回传并留 `data/audio_waveform_qwen2/PROVENANCE.md`；原native no-audio六指标精确复现hmm_fixed。主product_k1/raw_three HMM89.988/71.269/77.773、HCS73.381/70.494/67.638；任何注册配置均未同时过整体与fusion门。单次零音频probe+3.906619揭示内容空白也有较大Yes幅度，不用于阈值/offset拟合。R2仅改Integrator：原Qwen局部meanmax/std+有界expit(QwenG)+固定withinrank，A不进视频key、不standardizeG、不调系数；完整8结构与keyonly/no-window对照已注册送审。权威 `runs/20261213_waveform_only/scored_r1/<DS>/results/.../metrics.json`，配置见scoring_plan.md。目标继续，development-selected，paper不改。

- **2026-12-13 waveform-only GPU独立见证PASS，HateMM完整推理已启动**。lab-server Slurm2803成功4视频/8窗，实际peak15.76GiB，loop.962s（非含加载端到端），结果已回传本机；新鲜独立报告 `docs/reviews/20261213_waveform_only_gpu_witness.md`。HateMM完整3768窗现Slurm2804，随后HCS3591窗单独完整任务；无GT评测尚无方法数。新输入严格仅waveform+固定policy，原规则/停止门不变；paper未改，development-selected。

- **2026-12-13 单一Omni R2也失败，开始严格waveform-only输入获取**。R2 HCSW最大66.460，原零点未修复，320行全部保留。新入口 `experiments/20261213_waveform_only/README.md`：Qwen2Audio7B只看波形+固定policy，与Qwen视觉/文字不重叠模型输入；333音轨已覆盖，预训练权重后台staging，独立输入/code审查中，尚未GPU推理。规则5输入研究，不claimnovelty。后续仅Slurm，先seededCUDA/modelsmoke及独立文档执行核验。原停止门不变，development-selected、paper不动。

- **2026-12-13 单一Omni R1完整160行未过门**。全部HCSW低于67.786floor，最高66.867（product_k2）；audio_only/k1/raw_audio_key HMM89.588/72.509/79.316、HCS73.075/69.973/66.797。权威 `runs/20261213_omni_simple/r1/<DS>/results/.../metrics.json`。已注册唯一R2 emitter替代：保留原始Yes/No零点，用原logodds作LLR，同样全部结构/keys，不开温度网格，独立delta确认后运行；当前无晋级、development-selected、paper不动。

- **2026-12-13 单一Omni合规简化诊断启动**。V/S/A/ownG与所有video keys全部换成同一Omni30B缓存；333ID、V/G/time逐值一致，独立输入/代码审查PASS。`experiments/20261213_omni_simple/README.md`，日志 `runs/20261213_omni_simple/r1/run.log`，注册160行含同Omni text-only/audio-only简单控制。历史实际branch时延总和HMM3571.58s/HCS3075.52s（其中audio1121.92/1003.14s），非新端到端benchmark。本次缓存CPU0GPU；原性能/融合门不变，不claim新机制。目标继续active、development-selected，paper不变。

- **2026-12-13 输入合规纠正：混合Qwen/Omni路线STOP晋级**。独立实际代码审查发现Omni音频分支prefix也有20帧/全ASR/自己的stance，非waveform-only；与QwenV/S组合按规则3不能作为合规最终方法。`docs/reviews/20261213_audio_local_input_compliance.md`。此前音频输入、候选3及audio_local全部混合来源结果只作诊断，数学审查PASS不等于合规；R2尺度修正也未闭合融合门。立即转单一Omni的V/S/A/G完整缓存路线，不改规则、不改paper。自主目标仍active，development-selected；新候选归档仍3。

- **2026-12-13 audio_local R1首次过整体性能门，但融合门未过**。product_k1/raw_three_key HMM90.362/72.052/79.394、HCS74.416/70.943/68.200：AP同增1.353/2.346pp、其余容差内；HCSnative_window ROC75.242仍高.826pp，不能晋级。权威 `runs/20261213_audio_local/r1/<DS>/results/product_k1/raw_three_key/metrics.json`，96行全部保留。无标签尺度发现audio std2.86/2.33远小于text13.73/11.71，已注册R2音频尺度与neutral-clipping对照，固定同一product_k1后验，独立delta审查中。整体目标未完成；无noveltyclaim、development-selected、paper不变。

- **2026-12-13 声学证据一致局部读出诊断已启动**。`experiments/20261213_audio_local/README.md`，3观测结构×2固定80秒decoder×8读出×2语料96行，缓存复用0GPU；独立窄代码审查PASS。比对nativekey与包含实际audio观测的局部key，检查global与BMA是否能一起简化；不是新机制claim。日志 `runs/20261213_audio_local/r1/run.log`，目标active、development-selected、论文不动。

- **2026-12-13 evidence geometry 完整60行完成，未找到共同改进**。rank/k1逐帧复现hmm_fixed（最大8.88e-16，六指标完全相同）。raw/k2 HMM90.160/70.779/76.306、HCS72.281/68.755/69.803；centered_std/k1 HMM90.232/70.870/78.012、HCS72.164/68.662/68.496，收益方向不同，禁止拼语料。去global仍改善HCS却损HMM。权威 `runs/20261213_evidence_geometry/r1/<DS>/results/<transform>_k<k>/<readout>/metrics.json`；全表与最差值在README/summary.json，无晋级，不增加novelty归档计数。继续声学证据与一致局部读出诊断，development-selected，paper不改。

- **2026-12-13 evidence geometry 简化诊断已启动**。独立code审查PASS（枚举k1/k2和极端LLR），固定80秒解码比较五种预注册证据变换，两主语料完整60行；无新模型/GPU调用，不主张新机制。入口 `experiments/20261213_evidence_geometry/README.md`，日志 `runs/20261213_evidence_geometry/r1/run.log`。原rank/k1将核对hmm_fixed；结果未出，不晋级。自主目标继续，development-selected，paper不改。

- **2026-12-13 自主候选3归档（本轮第3项，revision0/3）**。CTC支持观测full HMM90.387/71.171/76.588、HCS72.240/68.559/67.884，无>=1pp主指标改善，correct-support不优于shifted-support，绑定假设不成立。权威 `runs/20261213_supported_audio/r1/<DS>/results/support/positive_key/metrics.json`；完整72行及负结果保留，独立proposal/code通过不替代机制有效性。uniform观测HMMW79.650的单语料进展保留但不冒充support机制，HCS67.729仍失败。入口 `archive/experiments/20261213_supported_audio/README.md`。继续简单HMM evidence几何诊断，检查原始Yes/No零点与概率饱和，不包装新novelty。自主目标active，paper/Overleaf不动，development-selected。

- **2026-12-13 自主候选3 CTC支撑观测模型进入代码审查**。`experiments/20261213_supported_audio/README.md`，原始词对齐nonstar时间占比决定文字/音频观测似然的潜有效来源，固定80秒HMM；取消durationBMA，positive-only scope key是非创新读出假设。独立proposal实际检索PASS，仅CTC绑定机制可待验证，一般可靠性fusion已有任务先例。无标签支撑preflight：HMM416零/3128全/224部分，HCS505零/2862全/224部分，确切输入路径已注册。作者64路径枚举/缺文字/时间union/CDFties PASS；尚无candidate3性能数字，独立code review后立即完整两语料。目标未完成，禁改paper/Overleaf，development-selected。

- **2026-12-13 声学观测诊断完成（40行，未解决目标）**。固定80秒、当前Qwen视觉/global不变，Omni音频key_rank HMM90.603/72.383/80.395、HCS72.051/68.677/66.901；同Omni对齐文字W78.494/65.883，听音频点增益+1.901/+1.018pp，但HCS仍低于当前Qwen文字。错窗音频W66.027/55.958；仅补缺文字W77.877/67.830，未共同改善。权威 `runs/20261213_audio_observation/r1/<DS>/results/<source>/<readout>/metrics.json`；native完整精确复现hmm_fixed，独立窄审查PASS。下一候选考虑CTC词时间支撑的观测可靠性（通配token出现74/215、72/118视频），不能按语料选文字/音频。输入变化不claimnovelty，仍需完整性能、融合和机制门；paper不改，development-selected。

- **2026-12-13 声学观测诊断准备完成，独立窄代码审查中**。`experiments/20261213_audio_observation/README.md`；保留当前Qwen视觉/全局，复用333完整Omni音频/同模型对齐文字/错窗音频，仅比较输入来源和固定80秒简单HMM。缓存ID/duration/windows完全一致，旧Omni自己的上下文与当前Qwen不同已明示。不是novelty候选，不因换输入就晋级；独立审查后立即跑。新增GPU0，部署音频模型前缀与窗口调用另计。自主目标继续active。

- **2026-12-13 自主候选2归档（本轮第2项，revision1/3）**。三路联合状态R1有HCS ROC+1.011但W下降；无标签共同协方差R2完整后HMM88.000/64.112/75.869、HCS72.891/68.008/65.722，整体FAIL。`runs/20261213_joint_states/r2/<DS>/results/full/metrics.json`。去J仍改善HCS，去interaction几乎无变化，matched binary更简单且pooled更好，拒绝保留无贡献复杂状态。入口 `archive/experiments/20261213_joint_states/README.md`；完整独立proposal/code/窄修改审查PASS，失败是方法观察，非实现错误。下一步复用旧音频缓存检查新观测机会，输入替换不作为novelty；目标继续active，paper不变，development-selected。

- **2026-12-13 候选2三路互斥证据状态已实现，独立代码审查中**。`experiments/20261213_joint_states/README.md`，V/S/J共同生成normal/visual/speech/redundant/interaction五状态，固定80秒事件持续性，取消时长BMA与rank视频键；额外scope applicability只是全局输入假设不单列创新。独立proposal PASS，333缓存ID/时间窗/global逐值精确，作者枚举PASS。当前J与speech视频内相关.762/.794，联合证据可能仍重复，未据此选常数；尚无候选主指标。复用缓存新增VLM0，但部署多N次joint读数，历史joint standalone总941.94s另记。继续自主迭代，论文不改、development-selected。

- **2026-12-13 自主候选1归档（本轮第1项，revision0/3）**。联合context nuisance+fixed80s链全量HateMM/HCS完成：ROC/AP/W63.999/33.626/66.249、61.596/55.691/68.113，均无任一主指标+1pp，按规则9不做救援修订。`runs/20261213_context_latent/r1/<DS>/results/full/metrics.json`；b0消融和全正/混合/全负诊断表明共享偏移吸收真实持续信号，原始fixedHMM W精确复现，非实现错误。独立proposal/code PASS不等于有效。CPU评分1.33/1.07s，新增GPU0。入口 `archive/experiments/20261213_context_latent/README.md`。继续不同机制，性能与concern目标未完成，未改论文；development-selected。

- **2026-12-13 自主方法迭代启动（用户新授权，持续至性能与机制目标同时满足）**。锁定基准为 `runs/20261213_concerns/final/<DS>/results/full/metrics.json`，不是旧r6示例。候选1 `experiments/20261213_context_latent/README.md` 注册固定80秒链、共享上下文随机效应及全局事件因子的联合推断，拟删除无支撑durationBMA和rank视频键；独立proposal检索审查进行中，未实现或跑候选性能。缓存逐视频误差诊断已完成 `runs/20261213_context_latent/diagnostic/diagnostic.json`，全局与窗口均值符号不一致28/215、24/118。已读旧modality/integrator/grid、slip和M1/M3负结果；全部development-selected，无标签拟合或阈值选择。论文/Overleaf禁改，新增VLM/GPU0。停止门、每候选最多3修订和每5归档汇报已注册；当前目标未完成。

- **2026-12-13 HateSpan concern 首轮核查完成（仅CPU缓存，development-selected；未改论文）**。重建包含N端点的dyadic网格，三语料Full及7消融共24行与旧summary精确匹配（1e-10百分点）；k=1两表冲突来自候选下界1与2，已分别复现。权威 `runs/20261213_concerns/final/<DS>/results/<arm>/metrics.json`。Full ROC/AP/W：HateMM90.227/70.699/76.897、HCS72.186/68.596/68.786、DeHate外部77.872/22.553/67.214。常数视频键W=.5，Full与原始后验W完全相同；Full-Key AP差值95%区间HateMM[-.627,3.793]pp、HCS[.559,3.119]pp，仅HCS支持正向额外AP。Full对固定80秒的W差值两主语料区间均跨零，逐视频适配必要性未证实；HCS对移动均值、中值平滑及MAP同样未证实稳定优势。Direct冲突同时涉及rank、0.5/1fps、规则提示与字幕对齐；关键三行cohort215/118/1151一致，DeHate无标签统计仍用1341缓存。来源、命令、配置差异、bootstrap与未闭合项目见 `research-wiki/20261213_hatespan_concern_audit.md`；区间 `runs/20261213_span_audit/{paired_w,paired_w_retry,paired_pooled}/`。短段描述见 `experiments/20261213_span_audit/README.md`。没有新方法晋级，未改评测器或启动GPU。


截至 **2026-11-08 NZDT**。以下为当前入口；其后的日期记录保留历史，不代表最新运行状态。

- **2026-11-13 label-free baseline 改用最简单的 prompt（用户要求）：朴素 VLM 仍是最强的 label-free 行**。旧的 Qwen3-8B / Qwen2.5-VL-7B 两行用了我们 Reader 的 9 条规则和我们的问句（VLM 行还有阅读说明），属于我们的设计；改成只问一句 `Is this video clip hateful? Answer "Yes" or "No".`（文本行为 `Is this speech hateful?`），无规则、无 system 提示，VLM 行换成 Qwen3-VL-8B（用户指定），每 8 s 窗给 1 fps 帧 + Whisper 字幕；fp32 读 Yes/No。pooled ROC / PR / within（%）：Qwen3-VL-8B 帧 + 字幕 HateMM 81.0/55.3/61.8、HCS 70.6/67.4/61.2、DeHate 69.1/17.7/60.5；Qwen3-8B 文本 78.5/56.4/57.8、55.4/55.6/52.0、63.7/13.5/57.2。已发表行每格最好值 HateMM 73.0/50.2/63.3、HCS 63.6/61.0/57.6、DeHate 60.8/12.4/57.1。9 格里朴素行占 8 格（例外 HateMM within，VideoMind 63.3）；强的原因是模型强且看到画面，不是我们的措辞。若用新 VLM 行替换旧行，当前方法相对 label-free 最好格的优势缩到 HCS +2.7/+1.6/+7.5、DeHate +0.3/−1.3/+5.5（DeHate pooled PR 朴素行 17.7 高于当前方法 16.4）。之后（用户 2026-11-13）给已发表方法换 Qwen3-VL-8B（同模型、同图像尺寸、Whisper 字幕、仇恨定义只写一句；vLLM 生成方法自己的文字，再用 HF fp32 在方法写答案的位置读分数）：MARS（ICASSP 2026，每窗 4 次调用）HateMM 79.0/52.8/60.5、HCS 67.4/63.9/58.7、DeHate 69.1/16.4/60.8，在 9 格中 8 格成为最好的已发表行，但 6 格仍低于朴素 Qwen3-VL-8B 行（DeHate ROC 持平，DeHate within 60.8 略高于 60.5）；EventVAD（换打分模型，保留原分段）HateMM 75.7/50.8/57.5、HCS 65.3/61.3/56.4、DeHate 63.3/13.9/60.8，多数格低于 MARS，9 格中 8 格低于朴素行。换模型后 label-free 最好格：朴素行 6 格，已发表行 3 格（HateMM within VideoMind；DeHate ROC MARS 与朴素行持平；DeHate within 60.8 对 60.5）。LAVAD 未跑，等用户决定。权威 `runs/20261113_lf_baselines/naive/<arm>/<DS>/metrics.json`，对比表 `runs/20261113_lf_baselines/naive/compare.md`；入口 `experiments/20261113_lf_baselines/README.md`（commit 3fcedae 起，MARS 结果 483f785）；MARS / EventVAD 权威 `runs/20261113_lf_baselines/{mars,eventvad}/<DS>/prob/metrics.json`。

- **2026-11-08 两模态怎么合并：替代设计全部不过门，当前方法不变（用户要求，development-selected）**。问题：窗口分支各看一个模态、解码器两条链 OR、视频项取两模态较大值，画面和话要合起来才算仇恨的窗口怎么办；视频项的 max 需要和其它合并方式比。CPU，无新 Reader 调用（联合读数复用读取器消融 A6）。解码器 5 种替代（加联合读数第三条链 OR、carrier、联合标签分段、共享链、只用联合读数）within 都没有在两个主语料上 +.01：加联合读数 −.003 / −.001 / +.014（区间都含 0），其余在 HCS 降 .015–.068。机制检查：两个分支都判负的仇恨窗口，在任何设计下排名都没有比同类非仇恨窗口上升（区间都含 0）；同一视频内联合读数区分这些窗口不比分开读强（.708 / .598 / .607 对 .753 / .577 / .642），联合读数约等于 0.72×语音 + 0.15×画面。视频项 12 种替代（单模态、和、noisy-OR、min、含联合读数的 max、只用联合读数、只用 verdict，以及同日 `20261108_integrator_fusion` 的 mean / 平移 / 标准差 / 封顶）没有一个在任何语料上超过 max 到噪声以外；单模态、min、只用 verdict 在至少一个语料上显著降。结论：max 和 OR 保留；"合起来才算"的窗口用现有 8B 读数无法找回，要解决需要新读法（每窗口多一个专问组合的分支，约 +0.08 s/窗口，未跑，等用户决定）。权威 `runs/20261108_modality_fusion/{main,DeHate}/<arm>/metrics.json`，bootstrap `analysis_{decoder,key}_{main,DeHate}/table.txt`，机制 `diag.txt`；设计、判定规则与 test GT 使用记录 `experiments/20261108_modality_fusion/README.md`。

- **2026-11-08 Integrator 模态最大值诊断（用户询问，development-selected）**：当前 Reader 双模态窗口按 GT 任一帧为正定义窗标签；只用两分支均有读数的窗。GT 负窗在 raw max / raw mean > 0 的比例为 HateMM 37.7% / 21.0%、HateClipSeg 40.2% / 19.3%；GT 正窗为 91.8% / 80.6%、76.0% / 53.3%。0 仅用于窗口诊断，最终排序不设阈值。保留当前 Decoder，只将视频键中的模态 max 改成 mean，pooled ROC / PR / within：HateMM .898890/.692066/.779888 → .893140/.666175/.779888；HCS .732663/.689478/.686612 → .722627/.668069/.686612。用无标签模态中位数平移、进一步统一标准差、或按无标签 95 分位封顶后取 max 均无两主语料一致改善。均为 CPU 缓存分析、无新 Reader 调用，当前方法不变。GT 文件、语料覆盖、DeHate、统计、命令与结果路径见 `experiments/20261108_integrator_fusion/README.md`。

- **2026-11-08 线性时长网格消融（用户请求，development-selected）**：复用当前 Reader 分数，保留 EM、两模态与 raw key；每轴 6 个相同端点，线性等间距 / 等权对照原对数间距 / 长度先验。HateMM 对数→线性（pooled ROC / PR / within）：.898890/.692066/.779888 → .898885/.691851/.776881（within 84 视频）；HateClipSeg .732663/.689478/.686612 → .732721/.689736/.691992（99）；DeHate .693996/.163643/.660332 → .693981/.163648/.656737（222；已有外部验证）。所有点估计差异低于 .005 pooled / .01 within 噪声门；HCS within 的 95% 配对 bootstrap 区间为 [+.0010, +.0100]，虽高于零但点估计未达 .01。三组对数复跑与旧主表逐帧完全相同；线性改变多数视频预测。CPU 单线程，无新 Reader 调用；不自动更换当前方法。权威指标 `runs/20261108_duration_grid/<dataset>/{log,linear}/metrics.json`，汇总和逐视频 bootstrap `runs/20261108_duration_grid/comparison.json` 与 `<dataset>/within_boot/summary.json`；设计、代码审查和 test GT 使用记录见 `experiments/20261108_duration_grid/README.md`。

- **读取器采用"本窗帧 + 对齐词"（2026-10-31，用户决定采用；正式方法 = r6_bma 的前缀、裁定轮、隔离分支与时序层不变，每个窗口分支紧挨问题放本窗 0.5 fps 帧，语音问题里的本窗语句改为按强制对齐的词时间切分）**：代码升入 `src/window_evidence.py`，入口 `experiments/20261031_window_evidence/`（commit ed67b77）。DeHate 首次补跑（sc474397，CPU 抽帧与音频 509 s；Slurm 1292 对齐 + 1341 个视频读取 64.5 分钟，每视频 2.9 秒，r6 的 1.3 秒的约 2.2 倍；r6 原读数逐值复现，差 0.0；Slurm 1291 在 HateMM / HCS 4 个视频上复现两个来源运行的读数，差 0.0）。结果（development-selected，r6_bma 时序层、不校准视频键，pooled ROC / PR / within）：HateMM .8989 / .6921 / .7799（r6 .8955 / .6883 / .7508），HCS .7327 / .6895 / .6866（r6 .7137 / .6666 / .6373），DeHate .6940 / .1636 / .6603（r6 .6994 / .1568 / .6431）；within 三个语料 +.029 / +.049 / +.017，DeHate pooled ROC −.005 在噪声线上。DeHate 上只放帧 +.008、只换对齐词 +.004。权威 `runs/20261031_window_evidence/decoded/<arm>/metrics.json`（DeHate）与 `runs/20261031_window_evidence/decoded_main/adopted_rawkey/metrics.json`（HateMM / HCS）；说明 `experiments/20261031_window_evidence/README.md` §3。按规则 5 这是输入改动，不作 novelty。论文实验表已按新读法重跑并改写（见下一条 2026-11-02）。
- **2026-11-01 逐视频自由格式检测计划（借鉴 PANDA，用户要求试验）：门未过，负结果，采用的读取器不变**。读取模型在整段视频裁定后用自己的话写约 100 词的检测计划，写回共享上下文，窗口仍隔离读取；对照为同语料另一个视频的计划（derangement 种子 0，不用标签）。within（development-selected）：HateMM base .7799 / own .7833 / other .7870，HCS .6866 / .6922 / .6845，均在 .01 噪声线内，别的视频的计划在 HateMM 上反而略高；own 使 HateMM pooled PR −.023。计划把窗口读数整体挪 1–3 nats（视觉降、语音升），仇恨与非仇恨视频挪得一样；非仇恨视频的计划过半仍点名目标群体。与 HVL（固定格式假设）结论一致：计划内容没有被窗口读取用上。权威 `runs/20261101_video_plan/decoded/<arm>/metrics.json`，说明 `experiments/20261101_video_plan/README.md` §5–§6（commit 97545a0、bb287f2；Slurm 1310 lab1、1309 lab-server）。
- **方法流程图（2026-11-01 起）**：`research-wiki/method_framework.html`（发布在 https://claude.ai/artifact/N4siicB3XyiGaxziWGAXeR），画出当前方法从输入到 4 fps 帧分数的数据流；方法每次更新都同步改它。
- **2026-11-02 论文实验表按当前方法全部重跑（用户 2026-11-01 要求第 1–5 项）**：当前方法 = 采用的读取器 + r6_bma 时序层，raw key，不校准。三个实验：(1) CPU 重新解码，解码器 / 整合器消融、平滑、模态单分支、区间 F1、视频项尺度扫描、成本，`experiments/20261101_paper_redecode/`（commit 63950d0），权威 `runs/20261101_paper_redecode/{main,dehate}/<arm>/metrics.json`，汇总 `runs/20261101_paper_redecode/tables.md`；(2) 读取器 6 个消融在三个语料上重读 + 采用读取器计时（HateMM 3.07 s/视频、HCS 4.85 s/视频，lab-server 5090，读数与存档逐值相同），`experiments/20261101_reader_ablation/`（commit 8170698），权威 `runs/20261101_reader_ablation/decoded/<arm>_{main,DeHate}/metrics.json`，表 `runs/20261101_reader_ablation/table.md`；(3) backbone 研究 7 个 MLLM（Qwen3-VL-32B 用户决定不跑：校区 /data 配额）主表 + 附录消融，`experiments/20261101_backbones/`（commit 303eea7），权威 `runs/20261101_backbones/decoded/<tag>/metrics.json` 与 `runs/20261101_backbones/<tag>/merged/<arm>/`，表 `runs/20261101_backbones/table.md`。所有数字 development-selected。主要变化：主表 within .780 / .687 / .660；读取器消融里 ASR 分段最大（−.110 / −.134 / −.081），分支互见 −.057（HateMM），联合问题 −.058（HCS），前缀转录主要影响 pooled（HateMM ROC −.144），stance 轮在噪声内；去掉时间耦合 −.147 / −.062 / −.074；旧论文 fixed-80 s 与 EM 两行符号印反，已改。已改 `paper/overleaf/sections/experiments.tex`（主表行与 Δ、O3、消融表与正文、平滑表加 DeHate 列、Two Orders 去校准重写、模态表与正文〔图像独有比例按新读数重算 11 / 22 / 8 %〕、backbone 表 7 行、成本段）与 `appendix.tex`（去掉校准段、区间公式改为 γ_v P_v(t)、逐 backbone 消融表 7 行）；编译通过。未改：摘要、引言贡献列表、结论仍是旧数字和"8 个 MLLM、2B–32B"。

- **候选 51"强模型检索知识喂给 8B 读取器"（2026-10-26，用户选定方向：借 CHER（EMNLP 2026）让强模型检索知识，喂给轻量读取器，可行再换 4B / 2B；规则 4 PASS、规则 6 修 B1 / B2 后 PASS；归档第 41 项，方法未变）**：qwen3-vl-plus（阿里云 DashScope，sc474399）看 20 帧 + 转录列线索、查 Wikipedia、写带时间的笔记、给整段判断；8B 读取器在前缀和对应窗口问题前读笔记 / 判断。每语料 40 个 test 视频（DeHate 可评 34），9 组 GPU 读（sc474397 Slurm 892，32 分钟，0 错误）+ 2 组 CPU 组。API 500 次调用约 ¥6.35；内容审核拒绝 11 个视频（HCS 7、DeHate 4）。结果（development-selected，子集 pooled ROC / PR / within）：base HateMM .908 / .656 / .658、HCS .692 / .644 / .667、DeHate .790 / .144 / .587；加笔记 K .805 / .542 / .658、.655 / .624 / .643、.716 / .073 / .703；用别的视频的笔记（Kother）HateMM 反而最高 .915 / .672 / .712。G0、G1、G2 全部不过，不扩到全集。原因：强模型自己的视频级判断不比 8B 准（视频 AUC .837 / .516 / .752 对 8B .912 / .694 / .756），它的误报大多和 8B 相同（HateMM 10 个里 8 个、HCS 3 / 3、DeHate 12 个里 9 个），看了笔记几乎不改答案（约 120 个视频里变 1 个），AUC 变低只来自信心变化；前缀笔记抬高非仇恨视频的窗读数（HateMM 平均 +2.85），笔记里解释了仇恨团体或侮辱词的非仇恨视频抬得最多（+5.2 对 +1.0）；窗口层面，笔记内容不比同位置的占位符"(note withheld)"更有用。来源 `runs/20261026_knowledge_verdict/analysis/summary.json`；入口 `archive/experiments/20261026_knowledge_verdict/README.md` §6–§7；审查 `docs/reviews/20261026_knowledge_verdict_{novelty,code}.md`；方向表加一行。
- **规则 11 小结（第 37–41 项归档后，2026-10-26）**：五个候选：M3 三个（47 整段前缀上读份额、48 立场份额、49 互不可见的逐段存在判断），M1 两个（50 只看本窗 + 裁定轮、51 强模型检索知识）。没有一个让 HateMM 和 HCS 同时涨分。M3 的读数只反映"有没有"，不反映"占多少"；裁定轮只传通用的 Yes / No 状态；外部知识和强模型判断都没有比 8B 自己的判断更准，笔记会抬高谈及仇恨话题的非仇恨视频的分数。最好的单项仍是本窗证据绑定（重新给本窗帧 + 对齐词，within +.028 / +.042），它是输入改动，采用与否由用户定。下一步需要用户决定方向。
- **M1 / M3 novelty 小组（2026-10-25，用户要求 M1 或 M3 至少再有一个可以 claim 的机制；候选 50，sc474397 Slurm 890；归档第 40 项，方法未变）**：三轮、10 名成员。记录在 `docs/reviews/20261025_m1m3_team/`（过往实验整理 `history.md`：全部 M1 / M3 尝试、已关闭方向、缓存清单；文献约 95 篇 `lit_m1.md`、`lit_m3.md`；三名设计者 `design_{m1,m3,story}.md`；两名反方审查 `review_{m1,m3}.md`），CPU 检查脚本与输出在 `runs/20261025_m1m3_team/`。数字均 development-selected，对照为当前方法（不校准的键）。
  - M3：三个方案全部放弃（前缀 / 后缀裁定定范围、相反立场再读、视频级作为 M2 的上层节点），另有 11 个想法被 CPU 数字否定。现有读数上没有任何 M3 做法让 HateMM 涨分。乘积组合 P(V|K)·P(h|V=1) 的 PR 涨分只来自已去掉的校准，不校准时 HateMM −.027 / −.048。
  - M1"本窗证据绑定"：涨分是窗特定的。把读数变化在同一视频内换窗打乱（30 个种子），重新给本窗帧仍高 HateMM +.019 [+.002, +.039]、HCS +.020 [+.003, +.039]；本窗帧 + 对齐词合起来对 r6 within +.028 [−.000, +.058] / +.042 [+.014, +.073]，对换窗打乱 +.032 / +.045（区间在 0 以上）。它是输入改动（规则 5），重新给帧有 Prompt Repetition、RE2、TVC、ReKV 先例，不能作 novelty；是否采用由用户定。DeHate 还没有这组读数。
  - 候选 50（每个窗口分支只看本窗加裁定轮，掩码形式 A1；规则 4 PASS、规则 6 PASS）：第 0 步（每语料 20 视频、不读 GT、234 s）STOP。换成同号的别的视频的裁定状态，窗内变化的相关 .949 / .956 / .957（门 ≤ .9）：裁定轮传给局部读数的只是"模型答了 Yes / No"这个通用状态。隐藏状态迁移形式按停止规则不跑。`archive/experiments/20261025_m1_act_state/README.md` §12；审查 `docs/reviews/20261025_m1_act_state_{novelty,code}.md`。
  - 现有 M1 写法的风险：Superposition Prompting（ICML 2024）、Parallel Context Windows（ACL 2023）已是"共享前缀 + 隔离分支"的方法先例；paradigm_framing 的单窗读消融行（−.021 / −.071）混了分支类型与带上下文的帧；HCS 上整段上下文的作用是每视频平移。
  - 结论：在 Qwen3-VL-8B、现有输入与 HCS 协议 GT 下，M1 读法与 M3 都没有剩下的有依据候选。

- **M3 研究小组（2026-10-25，用户要求提升 M3 视频键的 novelty、可能的话提升性能；候选 47–49，sc474397 Slurm 880–885，全部归档为第 37–39 项，方法未变）**：三个候选都在 `experiments/20261025_m3_coverage/`（README §1–§13），三份规则 4 审查 PASS（`docs/reviews/20261025_m3_{coverage,stance_share,segment_presence}_novelty.md`）。47：在整段前缀上用六选项问"违规内容占视频多少"，读选项分布的期望或比例优势潜变量。P3 不过：读数与 z_video 的 Spearman .965 / .904（E[c]）、.973 / .958（η）；裁定为 Yes 的视频 142 / 146、108 / 108 以 p > .99 答"超过四分之三"。48：先接立场轮再问份额。P1 不过：与 GT 份额 ρ .195 / .252，窗均值 .416 / .533；pooled HateMM −.011 / −.038、HCS −.035 / −.048。49：视频等分 4 段，每段只用本段的 5 帧与本段转录，问整段裁定原题，用四段的存在判断估份额替换窗均值。P1 不过（.278 / .419），pooled HateMM −.010 / −.048、HCS −.011 / −.017；只算仇恨类的 HCS 诊断 +.018 / +.019，DeHate PR +.015。另在 CPU 上探索了 39 个键 / 组合形式（两部分帧分、秩项宽度、每视频比例 MLE、段模型 Bayes factor，README §13），没有一个同时过 G1 与 G2 而又不靠 HCS 的 GT 定义。结论：整段上下文上的新读数塌回裁定，去掉上下文的读数丢掉份额信息，所有新量控制窗均值后的偏相关 ≤ 0；在现有读数与协议下，M3 没有有依据的下一个候选（独立策略评估同结论）。按"仇恨"定义改进视频层（DVD 的目标群体问题、49 的逐段读数）在 HCS 的协议 GT 上掉分、在只算仇恨类的 GT 与 DeHate 上涨分。数字均 development-selected。

- **候选 46"读窗前去掉话题方向"（2026-10-17，自主迭代第 2 个候选；规则 4 PASS、规则 6 PASS；sc474397 Slurm 491 方向 70 s、Slurm 493 读窗 28 分钟；归档第 36 项，方法未变）**：用合成句子库（16 个受保护群体词对 16 个非受保护群体词、16 条非攻击载体句、无数据集文本）在残差流 37 个位置各取一个"提到受保护群体"的均值差方向，读语音分支时在分支前向的全部位置把它投掉，前缀缓存、画面读数、视频键不动。方向成立（留出句逐层 AUC .938–.998，换一半群体词 .895–.983）。预检（development-selected，窗级 within）：r6 语音读数 .726 / .606；去话题 .712 / .607；5 组打乱标签且与话题正交的对照方向均值 .729 / .605；高斯随机 .723 / .607；与 r6 读数 Spearman .98 / .98，合并窗级 AUC 不变。读数整体下移 1–1.7 logit、提到群体词的窗下移更多、5–8% 变号，但正负窗一起下移，视频内顺序不动：这个读取器的窗判断不依赖分支里的线性话题特征，相关来自上下文。固定 r6_bma 解码只作记录：去话题 0.8970/0.6939/0.7464、0.7166/0.6710/0.6328（r6_bma 0.8971/0.6942/0.7508、0.7168/0.6711/0.6373；六项在噪声内）。概念方向消除这一族对本读取器关闭。来源 `runs/20261017_m1_topic_removal/{directions,main_precheck,main_decoded,main_report}/`；入口 `archive/experiments/20261017_m1_topic_removal/README.md` §5；审查 `docs/reviews/20261017_m1_topic_removal_{novelty,code}.md`；方向表加一行。
- **规则 11 小结（第 32–36 项归档后，2026-10-17）**：五个候选都是改"冻结读取器怎么读一个窗"：按模型引用选帧读数（41）、两窗并排比较（42）、按说话人绑定（44，预检）、生成侧行为（45：复述损失、最小改写量）、去掉话题方向（46）。没有一个在两语料的视频内排序上超过 r6 的逐窗判断读数 .01；选窗规则与随机同级，比较不如逐点，说话人身份上限只 +.036，复述无阻力、改写放过最露骨的仇恨，去话题后顺序不动。期间唯一稳定的涨点仍是输入组织（本窗帧 + 对齐词：r6 输入上 within +.029 / +.049，`runs/20261014_m1_audio_bound/vl_aligned_decoded/vl_text_aligned/metrics.json`）。到此为止，读取器一侧无标签可改的做法（问法、读法、深度对比、注意力/KV、加减方向、比较、选窗、生成行为、概念消除）都已试过并归档，没有剩下有依据的候选。下一步需要用户裁定：接受输入组织为 M1 贡献并在新基线上继续；或放开 M2/M3 的改动幅度；或放开训练 / 单模型等约束。
- **候选 45"生成侧读数"（2026-10-17，用户指示进入自主迭代后的第一个候选；规则 4 新颖性 PASS、规则 6 代码审查修一处后 PASS；sc474397 Slurm 488，完整 333，49 分钟；归档第 35 项，方法未变）**：不问模型"这窗违规吗"，而是让它产出本窗原话并读产出时的行为：A 以说话人身份逐字复述、teacher forcing 读每个 token 的损失（复述阻力）；B 最小合规改写、数原话里被删换的词占比。前缀、立场缓存、窗文本与 r6 相同（回放 r6 语音读数逐值相同）。预检（development-selected，within 可计视频 84 / 99 上的窗级 within）：r6 语音判断读数 .726 / .606；A .541 / .504；B .585 / .518；不用模型的脏话词表 .618 / .541、窗词数 .626 / .504；两条读法两语料都低于判断读数和词表（声明的 G2、G3 不过）。原因：模型对脏话和攻击句照抄不误（损失 0，非零损失只来自双空格、截断标点、芬兰语、重复串）；改写只软化粗口和政治敏感词，最露骨的仇恨窗（"Being black is a sin…"、"I hate Jews… lynch…"）原样返回。固定 r6_bma 解码只作记录：A 0.8951/0.6901/0.7102、0.7141/0.6685/0.5853，B 0.8959/0.6902/0.7059、0.7141/0.6696/0.5742（r6_bma 0.8971/0.6942/0.7508、0.7168/0.6711/0.6373；within −.04 至 −.06，pooled 在噪声内，视频键未变）。生成侧行为这一族对本读取器关闭。来源 `runs/20261017_m1_generation_side/{main_precheck,main_decoded,main_report}/`；入口 `archive/experiments/20261017_m1_generation_side/README.md` §5；审查 `docs/reviews/20261017_m1_generation_side_{novelty,code}.md`；方向表加一行。下一个候选：推理时去掉无标签"话题"方向再读 Yes/No（声明中）。
- **候选 44"按说话人读窗"（2026-10-14，用户同意后只做预检；归档第 34 项，方法未实现）**：机制假设是立场属于说话人而非视频，每窗语音分支对着本窗说话人的证据读、语音链沿说话人轮次串联；说话人级证据由读数在模型外汇总，不问模型"是否认同"（该问句已三次证伪：DVD E、TAD 五选一、GLR）。预检先声明门再跑：pyannote 3.1 分割 333/333 成功（sc474397 Slurm 413，GPU 5.5 分钟；产物 `data/speaker_turns/`，保留为可复用输入）。结果（development-selected，within 可计视频 84 / 99）：多说话人视频比例 HateMM .286（门 .30）/ HCS .515；多说话人子集上说话人身份的 GT 上限 − r6_bma HateMM +.036（门 .05；标签打乱 .670）/ HCS +.077（打乱 .677）；语音假高分窗口来自其他说话人的比例不高于全部负窗（.26 对 .30，.39 对 .41）；读数按说话人取均值 HateMM +.016、HCS −.063。HateMM 七成可计视频只有 0–1 个有效说话人，两项门都差 .014；机制的误差故事（反驳 / 转述造成假高分）不成立。预检代码审查 PASS（`docs/reviews/20261014_m1_speaker_bound_precheck_code.md`，审查者独立重现数字）。按声明不实现，正式方法仍为 r6_bma。来源 `runs/20261014_m1_speaker_bound/precheck/{summary.json,table.txt,per_video.json}`；入口 `archive/experiments/20261014_m1_speaker_bound/README.md` §5；方向表 `research-wiki/DIRECTIONS.md` 新增一行。
- **候选 43"音频绑定的语音证据"（2026-10-14，用户同意后按声明跑完；读取器 Qwen3-Omni-30B-A3B thinker，uoa-campus2 两张 A100 80G，Slurm 24812 HateMM / 24813 HateClipSeg，完整 333，每语料约 2 小时；规则 4 新颖性 PASS、规则 6 代码审查 1 个阻断项已修；对照 uoa-lab1 Slurm 411）**：每个 8 秒窗口让读取器直接听本窗音频（紧挨问题，前缀与 r6 相同），代替按比例切的转录；对照臂：打乱音频、邻窗音频、强制对齐词切片、比例切片、r6 原输入换读取器。固定 r6_bma 解码、唯一评测器。结果（development-selected）：audio 臂 HMM .9043/.7125/.8107、HCS .6919/.6622/.6693；对 r6_bma within +.060/+.032，但 HCS pooled ROC −.025、PR −.009 超噪声下限，**性能门不过**。绑定对照过：打乱音频 within 掉 .152/.088（音频是按本窗读的，不是背景）；"听到对齐文本之外的信息"只在 HateMM 成立（within +.022；窗口级语音读 AUC .787 对对齐文本 .687；无转录窗口上音频读 AUC .848 对视觉回退 .633，正是诊断里沉底的那类窗口），HCS 上音频与对齐文本持平。HCS 的 pooled 损失归因于读取器本身：同一输入下 Omni 比 Qwen3-VL-8B 差 .049/.027/.023（换判决诊断：把 r6 读数配 Omni 判决掉到 .640，把 audio 臂配 Qwen3-VL 判决仍 .696）。**2026-10-31 更正**：这一条的解码都用了 10-07 已去掉的校准键；按当前不校准的键重解码（`runs/20261014_m1_audio_bound/rawkey_decoded/<arm>/metrics.json`），r6 读数配 Omni 判决 HCS .7258 / .6842，比 r6 高，判决不是掉分原因（两读取器判决的视频级 AUC .795 / .794）；audio 臂对 r6 为 HCS −.019 / −.001 / +.032、HMM +.009 / +.026 / +.060，HCS ROC 仍不过门。掉分来自 Omni 的窗读数：HCS 118 个 test 视频 103 个是仇恨视频，pooled ROC 主要看仇恨视频之间按仇恨占比的排序，窗均值与占比的 Spearman Qwen3-VL .533、Omni .337，画面读数差得最多（.457 对 .288）；README §12。后续对照（对齐词切片放回 Qwen3-VL 读取器，视觉读数沿用存档）：r6 + 对齐切片 HMM .8991/.6949/.7677、HCS .7150/.6794/.6664（对 r6_bma within +.017/+.029，pooled 在噪声内）；本窗帧 + 对齐切片 HMM .9005/.6973/.7799、HCS .7351/.6942/.6866（对 adjacent_local within +.011/+.023，pooled 在噪声内；对 r6_bma 六项无下降、within +.029/+.049，满足第 8 条晋级门的形式条件，但它是 r6 输入的改动而非新机制，HMM 那步 +.011 在噪声下限上）。缓存分支与整段前向差 .1–.4 log-odds，经两种数值底线对照确认是 bf16 混合专家的数值噪声而非错误。去向：候选 43 本体（Omni 读取器）不晋级、不归档，按第 9 条"有提升则修改继续"；对齐词切片是读取器无关的输入改进，与本窗帧一样等用户裁定是否采纳；HateMM 上的听音增益为开放线索。来源 `runs/20261014_m1_audio_bound/{main_analysis/table.txt,main_analysis/summary.json,main_decoded/<arm>/metrics.json,vl_aligned_decoded/<arm>/metrics.json,main_analysis/error_analysis.txt,verify_cache/summary.json}`；入口 `experiments/20261014_m1_audio_bound/README.md` §11；审查 `docs/reviews/20261014_m1_audio_bound_{novelty,code}.md`。
- **视频内误差诊断（2026-10-14，用户指示在提新读法前先诊断；sc474397 纯 CPU，读 test 标签，规则 10）**：对当前视频内最好的配置（r6 读数 + 本窗 0.5 fps 帧紧挨问题，`adjacent_local`）、r6 与 E 做视频内误差分解，另用固定 r6 解码器对 r6 与加帧读数各解三种变体（只语音链、只视觉链、独立格）。主要发现（HateMM / HateClipSeg）：(1) 加帧的涨点在两语料性质不同：HateClipSeg 是逐窗视觉读数真的变好（窗口级视觉 AUC +.039，原始读数 within +.022，独立格解码 +.027）；HateMM 则相反，视觉窗口 AUC .644 → .591、原始读数 within .680 → .655、只视觉链 .677 → .661、独立格 −.010，+.018 只在有时序链时出现，集中在语音排序差的 25 个视频（+.054），在语音排序好的 25 个视频反而 −.022。(2) 视频内排序 HateMM 主要靠语音（窗口 AUC .71 对视觉 .59–.64）；去掉前缀转录的纯视觉读数更差（.543 / .522），"独立视觉通道"不是方向。(3) 排错的配对里，负窗口的读数来自语音的比例 .71 / .54，明显高于基线 .51 / .43；43% / 47% 的排错配对两个通道都不对，无标注选通道救不了。(4) 无语音窗口占 7% / 12%，HateMM 上无语音的正窗口沉底（视频内名次 .72，有语音的正窗口 .42），占排错配对 22%。(5) 边界文本溢出：Whisper 片段均值 11–16 秒，18–20% 超过 8 秒；紧邻正窗口且有跨界片段的干净负窗口排错率 .346 / .402，非相邻 .188 / .290，占排错配对 25% / 31%；按词级时间戳重切上限约消掉 10% 排错配对（窗口级 AUC 约 +.02）。(6) HateMM 误差集中（最差 10% 视频占 30% 亏损，39% 视频 > .9），HateClipSeg 分散（中位 .67，66/99 视频 ≥ 3 段）；难点都在稀疏、碎片化的仇恨（HateMM 占比 < .5 的 32 个视频 .71，HateClipSeg ≥ 3 段的 66 个 .64）。(7) HateMM 44% 的可评视频仇恨占比 ≥ .75、94% 的负帧在首尾 10%，"越靠中间越高"的位置曲线在这些视频 within .961（方法 .834），全体 .713（方法 .769）；解码器在 HateMM 的 +.114 几乎全来自这一组（+.257），其余 47 个视频 ±.02；3 个判为 No 的视频被解码器反转（原始 .88 → .52，读数全在地板时时序先验决定顺序）。结论：剩余误差主要不是读数合成或读法问题，而是逐窗读数本身缺信息（与 9-27、9-28 结论一致）；"若干远距离窗口选最严重"不被支持；可量化的两个具体误差源（文本溢出、无语音正窗口）上限有限。未改任何方法。权威 `runs/20261014_within_diagnosis/{table.txt,summary.json,extra.txt,extra.json,decoded/<tag>/metrics.json}`，说明 `experiments/20261014_within_diagnosis/README.md`。正式方法仍为 r6_bma；DeHate 未跑。
- **候选 42"两窗帧并排的比较式读取"（2026-10-13，用户指示把帧 trick 做成机制；HateMM sc474397 / Slurm 407、HateClipSeg sc474399 / Slurm 408，完整 333，每语料比较 48 分钟）**：每个视频把窗口随机排成环，相邻距离 1、2 的窗口两两比较（2N 条边，每条正反各问一次），问题前并排放两窗各自的 0.5 fps 帧，模型答 A/B/C，读 log-odds 做反对称化，图最小二乘解出每窗相对值 u；主合成 `cmp_order`（视频内排序只用 u，水平用逐点读数 l 的均值），次合成 `cmp_sum`（l + u）；对照为同样帧的逐点读数 `full_l`（= adjacent_local）与六个边值置换对照。核对 PASS（原生读数与 r6、与 placement 记录逐值相同；`full_l` 解码与 adjacent_local 完全一致）。结果 within 相对 r6：`cmp_order` +.0083 / +.0231，`cmp_sum` +.0199 / +.0196；相对 `full_l`：−.0099 / −.0033 与 +.0017 / −.0068，机制门都不过；`cmp_sum` 过规则 8 性能门但只是帧输入改动的功劳。诊断：比较本身不稳定（正反顺序一致率 .60 / .67，答 C 占 .49 / .31）；相邻窗口比较在随机水平（一致率 .42 / .51，正确率 .48 / .42），只有相距 > 5 窗的比较可靠；HateClipSeg 上最一致的边也只与逐点读数持平（.582 对 .580），所以比较侧的修订不可能在两语料过门；配对比较族（PWC 时间戳版 + 本次展示帧版）关闭，按规则 9 归档为第 33 项，三次修订未用。权威 `runs/20261013_m1_pairwise_evidence/analysis/summary.json`、`error_analysis/summary.json`；目录已移至 `archive/experiments/20261013_m1_pairwise_evidence/`；审查记录 `docs/reviews/20261013_m1_pairwise_evidence_{novelty,code}.md`。
- **候选 41 修订 1"先原生读、再由模型回答决定是否补帧"（2026-10-11，用户澄清原意后按声明跑完；sc474397 / Slurm 373，完整 333，44.5 分钟）**：每窗先按 r6 原样读，再追问两句（A：20 帧里哪些落在本窗时间段；B：你的回答依据哪一帧），答错 / 没引用窗内帧的窗口才取已存的补帧读数（紧挨 20 帧 a、紧挨 0.5 fps 帧 l、E），其余保留原生分数；离线评测，六个同规模随机对照。核对 PASS（原生读数与 r6 逐值相同）。探针 A 在有帧的窗口只答对 36% / 44%（证实模型按时间戳找本窗帧确实找不好），规则 A 标记 56% / 56% 的窗口；探针 B 引用窗内帧 20% / 19%，规则 B 标记 80% / 81%，基本跟着原生回答的正负走。六个选窗没有一个过门：主选窗（A，a）within +.0122 / +.0083，比全量 −.0102 / −.0045，比六个随机里最好的 −.0058 / −.0084；其余五个也都在随机范围内或之下。误差分析：被标记与未标记窗口的"补帧读数朝正确方向"比例几乎相同（.54 对 .50、.56 对 .54；只看含正负帧的视频 .55 对 .53、.55 对 .55），规则 B 甚至反向（.52 对 .59、.52 对 .64）；事后把 B 反过来用（只在模型引用了窗内帧处补帧，20–29% 的窗口）within +.006 / +.002（a）、+.014 / +.008（l），仍没超过随机 .01。结论：模型关于"本窗帧在哪 / 依据哪一帧"的回答不含窗口级信息，与主运行的引用探针、读前规则、读数一致性规则一致；剩余两次修订不花（没有有证据的问法），候选 41 按规则 9 归档为第 32 项，目录移至 `archive/experiments/20261010_m1_grounded_adjacent/`。权威 `runs/20261010_m1_grounded_adjacent/probe_selection_decoded/<name>/metrics.json`，表与门 `probe_analysis/summary.json`，诊断 `probe_analysis/diagnostics.json`，事后 `probe_posthoc/summary.json`；审查 `docs/reviews/20261011_m1_grounded_adjacent_r1_code.md`。探针成本 0.29 秒 / 窗（333 视频 35 分钟）。正式方法仍为 r6_bma；DeHate 未跑。
- **"按窗口动态决定是否采纳额外帧读数"这条线的离线收尾（2026-10-11，用户问还能怎么做出涨点）**：用已存的五种读数（原生 v、紧挨 20 帧 a、紧挨 0.5 fps 帧 l、前缀插入 p、E）离线模拟平均、中位数、"两/三个独立读数方向一致才采纳"、相邻窗口方向一致才采纳，固定 r6 解码、唯一评测器，每条一致性规则配同规模随机对照。五个读数平均 within +.0215 / +.0212，不高于单个完整读数（a +.0224，E +.0296）；一致性规则没有一条比最好的完整读数高 .01，也没有一条在两语料都比六个同规模随机对照高 .01（agree_al +.0244 / +.0155，六个随机最高 +.0218 / +.0129；相邻窗口规则 +.0264 / +.0092，随机最高 +.0197 / +.0137）。独立审查（`docs/reviews/20261011_m1_selection_simulations_code.md`）：三份离线脚本没有会翻转结论的错误，两处对照实现缺陷（随机对照按视频长度重复子集、相邻规则无对照）已改正并重跑，结论不变；审查者指出 84 / 99 个视频的 within 分不出 .01 以下的差别。解释：这些读数不是围绕同一真值的独立噪声，而是同一模型对同一窗口的看法，平均不掉；用标签挑读数的 oracle（+.053 / +.048）本身就是往分数里加标签信息，不是无标注规则能到的上限。至此读前规则、模型引用、读数间一致、相邻窗口一致四类无标注选窗规则全部落在随机范围内，涨点来自输入本身（全窗加本窗帧）。表 `runs/20261007_m1_streamingtom/combination_analysis/summary.json`，解读 `experiments/20261007_m1_streamingtom/README.md` 末节。
- **候选 41"按模型引用决定是否采纳紧挨帧读数"（2026-10-10，用户指示在全窗加帧的基础上多一步、无标注地选窗）**：sc474397/Slurm 354，完整 333，核对 PASS（原生读数与 r6 相同，紧挨读数与已存 `adjacent_native` 在全部 5096 个窗口逐值相同）。机制：每窗先放紧挨帧读一次，再追加一个问题"所示帧中哪一帧违规（答时间戳或 none）"，分数上调只在模型引用了一张所示帧时采纳，下调只在它答 none 时采纳，否则回退 r6 读数。结果：采纳率 61% / 66%，none 占 87% / 84%；相对 r6 within +.0209 / +.0113（性能门 PASS，但这是紧挨读数本来就有的涨点）；相对"全部采纳"within −.0015 / −.0014，机制不成立；相对采纳率相同的随机采纳 +.0065 / −.0025 与 +.0061 / +.0062，两语料都没有超过随机。误差分析：模型的回答区分的是"这个视频是否仇恨"，不是"这个窗口是否仇恨"——全语料里上调且引用了帧的窗口 60% 为正、答 none 的只有 24%，但 within 只用含正负帧的 84 / 100 个视频，那里每一格 65–77% 都是正窗，引用与 none 的正例比例只差 .08–.15；规则因此在这些视频里拒掉了 68% 朝正确方向的上调、接受了 64% 朝错误方向的下调。用标签只采纳视觉方向正确的改动在这些视频里可比全采纳再多 +.031 / +.035，说明余量在仇恨视频内部的窗口级，模型的引用没有这个信息；同一模型的整段视频引用在 GLR §7 / HVL E0 里视频内定位只有 .58 / .53 与 .57 / .51，所以"改问整段视频里最违规的帧"的修订未跑。离线换成只采纳下调 / 只采纳上调 / 随机等规则也都不高于全采纳。权威 `runs/20261010_m1_grounded_adjacent/main_decoded/<arm>/metrics.json`，表与门 `analysis/summary.json`，误差分析 `error_analysis/{summary.json,within_eligible.json}`，细节 `experiments/20261010_m1_grounded_adjacent/README.md`，审查 `docs/reviews/20261010_m1_grounded_adjacent_{proposal,code}.md`。建议按规则 9 归档（机制无 ≥ .01 增益）；是否用 3 次修订待用户裁定；成本：紧挨读数 +4.7 分钟、探针再 +5.6 分钟（333 视频两语料）。正式方法仍为 r6_bma；DeHate 未跑。
- **本窗帧涨点的两个来源已分开（2026-10-10，用户要求分开"帧更多"和"帧紧挨问题"并解释原因）**：sc474399/Slurm 344，完整 333，核对全 PASS（原生读数与 r6 逐值相同，E 复现相对 E 六项差 ≤ .002）。只把窗内已有的 20 张共享帧在问题前再放一遍、不加任何新帧（`adjacent_native`）：within HMM +.0224 / HCS +.0128，其余在噪声内，HMM 上是所有版本里 within 涨最多的；只把 0.5 fps 本窗帧按时间插进前缀帧列表、不挨着问题（`prefix_local`）：within +.0132 / +.0145，HCS 另有 pooled +.0099 / +.0101。两者各自成立：放置位置（模型不必再按时间戳在 20 帧里找本窗帧）和信息量（HCS 视频更长，20 帧更稀，27% / 34% 的窗口内没有共享帧）都有贡献；HMM 上二者不叠加（E 的 within +.0136 低于单独放置的 +.0224），HCS 上叠加（E pooled +.02、within +.030）。标签措辞对指标无影响（≤ .0045），但每窗分数平均差 0.6–0.9 logit。成本：`adjacent_native` 两语料共 +4.7 分钟、无新抽帧；`prefix_local` +57 分钟（每窗整段重新预填充）。权威 `runs/20261007_m1_streamingtom/placement_controls_main_decoded/<arm>/metrics.json`，表与门 `placement_analysis/summary.json`，细节与解释 `experiments/20261007_m1_streamingtom/README.md` 末节；代码审查 `docs/reviews/20261009_m1_streamingtom_placement_controls_code.md`。均为输入 / 提示布局改动（规则 5），未晋级；采用与否待用户裁定；DeHate 未跑。正式方法仍为 r6_bma。**选窗模拟（2026-10-10，用户问能否无标注只给一部分窗口加帧）**：用标签只选"改对方向"的窗口，within 可到 +.05 / +.09（全量的 2–4 倍，约一半窗口的改动方向是错的）；但不确定性、视频内排名、语音分歧、帧覆盖这些读前可得的无标注规则全部落在同规模随机子集的范围内，没有一条在两语料上都超过随机。Explorer（候选 18）当时按熵触发补帧也没选出来。表 `runs/20261007_m1_streamingtom/selection_analysis/summary.json`，解读在实验 README 末节；未采用任何选窗规则。
- **StreamingTOM39 #1 的涨点分解（2026-10-08，用户要求确认涨点来源）**：同一作业逐项只改一处，sc474397/Slurm 315，核对全 PASS（#1 重跑逐值复现）。换注意力代码（B）与 r6 在 7359 个窗口逐值相同，六项差 0；去掉多余的记忆说明文字，差异在噪声内；加入本窗 0.5 fps 帧（E − B）HMM +.0006/−.0037/+.0136、HCS +.0205/+.0195/+.0296，按声明的门成立。即 #1 的涨点来自本窗帧。干净版本 E（r6 + 本窗帧 + 时间标注）相对 r6：HMM .8978/.6905/.7644，HCS .7373/.6906/.6669，within 两语料均 ≥ .01、其余在噪声内。误差分析：涨点主要出在 r6 原本已有帧的窗口，未分开"帧更多"和"帧紧挨问题"。表 `runs/20261007_m1_streamingtom/local_controls_analysis/summary.json`，各臂 `local_controls_main_decoded/<arm>/metrics.json`。E 属输入改动（规则 5），是否采用待用户裁定；DeHate 未跑；正式方法仍为 r6_bma。
- **StreamingTOM39 机制对照 1–3（2026-10-08，用户指示跑 1、2、3）**：三个对照完整 333 均已跑完并通过逐视频核对（重建输入与 R1 逐值相同，replay 臂复现 R1 全部六项）。去掉远处记忆（no_remote）、改成时间上最近 4 帧（nearest）、改成均匀选 token（uniform），相对 R1 都没有任何一项下降 ≥ .01，三个部件都不成立，候选 39 不晋级。R1 相对 r6 的涨点全部来自"每个 8 秒窗加入本窗 0.5 fps 原始帧"：no_remote 对 r6 为 HMM +.0032/+.0010/+.0148，HCS +.0216/+.0201/+.0199。这是输入改动（规则 5，本身不算 novelty），是否采用待用户裁定。表与门 `runs/20261007_m1_streamingtom/controls_analysis/summary.json`，各臂权威 `controls_{dualpath,uniform}_main_decoded/<arm>/metrics.json`，细节 `experiments/20261007_m1_streamingtom/README.md` 末节。正式方法仍为 r6_bma；DeHate 未跑。

- 正式方法仍为 **r6_bma**，累计归档 **33** 项，研究目标未完成。用户最新指示为“跑完这一轮实验停下”：StreamingTOM39 / Slurm242 与 VTimeCoT35 C / Slurm238 的完整333、ROOT回传、严格验证及统一评测均已完成，自主迭代已停止；不启动新实验、修订或消融，未更新 Overleaf。
- **StreamingTOM39 R1** 完整333/sc474398/242与全部ROOT回传、严格验证、唯一评测/固定r6分析已完成。HMM ROC/PR/within .898768/.694942/.763623（84），HCS .735772/.687293/.659743（99）；六项均上涨，within相对r6 +.012841/+.022394，共同性能门PASS。权威 `runs/20261007_m1_streamingtom/r1_full_main_decoded/optimized/metrics.json`，输入/成本 `r1_full_main_analysis/alignment.json`。机制尚未验证，不晋级；用户要求本轮停下，故不追加消融或修订，budget0/3保留。Slurm2:29:02/0:0，完整run约144GiB；实际processing125.58min/source111.52min/standalone147.63min，native获取另计；严格CPU验证28.99min及回传/I/O另列。**MuKV40** 原型保留，已启动的纯CPU来源获取于04:38完成333/333；未启动GPU、独立代码审查、主评测或修订，本轮收尾不继续推进它。
- **ReKV37** 完整333已回传并通过共同性能门：within +.013684/+.015892，其余损失在噪声内。权威 `runs/20261006_m1_rekv/r1_full_main_decoded/optimized/metrics.json`；fresh claim verdict partial、integrity WARN，完整all9对照已结束并strict/canonical评测，L0/L1/L2/H0双语料贡献门与D0/T0共同绑定门全部FAIL，机制未成立；这些novelty主张已撤下/降级，进一步修订暂停，未晋级。对照权威 `runs/20261006_m1_rekv/controls_main_decoded/<arm>/metrics.json`，完整表与门 `controls_main_analysis/summary.json`。
- **OrderedSlots34 R2** 完整333已评测：六项改善，within +.017370/+.004807，仍无共同+.01；R3 revision2/3完整333/235已评测：within+.011050/−.001156，共同门FAIL、无超噪声损失，HMM正向保留，最后一修订须实际误差分析。权威 `runs/20261006_m1_ordered_slots/r2_full_main_B_decoded/optimized/metrics.json`。R3仅恢复原R1视觉包ASR，nativeS与来源守门保持R2；进一步修订暂停。
- **Provenance25 B** 完整333/186已回传并严格评测：HMM within+.003990/PR−.005576，HCS within+.018705，无共同门，保留0/3修订。权威 `runs/20261005_m1_provenance/r1_handles_full_main_decoded/optimized/metrics.json`。**MERIT33** 完整333/218已严格评测：HMM within+.017754但PR−.009602，HCS within+.007630，无共同门；R2 revision1/3已通过原fixed5/233及ROOT严格守门，完整333/sc448960/234已严格评测：HMM within+.006419/PR−.002657噪声内，HCS within+.015796，共同门仍FAIL，revision1/3，正向修复保留。R2权威 `runs/20261006_m1_merit/r2_full_main_decoded/optimized/metrics.json`，原source完整计费。权威 `runs/20261006_m1_merit/r1_full_main_decoded/optimized/metrics.json`。
- **TextTiling38** 完整333/ROOT226已严格评测：within +.016902/+.010345双语料达标，但HMM PR−.012746超噪声，整体FAIL；正向结果保留；R2 revision1/3已通过一次独立增量审查，原fixed5/ROOT236已通过严格守门，完整333/ROOT237已严格评测：within+.011596/+.001977、HMMPR−.014250，共同门FAIL；原R1dualwithin进展保留，revision1/3已用，误差分析与修订暂停。R2权威 `runs/20261006_m1_texttiling/r2_full_main_decoded/optimized/metrics.json`。权威 `runs/20261006_m1_texttiling/r1_full_main_decoded/optimized/metrics.json`。
- **VTimeCoT35 C** 完整333/ROOT/sc474397/238与严格验证、唯一评测/固定r6分析均已结束：HMM ROC/PR/within .897353/.692477/.754423（84），HCS .719861/.673846/.635258（99）；within相对r6 +.003641/−.002092，六项差异均在噪声内，无任一提升≥.01，按规则9归档第31项。权威 `runs/20261006_m1_vtimecot/r1_full_main_C_decoded/optimized/metrics.json`，原生六项/全部cohort精确，实际三工具两语料进入输入不等于机制成立。入口 `archive/experiments/20261006_m1_vtimecot/README.md`；source174.53min/paired254.32min/standalone250.68min/peak19.438GiB，Slurm6:26:51/0:0、CPU严格核对及评测50:01.82/0，native获取另计。不续跑修订、消融或新候选。**TextTracking32** A执行接口失败保留，未GT/性能裁定。
- **事实核验27** 原持有且从未启动的Slurm193已按用户“本轮结束后停止”指示取消，Elapsed0:00/未分配GPU，操作证据 `runs/20261005_m1_verification/stop_193.log`；原型及预算不变，无实际实验结果，不续跑。
- VideoEvent36、Spatial31、Interval26 R2已按规则9归档第28/29/30项，正向趋势、故障修复和权威数字保留于下方及归档 README。
- 全部主结果均 HateMM/HateClipSeg、统一4fps、唯一评测器、固定r6、development-selected；完整性能与机制门未同时通过，不宣称目标完成。按用户最新要求本轮结束即停止，不启动新实验、修订或消融。原生媒体/ASR获取和新增来源成本均须报告。

**2026-10-04 M1 自主迭代继续**：用户确认 Explorer R1 为正向进展，并要求达到性能与机制目标后再停止。
当前正式方法仍为r6_bma。Explorer R4完整333在sc474399/Slurm87完成并回传本机，
统一评测HateMM ROC/PR/within .897753/.694180/.759909（84），
HCS .722478/.676508/.652582（99）；within+.009127/+.015233，HMM PR仅−.000054。
来源`runs/20261003_m1_explorer/r4_main_decoded/explore/metrics.json`。
仍未过声明的双语料within各+.01门，原始visual/max排序HMM下降，不能声称机制成立。
实际新增像素处理合计35.43min（native3.71倍）；详情与最佳正向版本保留在
`archive/experiments/20261003_m1_explorer/README.md`。初版+三修订已用完，累计归档18项。
继续独立候选选题、审查与完整实验；性能与机制目标均未完成。全部development-selected，不更新Overleaf。

候选19连续视觉状态优化完整333已完成并回传：sc474399/Slurm93。
HateMM ROC/PR/within .894437/.691121/.727686（84），
HCS .685951/.652592/.566666（99），全部development-selected。
权威来源`runs/20261004_m1_latents/r1_full_main_decoded/optimized/metrics.json`。
配对native精确复现当前全部六项，7359视觉窗干预进入读数，但原始visual/max排序下降，
没有任一主指标+.01，按规则9直接归档为第19项；不跑完整控制/不再修订。
实际成本64.34min、native约6.28倍。明细唯一入口
`archive/experiments/20261004_m1_latents/README.md`，官方contextual版本尚未测试。
候选20声学路径分布条件化读取完整333已在sc474399/Slurm100完成回传，配对native全部六项精确。
HateMM ROC/PR/within .893585/.685160/.758773（84）；HCS .716933/.669970/.645755（99）。
within+.007991/+.008406，HMM PR−.009075，无任一主指标+.01，按规则9归档为第20项。
权威来源`runs/20261004_m1_acoustic/r1_soft_main_decoded/optimized/metrics.json`。
原始speech共享帧子集有正向趋势，但不是标准主指标、不作续跑门；机制控制未运行。
实际新处理合计25.26min/native2.77倍，全部development-selected；明细
`archive/experiments/20261004_m1_acoustic/README.md`。
候选21完整语义聚类树已完成初版和三次修订，按规则9归档；不跑R5或控制GPU。
完整原生读数及六项指标各轮精确复现，所有输入/输出已回传本机。
Tree R1 HateMM ROC/PR/within .895411/.679329/.779693（84），HCS .729941/.689819/.650289（99）；
within+.028910/+.012940，但HMM PR−.014905。保留此正向结果；未过门。
来源`runs/20261004_m1_tree/r1_full_main_decoded/optimized/metrics.json`。
R2 HateMM .897530/.690654/.772521，HCS .729631/.682939/.642520；
HMM within+.021739、HCS ROC/PR+.012806/+.011867，所有损失在噪声内，但无同指标双语料+.01。
来源`runs/20261004_m1_tree/r2_full_main_decoded/optimized/metrics.json`，此正向版本保留。
R3 HateMM .893445/.675568/.761225，HCS .716635/.670358/.633798，HMM PR退化/无共同提升。
来源`runs/20261004_m1_tree/r3_full_main_decoded/optimized/metrics.json`。
R4完整333在sc474399/Slurm120完成，HateMM .894415/.674850/.765801，
HCS .719421/.675408/.635046；within+.015019/−.002303，HMM PR−.019384，performance FAIL。
来源`runs/20261004_m1_tree/r4_full_main_decoded/optimized/metrics.json`。
R4原始max within−.044756/+.002938，HMM区间全负；G不变、新V与R2逐值精确，6580 S变化。
实际新视频处理141.71min/native15.43倍，包含获取117.07min。全部development-selected。
控制代码及独立CPU/代码审查PASS仅为prepared，不是机制证据，完整主门失败所以未跑控制GPU。
细节唯一入口`archive/experiments/20261004_m1_tree/README.md`；累计归档21项。
候选22声学词格结构读取的方案、独立代码审查和CPU检查已PASS；现已按规则9归档。
固定五视频实际音频CPU预检通过；AAC重叠PTS问题已修并获独立窄确认。
入口`archive/experiments/20261004_m1_lattice/README.md`；Slurm121完成5视频真实beam输入并回传，首个结构读取因CUDA bias类型失败。
已修为BF16 query相同类型并获独立窄CPU确认PASS；Slurm122相同5完成并回传本机，noGT prepare PASS。
原生全读数精确、G/V不变，134新S变化，clone和单路径结构/普通顺序margin各5精确一致。
来源`runs/20261004_m1_lattice/r1_full_smoke_analysis/plumbing_summary.json`。
R1完整333在sc474399/Slurm123完成并回传本机，native原始读数/六项精确。
HateMM ROC/PR/within .896571/.677466/.799002（84），HCS .714415/.667120/.640013（99）；
HMM within+.048220、配对区间[.017740,.084486]为正，保留这项正向进展。
但HMM PR−.016768/HCS within仅+.002664，无双语料共同提升，performance FAIL、机制未建立。
权威来源`runs/20261004_m1_lattice/r1_full_main_decoded/optimized/metrics.json`。
实际新处理70.51min/native7.67倍；来源/完整误差分析在实验README。
按规则9继续R2：保留完整beam的词语关联、替换独立槽重组；修订1/3，CPU/独立窄检查PASS。
R2固定5在sc474399/Slurm124完成并回传；noGT prepare PASS、native全读数精确、134新S变化、5clone/unit均精确。
来源`runs/20261004_m1_lattice/r2_full_smoke_analysis/plumbing_summary.json`。
R2完整333在sc474399/Slurm125于07:26:23完成并回传，native原始读数/六项精确。
HateMM ROC/PR/within .896267/.677443/.802410（84），HCS .712939/.667846/.639245（99）。
HMM within+.051628、配对区间[.019888,.088288]为正，保留这项进展；HMM PR−.016791/HCS within+.001896，performance FAIL。
权威来源`runs/20261004_m1_lattice/r2_full_main_decoded/optimized/metrics.json`；实测新视频72.45min/native7.88倍。
R2六个结构/转写/质量/错来源对照已准备，独立CPU/代码审查PASS；仅prepared，完整主门通过才启动控制GPU。
审查来源`docs/reviews/20261005_m1_lattice_path_controls_code.md`；尚无实际控制读数。
完整误差分析已记录，R3改为每条完整转写一个末端表示、只由末端进入查询；修订2/3。
CPU与独立窄代码检查PASS，来源`docs/reviews/20261005_m1_lattice_terminal_code.md`。
实际8B固定5在sc474399/Slurm128完成并回传，noGT/native allraw exact、134newS、5clone/unit差值0。
完整333在sc474399/Slurm129于08:04:15完成并回传，native原始读数/六项精确。
R3 HateMM ROC/PR/within .892420/.673876/.750112（84），HCS .705600/.644986/.601483（99）。
无任一主指标+.01，HCS within−.035866、HMM/HCS PR−.020359/−.026086，performance FAIL；原始max两语料下降且区间全负。
来源`runs/20261004_m1_lattice/r3_full_main_decoded/optimized/metrics.json`；新视频72.55min/native7.88倍。
按规则9归档第22项，不跑R4/控制GPU；R1/R2正向within与六项完整数字保留。
R3七臂matched控制独立CPU/代码检查PASS，来源`docs/reviews/20261005_m1_lattice_terminal_controls_code.md`；仅prepared，主门通过才运行。
算法/成本/全部读过的GT与设计关联唯一明细仍为实验README；全部development-selected，机制尚未建立。
备用候选23可执行时间/来源/话语程序的独立方案/代码审查与CPU检查已PASS。
原先声明的固定5在空闲sc474398/Slurm130完成并回传，但noGT prepare因实际感知模块调用0未过机制执行检查。
保留真实非法参数/超预算/缺窗/UNKNOWN记录，独立接口窄诊断确认未观察到实现bug、原始模型输出不符合接口；
来源`docs/reviews/20261005_m1_program_gpu_interface_diagnosis.md`。需要新接口设计；不降低guard、不启动主实验、不作性能/idea裁定。
入口`experiments/20261005_m1_program/README.md`，错误来源`runs/20261005_m1_program/r1_full_smoke_analysis/run.log`；未读GT。
新source-handle接口B已事前声明、CPU来源/解码检查和独立窄code/interface审查PASS；
来源`docs/reviews/20261005_m1_program_handle_code.md`。A失败记录保留，B用独立缓存/输出，
守门只增加真实有效感知检查、不放松。Slurm133获取4/5后第五长planner prefill OOM，
partial runs/inputs已立即回传；allocator-only相同5重试Slurm134于09:00:18完成并回传本机。
B noGT prepare PASS，native allraw/G及10clone精确，实际126/91个结构有效感知调用；来源
`runs/20261005_m1_program/r1_handles_full_smoke_analysis/plumbing_summary.json`。未读GT、没有性能结论。
固定5实际远程context/join均0，speaker/mode多为UNKNOWN；结构有效不等于语义或机制成立，明细只记实验README。
纯输入完整333大小审计发现plain最大的三个chunk展开约53k，超过fixed5；prefill内存生命周期修复及独立等价窄确认PASS，
来源`docs/reviews/20261005_m1_program_handle_prefill_memory_fix.md`。Slurm136最长完整视频于09:17:59成功并回传，53,137实际tokens/29.03GiB；本机source/token重放PASS。
来源`runs/20261005_m1_program/handle_capacity_validation/summary.json`；相同完整333 B已在sc474398/Slurm137启动；输入获取与配对native/new读取同机，无性能结论。
候选23 R1 B完整333在sc474398/Slurm137于13:18:34完成，inputs/runs均已回传本机，native allraw/六项精确。
HateMM ROC/PR/within .897219/.691274/.769788（84）、HCS .719377/.672421/.639552（99）；
within+.019006/+.002202，其他损失在既定容差内，保留HMM正向进展；无同指标双语料+.01，performance FAIL。
权威来源`runs/20261005_m1_program/r1_handles_full_main_decoded/optimized/metrics.json`；实际新处理233.83min/native25.51倍。
程序/来源完整重放PASS但context/join均0，话语角色仅1/3窗解析；原始max within两语料下降，尚无机制结论。
实际GT误差分析已记录，R2事前声明只有可用程序事实才加入证据，缺事实则重新调用原生分支；修订1/3，全333来源/token CPU和独立窄代码确认PASS，R2固定五视频在sc474398/Slurm149于13:57:01完成并回传，本机noGT/native allraw/G/10clone/实际回退精确PASS，70V/2S变化；相同完整333 R2已在sc474398/Slurm150运行。来源`runs/20261005_m1_program/r2_handles_full_smoke_analysis/plumbing_summary.json`。
R2完整333在sc474398/Slurm150于14:20:56完成并回传，native allraw/六项精确。HMM ROC/PR/within .897479/.696264/.766186（84），HCS .716819/.673020/.640984（99）；within+.015404/+.003635，其他损失在容差内，但无同指标双语料+.01，performance FAIL，原始max两语料下降。来源`runs/20261005_m1_program/r2_handles_full_main_decoded/optimized/metrics.json`。实际新处理229.45min/native25.07倍，保留HMM正向进展；完整实际GT/来源误差分析已记录，R3已事前声明UNKNOWN标记归一/视觉要求可用action（修订2/3）；实际完整333原R1/R2 query/token逐值不变、源码缓存不变与R3CPU检查PASS，独立窄代码/sourceoracle/36层CPU确认PASS，来源`docs/reviews/20261005_m1_program_resolved_action_code.md`，R3固定5在sc474398/Slurm154于15:02:27完成并回传，本机noGT/native allraw/G/10clone/source/freshfallback PASS，相同完整333 R3已在sc474398提交Slurm155；无R3性能/机制结论。
全部development-selected；事实/算法/成本/来源唯一明细为实验README。
候选24引语/指代图的独立方案/代码审查PASS，CPU原型与独立路径/真实36层可见性检查完成；
22已归档、23接口未可靠执行；24固定5在sc474399/Slurm131完成并回传本机，noGT prepare PASS。
原生allraw精确、G/V不变、134新S变化、5clone/contextless检查通过；来源
`runs/20261005_m1_quote_graph/r1_full_smoke_analysis/plumbing_summary.json`。
HMM三个样本图节点0/非空上下文0of96；HCS13节点/12边、13of62窗获得上下文。
仅实现验证，不是机制证据；原声明允许空图/拒绝块，不改接口/guard。相同R1完整333在sc474399/Slurm132于09:51:11完成，输入/配对结果已全部回传本机；native allraw/六项精确，完整主门FAIL。
R1 HMM ROC/PR/within .895232/.682626/.761788（84），HCS .709028/.656763/.629661（99）；
HMMwithin+.011006（配对区间含0）保留为开发期信号，但HMM PR−.011609/HCS各项下降，尚无机制证据。
来源`runs/20261005_m1_quote_graph/r1_full_main_decoded/optimized/metrics.json`；按规则9开始实际误差分析/最多三修订，尚未跑控制GPU。
R1实际GT误差分析已记录：图上下文只覆盖约5%窗口，HMM正向信号集中于无图上下文视频，不能归因于图机制。
R2事前声明空packet精确原生S、有真实context保留原结构读数；修订1/3，实际fixed5 source/token CPU及独立窄代码修复确认PASS，相同fixed5 Slurm139于10:17:49完成并回传，noGT/native allraw/G/V、5clone/contextless PASS，13HCS S变化/0HMM，完整333在sc474399/Slurm141于10:31:46完成并回传，native allraw/六项精确。
R2 HMM .897998/.697106/.741690（84）、HCS .716345/.671003/.638255（99）；无任一主指标+.01，按规则9归档，不跑R3/控制GPU。
来源`runs/20261005_m1_quote_graph/r2_full_main_decoded/optimized/metrics.json`；实际82.85min/native9.01倍，R1正向信号保留。
来源`runs/20261005_m1_quote_graph/r2_cpu_checks/summary.json`；入口`archive/experiments/20261005_m1_quote_graph/README.md`；当时累计归档23项。
备用候选25持久实体/话语图驱动实际端点媒体检索：独立方案/代码审查、真实fixed5来源CPU检查与完整333输入预检PASS；
入口`experiments/20261005_m1_provenance/README.md`。固定5在sc474399/Slurm138于10:12:37完成，BOTH inputs/runs已回传本机。
全部158源ledger实际schema fields拒绝，五视频graph edges/remote contexts均0，声明的实际执行guard未满足；不降低guard、不跑主实验/GT性能。
来源`runs/20261005_m1_provenance/source_interface_diagnosis/summary.json`；本机完整source/native验证及10repeat精确，随后声明guard失败；独立窄接口诊断确认未发现实际GPU实现bug；A源接口未可靠执行。事前声明独立B结构约束来源接口；实际fixed5 CPU来源/grammar replay与完整333 span输入预检PASS，独立窄代码确认PASS，最大实际source22image7701tokens/6550全部span保留；相同fixed5在sc474399/Slurm142于11:16:41完成，BOTH已回传本机；本机noGT native allraw/10repeat精确，原source guard PASS：HMM96有效ledger/51remote窗、HCS60/57（2wholecap拒绝保留），相同完整333 B的sc474399/Slurm146于14:32:51因调度优先较少新增调用的候选取消并保留检查点，运行2:56:43，已完成的原子来源缓存及全部runs均回传本机；将以原版本续跑，未读GT/无性能结论。来源`runs/20261005_m1_provenance/r1_handles_full_smoke_analysis/plumbing_summary.json`。
来源`docs/reviews/20261005_m1_provenance_gpu_interface_diagnosis.md`；无机制结论。
备用候选26区间来源见证组合/分歧触发重读，独立方案审查PASS；入口`experiments/20261005_m1_interval_witness/README.md`，科学代码及29项CPU检查/独立代码审查PASS，实际GPU进展见下；来源`docs/reviews/20261005_m1_interval_witness_code.md`。
本机新隔离`.cache/envs/HateVLM`环境已完成安装，与实际lab2核心Torch2.11cu128/HF5.15.1一致；独立基础设施窄检查PASS，项目离线缓存缺口已通过现有完整本地模型symlink修复；Slurm145于11:24:58完成，原生fixed5全部G/stance/V/S逐值精确，来源`runs/_setup_local_hatevlm/native_smoke/summary.json`；科学fixed5在sc474397/Slurm147于13:37:39完成，本机noGT source/native allraw/10repeat PASS，158V/134S变化，修复次数0保留；相同R1完整333已在sc474397提交Slurm151，当前已实际运行获取完整来源；无性能结论。来源`runs/20261005_m1_interval_witness/r1_full_smoke_analysis/plumbing_summary.json`。
备用候选27独立事实重观察/typed修订：原9池rank9最后一项，一次独立方案审查PASS；来源`docs/reviews/20261005_m1_verification_proposal.md`。完整factored CoVe四阶段功能迁移的target差异、来源归属与成本已事前声明；`experiments/20261005_m1_verification/README.md`及`spec.json`为入口，原型/33项CPU检查/唯一独立代码审查PASS，科学fixed5在sc474397/Slurm148于13:56:29完成，本机noGT/native allraw/G/10repeat/来源执行PASS，158V/134S变化，96/62次实际独立核验；字面修改不代表正确纠错。完整333待启动/未读GT。来源`runs/20261005_m1_verification/r1_full_smoke_analysis/plumbing_summary.json`。来源`docs/reviews/20261005_m1_verification_code.md`。
下一批完整九项候选的一次fresh独立方案裁定全部PASS（same-family provisional），选择TTF作低新增调用的备用具体化；TTF候选28具体原型/实际full333 JPEG/ASR/grid输入预检/独立code与真实36层缩小CPU接口检查PASS，入口`experiments/20261005_m1_ttf/README.md`，code审查`docs/reviews/20261005_m1_ttf_code.md`；实际8B fixed5在sc474398/Slurm152于14:34:04完成，BOTH回传后本机samebackend noGT/native allraw/G/S/来源/5clone PASS，158V变化，相同R1完整333在sc474398/Slurm153于15:01:56完成，全部runs/projector输入已回传，本机严格重放和统一评测正在运行，无主实验性能结论。来源`runs/20261005_m1_ttf/r1_full_smoke_analysis/plumbing_summary.json`。来源`docs/reviews/20261005_m1_ideation_jury.md`，完整原始方案与成本见`experiments/20261005_m1_ideation/CANDIDATES.json`。
候选28 TTF完整333本机重放/统一评测完成，原生allraw/六项精确。HMM ROC/PR/within .897926/.697255/.758985（84），HCS .712970/.671399/.643623（99）；within+.008203/+.006274，无任一主指标+.01，按规则9归档第24项，不跑R2/控制GPU。来源`runs/20261005_m1_ttf/r1_full_main_decoded/optimized/metrics.json`；阶段成本10.51min/native1.16倍，实际Slurm墙钟14:49，原始max两语料下降。全部development-selected，无机制结论；唯一明细`archive/experiments/20261005_m1_ttf/README.md`。
候选29 RoTE沿用九项jury的一次方案PASS，原论文/已发布官方sinc代码实际读取；原型与事前常数在`experiments/20261005_m1_rote/README.md`。完整333纯输入offset/复制body/归一数值域预检PASS，最小C_r .610283、6580 speech窗、最长原生prefix5829/最长speech suffix756；来源`runs/20261005_m1_rote/full_input_preflight/summary.json`。科学真实36层FP32/BF16/18–20frame CPU检查PASS，独立code审查/36层masked-softmax/来源oracle PASS，成本漏计已窄修确认；来源`docs/reviews/20261005_m1_rote_code.md`，实际8Bfixed5已在sc474399提交Slurm156，等待151/155的QOS预算，尚无GPU结果/GT。
候选29 Slurm156于15:28:27完成并回传：noGT/native allraw/G/V/source/5clone PASS，134S改变；完整333待提交，无性能结论。来源`runs/20261005_m1_rote/r1_full_smoke_analysis/plumbing_summary.json`。
候选30 OTT沿用九池rank3的一次proposal PASS，实际论文/官方源码已读取，常数与Qwen3多图/DeepStack完整适配已事前声明；入口`experiments/20261005_m1_ott/README.md`，实现待完成、未读GT。
候选23 R3完整333已回传并统一评测，native allraw/六项精确；HMM .897462/.695865/.763927（84），HCS .716868/.672507/.635003（99），within+.013145/−.002346，共同门FAIL/损失在噪声内。来源`runs/20261005_m1_program/r3_handles_full_main_decoded/optimized/metrics.json`；保留正向进展，实际误差分析后还剩一次修订，无机制结论。
候选29完整333相同R1已在sc474399/Slurm157运行；候选26 Slurm151因大文本父节点prefill OOM退出，116完整检查点保留，未读主GT/无性能裁定；4096-row tokenwise MLP内存修复待科学等价和独立窄确认后续跑。
候选29 Slurm157完整333于15:52:37 DONE，全部runs已回传，本机严格prepare/统一评测进行中。候选26内存修复作者CPU与独立窄确认PASS（FP32微小舍入差异明报），实际8B来源重放待跑；候选30原型/完整输入/36层作者CPU PASS，独立审查服务usage-limit中断尚未PASS，partial成本漏项已修并待独立继续确认。
候选29 RoTE本机完整统一评测完成/native all6exact：HMM .894607/.666285/.738129（84），HCS .693622/.659037/.590675（99），within−.012653/−.046674，无任一+.01、损失超噪声；按规则9归档第25项，不跑R2/控制GPU。权威来源`runs/20261005_m1_rote/r1_full_main_decoded/optimized/metrics.json`，明细`archive/experiments/20261005_m1_rote/README.md`；实际新阶段9.93min/native仪器配对1.09倍，全部development-selected，无机制证据。
来源图25以原B/sc474399/Slurm167续跑完整333（64atomic source缓存保留）；区间26实际8B父节点内存等价检查在sc474397/Slurm166运行，来源时间/参数未改。

**累计二十五个归档小结（规则11，不超过10行）**：
- 最近五项为Tree、Lattice、QuoteGraph、TTF、RoTE；全部完整主结果与原生六指标已核对，归档不等于目标完成。
- Tree R1 within+.028910/+.012940，但HMM PR−.014905；Lattice R2 HMM within+.051628，HCS仅+.001896，两项正向进展保留。
- QuoteGraph R2/TTF R1无任一主指标+.01，RoTE完整双语料退化；不为负结果继续调参或跑控制GPU。
- Program R3保留HMM within+.013145，还剩一次修订；Provenance/Interval继续完整测量，OTT完成一次独立代码审查后运行。
- 当前固定r6与评测器未改；性能与机制目标都未完成，继续自主迭代。

候选26实际8B内存修复Slurm166 PASS，13395/14445token实际父节点原生与分块的生成tokens/events/compiledrecord逐值相同，来源`runs/20261005_m1_interval_witness/prefill_mlp_fix/gpu/summary.json`；相同完整333待续跑确认原失败更大节点容量。
候选26已以原R1/sc474397/Slurm168续跑完整333，116atomic来源严格重放；候选30完整独立代码续审PASS，来源`docs/reviews/20261005_m1_ott_code.md`，实际8Bfixed5待提交。Program R4为最后修订3/3，程序直接绑定原图key的统一方案已事前声明/完整源41817前版本token兼容/36层CPU PASS，独立窄确认进行中，无实际GPU/R4结果。
区间26 Slurm168已成功越过原失败第117视频，68908token完整父节点/29.80GiB；仍在获取后续完整来源。Program R4唯一独立窄确认PASS，来源`docs/reviews/20261005_m1_program_source_bound_code.md`，与OTT一同ready for actualfixed5，等待当前167/168预算，无性能/机制结论。
OTT固定5/Program最终R4固定5已在sc474398分别提交Slurm170/171，等待167/168实际GPU预算；两项唯一必要代码审查和科学CPU检查均PASS，未实际GPU/主结果。
候选31空间目标搜索沿原九池rank4一次proposal PASS，实际V*论文/官方搜索实现已读，冻结单Qwen的两节点/实际ROI/时间和位置记忆功能适配已事前声明；入口`experiments/20261005_m1_spatial_search/README.md`，原型未实现/未GPU/未GT。
候选31完整空间搜索/实际ROI/source-image reader原型与统一评测接口已实现；完整333实际原视频/JPEG/ASR输入预检、实际processor/36层FP32BF16科学CPU及唯一独立代码审查PASS。来源`docs/reviews/20261005_m1_spatial_search_code.md`，实际8Bfixed5待派发、未GPU/GT；目标性能与机制未完成。
OTT Slurm170固定5/Program R4 Slurm171固定5均DONE并立即回传：严格noGT/source/currentinput/native allraw/clone PASS，完整333待提交；无性能结论。来源`runs/20261005_m1_ott/r1_full_smoke_analysis/plumbing_summary.json`与`runs/20261005_m1_program/r4_handles_full_smoke_analysis/plumbing_summary.json`。Provenance167长LINK prefill OOM，116完整HMM/原partialcache与runs已回传；4096 tokenwiseMLP/allocator内存修复和独立窄集成确认PASS（`docs/reviews/20261005_m1_provenance_link_memory_fix.md`），实际LINK8B重放待执行，无主GT/性能裁定。
OTT完整333同R1在sc474398/Slurm180于21:50:39 DONE，runs和新增源特征正在立即回传，统一评测尚未完成；Program最终R4完整333在同机Slurm181运行。两项均从实际fixed5严格PASS后启动，原生输入和固定r6不变，没有主性能/机制裁定。
空间搜索31固定5已在完整原视频均齐全的sc474399提交Slurm184；来源图25实际LINK内存修复重放在同机Slurm183排队，重放通过后才恢复原B完整333。派发前四实验室代码14477a8一致/clean，既有foreign STRAY逐行未变，lab2空闲/568Gfree；正常等待用户GPU QOS预算。区间26 Slurm168来源获取已完成，配对读取进行中。当前零标签性能与机制目标仍未完成。

独立事实核验27已在原fixed5运行主机sc474397排入完整333 Slurm185；派发前四实验室64b65f9一致/clean和既有foreign STRAY逐行未变，完整输入/spec/读取路径不变，正常等待根机168结束与用户GPU预算，来源`runs/20261005_m1_verification/machines_before_main{,_note}.txt`。当前零标签性能与机制目标仍未完成。

来源图25实际8B LINK重放Slurm183 PASS且完整runs已回传本机：15630/15270token输入，原生与4096分块生成tokens/events/compiledlinks均与原保存来源相同。权威`runs/20261005_m1_provenance/link_mlp_memory_fix/gpu/summary.json`；相同原B完整333以sc474399/Slurm186续跑，正常排队，116HMM和原HCS检查点严格复用、原获取成本保留。派发前四实验室代码a070c00一致/clean、旧foreign STRAY逐行未变，来源`link_mlp_memory_fix/machines_before_resume{,_note}.txt`。无主GT或性能裁定。

Program23最终R4完整333/sc474398/Slurm181已完成回传与统一评测，原生allraw/六项精确。HMM ROC/PR/within .897327/.696904/.744547（84），HCS .717330/.672824/.632911（99）；within−.006236/−.004438，无任一+.01，按规则9归档第26项，不跑R5/控制GPU；R1/R2/R3正向结果保留。来源`runs/20261005_m1_program/r4_handles_full_main_decoded/optimized/metrics.json`；实际新处理228.48min/native24.95倍，全部development-selected、无机制证据，明细`archive/experiments/20261005_m1_program/README.md`。

空间搜索31固定5/sc474399/Slurm184于22:15:48 DONE，runs及sourcecache均已立即回传，本机samebackend noGT prepare PASS：native allraw/G/S/source pixels/coords及5clone精确，HMM/HCS真实FOUND和变化V为78/54；来源`runs/20261005_m1_spatial_search/r1_full_smoke_analysis/plumbing_summary.json`。计划在空闲sc474398完整重算333全部来源与读取，不复用lab2五视频source以保证本轮整体同机；172缺失原视频正由本机补齐，原帧/spec不变。原核验185仍PENDING/0秒，因较低调用空间搜索优先而取消待重新排入，不是idea裁定或目标暂停。

OTT180完整333的源重放线程问题已完成作者和独立窄确认：同原production4线程下全部333份实际保存特征重算的完整plan逐值相同，不放宽任何guard。独立来源`docs/reviews/20261005_m1_ott_replay_thread_fix.md`；全部inputs/runs已回传，noGT fullprepare/currentinputs/native allraw PASS，canonical全六项/固定r6评测恢复运行。无性能或机制结论。

空间搜索31完整333已在sc474398提交Slurm192：172缺失HMM原视频已从本机补齐，全部333实际resolve/PyAV首帧PTS与shape验证PASS，不复用lab2固定5来源、完整来源与读取本轮同lab3。来源`runs/20261005_m1_spatial_search/{lab3_raw_coverage.json,machines_before_main.txt,machines_before_main_note.txt}`，四实验室0b6d7c5 clean/synced、旧foreign STRAY逐行未变。原独立核验27已在sc474397重新提交完整333 Slurm193，192优先入队；之前185取消时实际0秒，未改数据/spec或科研版本。两项正常等待168/186预算。

OTT30完整333/sc474398/Slurm180全部inputs/runs回传、线程等价重放与统一评测完成，原生allraw/六项精确。HMM ROC/PR/within .898340/.698636/.756590（84），HCS .713885/.669485/.634652（99）；within+.005808/−.002697，无任一+.01，按规则9归档第27项，不跑R2/控制GPU。来源`runs/20261005_m1_ott/r1_full_main_decoded/optimized/metrics.json`；实际新阶段10.64min/native1.17倍，全部development-selected、无机制证据，明细`archive/experiments/20261005_m1_ott/README.md`。

候选32像素跟踪的文字发生记忆沿九池C3/rank5一次proposal PASS，已实际读VideoAgent/LELA/官方OpenCV；PyrLK/前后向/外观/失配重观察/发生查询及全部常数已事前冻结，入口`experiments/20261005_m1_text_tracking/README.md`。原型待实现，未CPU/GPU/GT，无性能结论；目标仍未完成。

2026-10-06文字发生记忆32完整prototype/actual333input/36层source-image CPU与pixel/controller/token grammar检查PASS；一次必要独立代码审查正在进行，未GPU/GT。来源图25原失败长视频non_hate_video_356的完整source已成功并回传本机，最大LINK62303tokens/1987输出，容量证据`runs/20261005_m1_provenance/link_mlp_memory_fix/actual_long_source_capacity.json`；原B完整333 Slurm186继续获取，尚无主性能裁定。

文字跟踪32一次独立Rule6代码审查PASS，来源`docs/reviews/20261006_m1_text_tracking_code.md`及`runs/20261005_m1_text_tracking/independent_code_review/`；12组actual36layer生产read_video/validate_bundle含空/首窗/次窗lookup、4occurrence/5实际图像、所有KV/nativeG/allraw/S、freshfallback/modelcalls/完整source计费通过。真实合成video PTS→跟踪/cut/gap→两次freshrepair→只读pixel/metadata replay、损坏crop拒绝、真实token转义/cap/半截escape UNKNOWN通过。same-family provisional，与作者不同，未CUDA/预训练权重/真实GT/分数。实际8Bfixed5 ready，尚无性能结论。

文字跟踪32实际8B固定5已在完整原视频及fixedopencv均齐全的sc474398提交Slurm201；派发前四实验室8ad6a25一致/clean、既有foreign STRAY逐行未变，来源`runs/20261005_m1_text_tracking/machines_before_smoke{,_note}.txt`。唯一独立代码审查及作者科学CPU/输入均PASS，正常等待168/186用户GPU预算及更早空间搜索192；尚无该候选GPU/GT/性能结果。

候选33 MERIT沿原九池C7/rank6一次proposal PASS，已实际读论文/官方MaxSim、邻域过滤、agent、embedding源码；单Qwen功能迁移的wrapper/content pooling/empty/两轮/真实ID filter/媒体预算已事前冻结，入口`experiments/20261006_m1_merit/README.md`。保守完整预算24.5–73.6GPU小时未测，低调用已排队候选优先；原型未实现、未GT/GPU，无性能结论。

MERIT33完整source collector/两轮真实ID过滤/V+S/统一评测prototype已实现，authorfull333input/actual36layersourceimage/真实token-contentpool/生产reader CPU PASS；一次独立Rule6代码审查进行中，未GPU/GT。权威软件证据在`runs/20261006_m1_merit/{full_input_preflight,model_cpu_checks,embedding_cpu_checks,reader_cpu_checks}/summary.json`，不作性能结论。

MERIT33一次独立Rule6代码审查PASS，来源`docs/reviews/20261006_m1_merit_code.md`及`runs/20261006_m1_merit/independent_code_review/`。实际合成video PTS→128tokencaption/key→MaxSim/neighbors/insufficient第二轮→sourceID union→当前inputtoken/pixel只读重放通过；真实36层CPU生产reader/current+remote/V+S/clone/KV/模型计数和source成本通过，source不伪造filter文字为事实。same-family provisional，与作者不同，未真实GT/预测分数/指标；实际8Bfixed5 ready，未GPU/性能。

MERIT33 actual8B固定5已在sc474398提交Slurm202，正常排在较低调用192/201之后等待168/186预算；派发前四实验室e611276一致/clean、既有foreign STRAY逐行未变，来源`runs/20261006_m1_merit/machines_before_smoke{,_note}.txt`。唯一独立code与作者输入/科学CPU均PASS；无该候选实际GPU或GT/性能结果。

区间26完整333来源成本已按本机metadata汇总，来源`runs/20261005_m1_interval_witness/source_cost_audit/summary.json`；原获取成本保留、完整部署/墙钟待配对结束后核对。Slurm168仍在读取，未主GT/性能裁定。

**2026-10-03 camera-ready 排版修复完成**：TRIAGE（5081）和 HateLens（5097）已修复通知中的页边界越界，
两篇完整 PDF 均通过 aclpubcheck，并已推送至各自 Overleaf 项目。原稿位置见 `paper/README.md`，
验证记录及可提交 PDF 见 `runs/20261003_camera_ready/validation.json`。会议系统尚需上传修正版。

**2026-10-02 M1 自主迭代进行中（2026-10-03 更新）**：用户要求修改第一个模块，
并建立涨点机制。入口 `experiments/20261002_m1_iteration/README.md`。
累计归档27个候选：Grounder、Selector、Attributor、Eraser、Factorizer、Contraster、视觉对比、Amplifier、Recycler、Integrator、Reinforcer、Projector、Highlighter、Stabilizer、Preserver、Explorer、Latents、Acoustic、Tree、Lattice、QuoteGraph、TTF、RoTE、Program、OTT性能或机制未过门；Marginalizer、Allocator方案STOP。
最近完成Eraser实际删除：HateMM ROC/PR/within .878392/.618500/.619622，
HCS .672767/.615419/.506248，within各下降约.131，原始排序也下降；完整333基线精确复现。
来源 `runs/20261003_m1_eraser/r1_main_decoded/erase/metrics.json`，详情归档README。
Factorizer完整三臂也未过门：HateMM .894802/.675287/.749240，HCS .704883/.671429/.567329；
HCS within−.0700，普通掩码对照接近基线，来源 `runs/20261003_m1_factorizer/r1_main_decoded/factor/metrics.json`。
Contraster完整结果也无有效提升：within+.0001/+.0002，13939分支全选layer2；
来源 `runs/20261003_m1_contraster/r1_main_decoded/contrast/metrics.json`，已归档。
第八候选视觉对比完整333完成：HateMM .892394/.680132/.770392，HCS .724669/.672273/.648014；
within+.01961/+.01066，但HMM PR−.01410，未晋级。
来源 `runs/20261003_m1_visual_contrast/r1_main_decoded/contrast/metrics.json`；
四项缓存对照完成：HCS支持窗口匹配，HMM打乱不降，尚不能作双语料定位机制。
R2局部扰动完整333完成：HateMM .895698/.689917/.753746，HCS .719246/.671060/.630659；
无任一主指标+.01，visual原始排序两语料下降，耗时44.34min，约原读取4.82倍。
来源 `runs/20261003_m1_visual_contrast/r2_main_decoded/contrast/metrics.json`，此族已归档；
入口 `archive/experiments/20261003_m1_visual_contrast/README.md`，保留R1最佳数字及失败对照。
第九候选Allocator因目标视频任务已有SHAP使用在方案审查STOP，未实施/未跑GPU。
第十候选Integrator R1完整333三臂完成：HateMM .891985/.681604/.766819，HCS .709646/.670246/.636054；
HMM within+.01604但PR-.01263，HCS ROC-.00718，未晋级。来源 `runs/20261003_m1_integrator/r1_main_decoded/future/metrics.json`。
原始visual排序两语料下降；HMM两个raw排序未变的case贡献.01476，不能解释为新定位证据。
R2仅开放未来text keys，完整333完成：HateMM .892960/.686597/.774351，HCS .708410/.664196/.640054；
HMM within+.02357，但pooled仍退化；HCS visual原始排序+.018未传递到双分支结果。
来源 `runs/20261003_m1_integrator/r2_main_decoded/future/metrics.json`。
R3只用新视觉+原语音，完整缓存分支实验完成：HateMM .895125/.693457/.774319，HCS .708136/.664223/.642109；
来源 `runs/20261003_m1_integrator/r3_main_decoded/future/metrics.json`。HMM pooled恢复但HCS仍未过门。
R4最后修订完整333：HateMM .896931/.696579/.769990，HCS .708595/.664496/.635892；
within+.019208/-.001457，HCS pooled仍退化，初版+3修订已用完，此族归档为第12项。
来源 `runs/20261003_m1_integrator/r4_main_decoded/future/metrics.json`，入口 `archive/experiments/20261003_m1_integrator/README.md`。
第十一候选Amplifier完整333完成：HateMM .893032/.685114/.756861，HCS .712161/.669913/.628277；
无任一主指标+.01，HMM PR下降，归档为第10项。来源 `runs/20261003_m1_amplifier/r1_main_decoded/pai/metrics.json`。
第十二候选Recycler完整333完成：HateMM .896713/.692858/.754383，HCS .718114/.671503/.636422；
within+.003601/-.000927，无主指标+.01，归档为第11项，视觉原始排序也未提升。
来源 `runs/20261003_m1_recycler/r1_main_decoded/recycle/metrics.json`；机制激活不等于有效定位。
第十三候选Reinforcer完整333完成：HateMM .891214/.661409/.750129，HCS .722658/.670072/.636515；
无主指标+.01，HMM PR−.032826，归档为第13项；来源 `runs/20261003_m1_reinforcer/r1_main_decoded/full/metrics.json`。
第十四候选Projector完整333完成：HateMM .896986/.694111/.750851，HCS .717685/.671516/.637883；
within仅+.000069/+.000534，归档为第14项；来源 `runs/20261003_m1_projector/r1_main_decoded/project/metrics.json`。
第十五候选Highlighter完整333完成：HateMM .897078/.694292/.754667，HCS .716890/.671082/.637897；
within仅+.003885/+.000548，无主指标+.01，归档为第15项。来源 `runs/20261003_m1_highlighter/r1_main_decoded/highlight/metrics.json`。
第十六候选Stabilizer完整333完成：HateMM .897011/.694135/.751389，HCS .715720/.670317/.638519；
within仅+.000607/+.001170，无主指标+.01，归档为第16项。来源 `runs/20261003_m1_stabilizer/r1_main_decoded/stable/metrics.json`。
第十七候选Preserver完整333完成：HateMM .895610/.689651/.752658，HCS .715189/.672282/.629401；
无主指标+.01，原始visual/max排序两语料下降，归档为第17项。来源 `runs/20261003_m1_preserver/r1_main_decoded/preserve/metrics.json`。
第十八候选Explorer已用完三次修订并归档；R1为用户认可的正向进展，R4 pooled恢复但HMM within仍差.000873未过事前门。权威结果与去向见页首及`archive/experiments/20261003_m1_explorer/README.md`。
运行环境更新：实验室四机启用了Slurm-only GPU访问策略，普通SSH会话访问nvidiactl被EPERM拒绝；使用qian_pilot的local-主机名分区。当前任务不更新Overleaf。

**累计二十个归档小结（规则11，不超过10行）**：
- 最近五项为Stabilizer、Preserver、Explorer、Latents、Acoustic；尚无完整双语料性能与机制过门版本。
- Explorer R4 within+.009127/+.015233，HMM仍低于事前双语料.01门，初版+三修订已用完。
- Acoustic两语料within均有小于.01的正向趋势，但HMM PR下降超过噪声；原始speech子集不能替代主门。
- 两者权威指标与成本入口见本页页首及归档README；不宣称归档等于目标解决。
- 接下来运行完整语义聚类树获取，检验层级/语义选择对照及真实叶观测，不恢复Explorer第五版。
- 当前仍为r6_bma，全部development-selected，零标签/评测协议/Overleaf不变。

**累计十五个归档小结（规则11，不超过10行）**：
- 最近五项为Recycler、Integrator、Reinforcer、Projector、Highlighter；未找到通过双语料性能和机制门的版本。
- Integrator多轮只在HateMM有定位提升，HCS pooled退化；其允许的3次修订已用完。
- 这五项的最后一项Highlighter within仅+.003885/+.000548，原始max排序两语料均下降。
- 来源 `runs/20261003_m1_highlighter/r1_main_decoded/highlight/metrics.json`；无新增机制结论。
- 累计双语料within较强的视觉对比R1仍因HMM PR下降与机制对照失败而未采用。
- 继续Stabilizer及Preserver；当前r6不变，全部development-selected，不更新Overleaf。

**累计十个归档小结（规则11，不超过10行）**：
- 后五项覆盖内部层间对比、像素扰动对比、图像注意力增强、前缀隔离；SHAP迁移因已有目标任务方法STOP。
- 双语料within同时有幅度的最佳已归档版本仍是视觉对比R1：+.01961/+.01066，但HateMM PR−.01410，未过门。
- 来源 `runs/20261003_m1_visual_contrast/r1_main_decoded/contrast/metrics.json`；它的HMM匹配对照未支持定位解释。
- Integrator R2保留作分支修订；它的HCS视觉排序收益尚未传到双分支输出。
- 接下来验证保留原语音的分支修订与VAR注意力重分配；当前方法仍未替换，全部development-selected。

**五个候选小结（规则11，不超过10行）**：
- 尝试了查询注意力限制、选择注意力头、缓存值归因、实际删除；双假设因已有方法STOP。
- 完整实验都复现原生基线；没有一个达到任一最终指标+.01的保留门。
- 其中最接近原方法的主方案是Grounder late：HateMM .897570/.695834/.750171；
  HCS .716291/.670781/.637249，来源 `runs/20261002_m1_grounder/r1_full_decoded/late/metrics.json`。
- 梯度归因和实际删除的原始窗口排序已下降，不能把下游拟合当作唯一原因。
- 继续编码阶段隔离与模型层间读出；当前方法、论文和Overleaf不变，全部development-selected。

**2026-10-02 可修正全局先验实验完成，负结果归档**：用户授权的共享随机偏差机制已实现、
通过独立方案/代码审查、解析积分与数值精度检查，并跑完 full / independent / no-global 三臂。
匹配旧 Reader 上，full 的 ROC / PR / within 为 HateMM **.5693 / .3603 / .7134**，
HCS **.5139 / .4895 / .6324**（`runs/20261002_revisable_prior/r1_full_px/metrics.json`）；
相对 Append+r6 没有任一指标提高 .01，within −.0506 / −.0047，按规则 9 归档。
共享偏差本身保留了强视频判别信息，分离后反而破坏视频排序；允许修正不等于可靠纠错。
完整对照、错误案例、成本与去向见 `archive/experiments/20261002_revisable_prior/README.md`。
新增 MLLM/GPU 开销为零；当前 r6、论文和 Overleaf 不变。development-selected，旧缓存试验。

**2026-10-02 全局裁定的案例分析完成**：见 `experiments/20261002_verdict_analysis/README.md`。
对匹配 Reader 缓存重跑当前 r6、分析改善/退化案例并做保持原始窗口排序的平移对照后，
不支持把加入模型自己的 Yes/No 描述为稳定的定位收益；部分变化来自分数水平与下游拟合的交互。
主语料仍是旧 Reader 家族，最新 Reader 的该消融缺口保留。development-selected；方法与论文未改。

## 当前方法：r6_bma（2026-09-27，K2 第 6 轮通过后替换 r3_m2；development-selected）

r6_bma = r3_m2（用户 2026-09-27 定的默认方法）去掉时序层里以秒设定的常数，其余不变。
- M1 读取，与 SPVL-r2 相同。Qwen3-VL-8B 先读共享前缀（规则 + 20 帧 + 整段转录），给出整段裁定，再过立场轮，然后每个 8 秒窗读画面、语音两个隔离分支。
- M2 读数变证据。每个模态的读数先换成语料内排名的正态分数，再由 EM 估"违规 / 非违规"两类读数分布。
- M3 时序。每个模态一条链，任一条链处在违规状态即算违规。最短段 = 两个读数窗（形状 4 由读取网格推出，不是选的）。平均段长不再设定，在每个视频内对 [两窗, 视频长度] 按长度均匀先验积分掉。
- M4 组合。整段分 = 裁定 + 窗均值，不做校准（用户 2026-10-07 去掉了校准）；帧分 = 整段分 + 视频内居中秩。`--arm full` 输出区间。
- 代码：`experiments/20260926_twolevel/twolevel_r2.py --noleak --transform nscore --key raw --duration bma --bma-prior length --min-windows 2 --bma-grid 6 --arm m2`，读数 `runs/20260926_glr/base_gridA`。最终运行与消融见该 README §20。

结果（test，4 fps；pooled ROC / pooled PR / within）：

| 方法 | HateMM | HateClipSeg | DeHate（external，1151 视频） |
|---|---|---|---|
| **r6_bma**（`runs/20260926_twolevel/final_rawkey/metrics.json`；DeHate `runs/20260927_dehate_external/r6_rawkey/metrics.json`；2026-10-25 改：此行原为带校准的旧版本） | .8955 / .6883 / .7508 | .7137 / .6666 / .6373 | .6994 / .1568 / .6431 |
| r3_m2（用户定的默认，`runs/20260926_twolevel/r3_m2/metrics.json`；DeHate `runs/20260927_dehate_external/r3_m2/metrics.json`） | .8971 / .6953 / .7525 | .7168 / .6705 / .6397 | .7009 / .1578 / .6539 |
| SPVL-r2 + 时长先验（`runs/20260926_glr/infer/base_gridA_d80/metrics.json`） | .8956 / .6888 / .7546 | .7136 / .6671 / .6364 | .6996 / .1570 / .6364 |
| SPVL-r2（`runs/20260926_glr/infer/base_gridA_spvlr2/metrics.json`） | .8952 / .6867 / .6800 | .7134 / .6667 / .6101 | .6993 / .1570 / .6406 |
| T3AL 重跑，零标签 | .6091 / .3096 / .5068 | .6246 / .5645 / .5003 | 未跑 |
| ZS-ImageBind，零标签（DeHate `runs/20260927_dehate_external/zs_imagebind/metrics.json`） | .5928 / .3108 / .5343 | .5917 / .5495 / .5241 | .5538 / .0962 / .5131 |
| MultiHateLoc，视频级标签 | .7618 / .5188 / .6108 | .5056 / .4885 / .4996 | .6102 / .1289 / .5420 |
| Fed-WSVAD 3 clients，视频级标签（DeHate `runs/20260927_dehate_external/weaksup/metrics.json`，3 seed 均值） | — | — | .7007 / .1752 / .5055 |

- r6_bma 相对 r3_m2：六个数都在噪声内；8 个 MLLM 上 within 两语料都 8/8 不低于 r3（`experiments/20260926_twolevel/README.md` §19.3）。DeHate within 低 .011（external，不作门）。
- DeHate 是 external validation（`experiments/20260927_dehate_external/README.md`）：within 比所有 baseline 高 .10 以上；pooled ROC 与 Fed-WSVAD 持平；pooled PR 低 .017。
- 最终运行与消融（`experiments/20260926_twolevel/README.md` §20.1，区间为按视频的配对 bootstrap）。
  - 去掉时间耦合 within −.114 / −.057，两语料都过 .01；视频项、within 项也过。最短长度（−.030 / −.009）、分模态 OR（−.007 / −.043）、校准 key（pooled −.002 到 −.006）都只在一个语料或都不到 .01。
  - 正态分数：去掉反而 +.011 / +.011（区间含 0）。是否在 r6 下仍需要，未查；要查需另起一轮声明（8 个 MLLM，CPU 约 20 分钟）。
  - 对最佳高斯平滑（σ 8 秒）：HateMM +.063（区间不含 0），HCS +.006，DeHate −.004。
- 三语料 error analysis：`experiments/20260927_error_analysis/README.md`。
- 最终 novelty 复查（K6）：`docs/reviews/20260927_final_novelty_review.md`。整体对仇恨视频是新的，但每个部件都有近邻工作。
  - 可写的贡献：M1 整体；模型外、无标签、以读数窗为单位的显式时长时序层（去耦合 within −.11 / −.06）；8 个 MLLM 上都有效；DeHate within 超过弱监督 baseline。
  - 不能写成贡献：M2 正态分数、M4 校准与组合、隔离 / 前缀缓存、双分支、转录语境；也不能写"比平滑好"（HCS 只高于最佳高斯 .006–.009）。
  - 论文前的缺口（该文档 §8）：同 backbone 的 training-free 对照（规则 14f）；M1 各部件在最终读数上重测；逐条核对引文。

## 2026-09-27 自主迭代：concern 清单（用户要求全部解决后停止）

**截至 2026-09-28：解决 K1、K2；部分解决 K6；K3、K4、K5、K7 未解决。**09-27 我用"关闭 = 过门，或按声明做完并写明证据"这个自定标准报了"全部关闭"并停了循环，这不等于用户要的"解决"，是错误的汇报。只有通过声明的门才算解决。每项的门在各自实验 README 里先声明后运行。

**待用户裁定（评测协议）**：HCS 的 GT 用 6 维片段标签里任一非正常维度（仇恨 + 4 类其它冒犯内容），测的是"冒犯内容"定位，不是仇恨定位；测试集 51 / 104 个正例视频只有非仇恨的冒犯内容（`experiments/20260927_dvd/README.md` §9.3，`hcs_strict.py`）。是否改成只算仇恨维度由用户决定；改了则全表 HCS 数字重算，DVD（裁定 + T）可按声明的门重跑。

**2026-09-28 条件不变时的上限分析**（`experiments/20260928_headroom/README.md`，读 GT，只做分析）：
- 整段层（K3）：若整段判断完全分开仇恨 / 非仇恨视频，HateMM +.029 / +.041、HCS +.034 / +.015，够过门。更正 09-27 的说法：并非任何整段层改动都过不了门。
  - 但用真实标签在现有读数上（含 DVD 的 T / E / A）训练整段分，HateMM、HCS 都不如现方法（视频 AUC .883 对 .927，.766 对 .803）。
  - 缺的信息不在现有读数里。
- 视频内（K4 / K5）：用真实标签在现有读数加方法输出上训练，最多 HateMM +.015（区间含 0），HCS 不涨；短仇恨子集也不涨。这是弱估计（84–215 个视频、简单模型、没有按时间序列建模），不能说明 within 已到现有读数的上限。
- 画面（K7）：只用画面读数比只用语音低 .045 / .038；每窗补一帧不增加可学到的信息。
- 结论：这些拟合没有在现有读数上找到更好的组合，但样本小、模型简单。它不能证明后续方法已到顶，也不能说只有换读数才行。（2026-09-28 更正：原写法说这几项必须靠新的信息来源。）
- 8 秒窗的粒度本身不限制定位：把每窗的真实仇恨比例当作读数，within 为 .954 / .986，短仇恨子集也一样，所以短仇恨定位差不是因为窗太粗。这是把真实标签当输入，不是方法的上限。（2026-09-28 更正：原写法据此说"差距来自每窗读得准不准"，把读数有误差当成了要去掉的问题。读数有误差正是后续方法要处理的前提。）
- 多个 MLLM 一起读能加信息（HateMM within +.03，HCS PR +.02），但读取成本 6–10 倍，而且规则 14(e) 不允许方法里有 ensemble，要走须用户改规则。
- Codex（gpt-6-astra）咨询，记录在 `docs/reviews/20260928_codex_mechanism_review.md`。它的第一个提议是按字幕是否连贯决定时间耦合，数据检查不支持：字幕连贯几乎不能预测相邻两窗标签是否相同，在读数之外只加 +.002 / +.008 AUC，区间含 0（`experiments/20260928_headroom/README.md` "Codex consultation" 节）。第二个提议是从当前方法蒸馏一个稠密小模型，未测。
- Codex 第二轮（`docs/reviews/20260928_codex_mechanism_review_round2.md`）：
  - 撤回蒸馏提议，只留一个小试验：每个窗分支的后几层只看本窗内容，不再看整片裁定和别的窗。
  - 缓存检查不支持这个试验的前提：把少上下文的读数混进全上下文读数，窗级 within 最多 +.003；去掉整片裁定 HCS −.020（`experiments/20260928_headroom/README.md` "Codex consultation, round 2" 节）。
  - 它的结论：现有约束下没有高把握的路。最值得放开的约束是允许少量片段级标注去训练读取模型（区分"提到群体"和"攻击群体"），但这就不再是 label-free。

**2026-09-28 推理部分的三个改写（用户方向：不掉分即可，目的是让 M2–M4 不那么简陋；`experiments/20260928_infer/README.md`，CPU，缓存读数）：三个都没过"消融可见"的门，`r6_bma` 不变。**
- 按读取条件分组估证据（画面读数按窗内有没有自己的帧，语音读数按词数）：六个数都在噪声内（within +.0003 / −.0024），打乱分组的对照一样。分组后的两类分布只差一点，改不了视频内排序。不采用。
- 三层读数（无话题 / 有话题无攻击 / 攻击，攻击嵌在话题里）：前置检查不成立，高话题段（中位 2 窗）比仇恨段（4 / 3 窗）短，34–43% 的仇恨段起点不在话题段里。仍跑了一次：HateMM within −.063（区间不含 0）。EM 把中间层放到 0 附近，证据斜率 3.8 → 9.9，一半的格被判成"有话题无攻击"。关闭。
- 两模态共享段边界、各自状态：HateMM +.008、HCS −.0075，区间都含 0，pooled 不变。介于独立链和共用链之间，没有可显示的作用。不采用。
- 代码：`twolevel_r2.py` 的链改成按相位描述（`KINDS`），默认参数下精确复现 `final_m2`。
- DeHate（external，2026-09-29，uoa-lab3 跑，结果已回传 `runs/20260928_infer/dehate/`，README §10.1）：相对 r6_bma 的 .7011 / .1582 / .6431，分组证据 within +.0013（打乱对照 +.0009）、共享边界 +.0058 [−.007, +.019]、三层 −.0163；pooled 都在 ±.0003 内。三个语料同一结论。
- M1 的两个消融在 DeHate（2026-09-29，uoa-lab2 跑，已回传 `runs/20260928_infer/dehate/{reads_joint,reads_seq,m1_joint,m1_seq,analysis_m1}`，README §11.1）：相对 r6_bma 的 .7011 / .1582 / .6431，**每窗一个联合分支** .7031 / .1565 / .6700（within +.027 [−.001, +.056]），**分支按顺序互相可见** .6859 / .1554 / .6123（within −.031 [−.060, −.001]，pooled ROC −.015）。联合 vs 双分支的 within 差在三个语料上是 HateMM +.002、HCS −.028、DeHate +.027：双分支不是稳定收益，只有 HCS 支持，rule 14g 下本来就不是可写的部件；分支可见在 DeHate 掉分，主语料的旧测量是 −.014 / +.011（更正：此前报的 −.034 / −.009 把 SPVL 第 1 轮的因果掩码臂错对到 r2 基线）。方法不变，双分支去留待用户裁定。
- 全部 leave-one-out 消融在 DeHate（2026-09-29，uoa-lab2，已回传 `runs/20260928_infer/dehate/`，README §12.1；相对 r6_bma 的 .7011 / .1582 / .6431，within）：区间不含 0 的有视频项（pooled ROC −.150）、视频内项（−.143）、整段转录（−.049，pooled ROC −.078）、固定 8 秒窗对 ASR 段（−.065）、分支隔离（−.031）；时序层各部件方向与主语料相同但区间含 0：耦合 −.021、最短两窗 −.016、EM 证据 −.014、分模态 OR −.013、立场轮 −.010；反向的两项：正态分数在 DeHate 有用（去掉 −.010，主语料 +.011）、固定 80 秒比按视频积分高 .011；帧在 DeHate 几乎无用（−.003，主语料 −.060 / −.109），联合分支比双分支高 .027。主语料读取消融用的是 9 月 10 日 spvl.py 的旧读数（旧 ASR 加载器）套 r3 时序层，DeHate 用当前脚本重读，去掉的东西相同、运行不同。方法不变。
- 结论与上限分析一致：在现有读数上改组合方式，within 的变化小于噪声下限；把证据估得比读数该有的更强，就掉分。更复杂的推理写得出来，但消融里看不见，就不能作为贡献写。

**2026-09-30 按视频的模态门控（用户任务：画面和语音合成一个机制，无标签、无超参地适应每个语料，达到各语料最优配置即可；`experiments/20260928_infer/README.md` §15，uoa-lab2）：判定过了，是否替换 r6_bma 待用户裁定。**
- 机制：每个模态的链按该模态单独的整片裁定做门（画面链 ← 只有帧的前缀的裁定，语音链 ← 只有转录的前缀的裁定），门 = 该裁定经一维两高斯混合校准的"违规"概率，融合时 P(hate_t) = 1 − Π_m (1 − γ_m · P_m)。EM 不变。每个视频多两次前缀编码（读取时间约 2–2.5 倍），不加窗分支。
- within（当前读数家族）：双分支 OR .7508 / .6373 / .6431；联合分支 .7607 / .5824 / .6700；只语音 .7378 / .5781 / .6525；只画面 .6766 / .5795 / .5673；**门控 .7513 / .6325 / .6638**，离各语料最优 −.009 / −.005 / −.006，pooled 变化 ≤ .001。单侧门控各偏一边（只门画面：.7397 / .6375 / .6601；只门语音：.7599 / .6303 / .6361），对称的两侧门控是唯一不需按语料选的版本。
- 限制：门不能按视频判断 OR 和只语音谁更好（ROC .40 / .53 / .51），起作用的是软加权；按视频的上限 .778 / .676 / .717 远高于此。去掉门在主语料的代价 −.0005 / +.005，rule 14g 下不能作为部件写；主语料的三套新读数在 `runs/20260928_infer/main/reads_{joint,noctx,noframes}`。

| # | concern | 做法 | 状态 |
|---|---|---|---|
| K1 | 默认方法换成 r3_m2 | 更新 STATUS、`CLAUDE.md` 项目条 | 已解决（2026-09-27） |
| K2 | 时序模块里人为设秒（平均 80 秒、形状 4） | 段长不再以秒设定：最短 = 两个读数窗（由读取网格决定），平均段长在 [两窗, 视频长度] 上积分掉 | **已解决，第 6 轮通过**（2026-09-27）。第 4 轮（对数均匀先验）8 个 MLLM 里 HateMM 只有 4/8；第 5 轮（全语料共用）HCS within −.0103，且画面链停在网格上限；第 6 轮（长度均匀先验）四条全过：不掉分、去耦合 −.114 / −.057、MLLM 8/8 与 8/8、网格一致。r6_bma 成为当前方法。代价：最短长度在此先验下只值 .030 / .009；DeHate within −.011。`experiments/20260926_twolevel/README.md` §16–§19 |
| K3 | 整段判断误报：非仇恨视频 49–67% 判违规；DeHate PR 低于 Fed-WSVAD；区间精度 .115 | 按仇恨定义拆开整段判断（针对受保护群体 T / 说话人认同 E），在视频层做合取（DVD） | **未解决**（DVD 一轮未过门，2026-09-27）。HCS pooled ROC −.022、PR −.033。原因：HCS 的 GT 把非仇恨的冒犯内容也算正例，测试集 104 个正例视频里 51 个没有仇恨片段，T 对其中 26% 答否。DeHate +.012 / +.028；只用裁定 + T 为 +.035 / +.038，超过 Fed-WSVAD。HCS 只算仇恨类（诊断，不是协议）+.018 / +.008。E 不起作用。`experiments/20260927_dvd/README.md` §9 |
| K4 | 窗级话题混淆：提到群体的效应 ≥ 真实标签；视频内远处误报 | 用 K3 得到的定义条件去问窗 | **未解决**（这轮没有新尝试；09-28 上限分析：现有读数加标签也不超过现方法）。之前 8 个方向都已按轮数归档；用 test 标签在全部窗级输出（含隐藏状态）上拟合分类器也不超过原始读数（TAD §5d）。T 本身是话题问题；E 在视频层也不起作用；逐窗问动作已由 TAD 五类动作做过。`experiments/20260927_error_analysis/README.md` 末节 |
| K5 | 短而稀疏的仇恨 within 弱 | 随 K2 检查（覆盖率 < 25% 子集） | **未解决**（只随 K2 检查；时序层解决不了）。每语料 19 个视频：按视频段长 HateMM +.032、HCS −.019，区间都含 0；去掉最短长度或去掉耦合也没有两语料一致更好。同上 |
| K6 | 故事：r3_m2 = 默认机制 + 补丁 | K2 去掉秒常数；K3 提供新机制；最终 novelty 复查 | **部分解决**。秒常数已去掉（K2）。K3 没有带来新机制（DVD 未过门）。最终复查定了可写与不可写的贡献，并按"任务挑战 → 模块 → 消融"给出故事骨架：上下文依赖 → M1；仇恨持续、无标签也不调宽度 → M3；pooled 指标主要反映视频排序 → M4 + 报 within；多次调用成本 → M1 的共享前缀。`docs/reviews/20260927_final_novelty_review.md` |
| K7 | 画面分支弱于语音 | 在已有每窗一帧读数上用 r3 组合复查（CPU） | **未解决**（每窗补一帧未过门）。每窗补一帧：HCS within +.016、PR +.013；HateMM within +.006、PR −.006。门要求两语料 within +.01 且 pooled 不掉。`experiments/20260926_twolevel/README.md` §17.1 |

## 前一方法：SPVL-r2（2026-09-10 晋级，development-selected）

`experiments/20260910_spvl/README.md`。范式：stance-conditioned evidence localization。Qwen3-VL-8B 两次前向 / 视频：(1) 公共前缀 = 规则 + 20 帧带时间戳 + 整段 Whisper 转录带时间戳，读整视频裁定 log-odds；(2) 模型自己的裁定接进前缀，每个 8 秒窗一个画面分支和一个语音分支（"这一窗是否是违规内容所在片段"），分支之间用 block-diagonal mask 隔离，窗口分 = 两分支最大值；帧分 = (裁定 + 逐窗均值) + 视频内中心化秩残差。零训练、零标签；预处理只有 Whisper 和抽帧；去掉了 v6 的 CLIP、Vid-Group、ImageBind 和十几次文本调用。

## 最新权威结果（test，4 fps；pooled ROC / pooled PR / within-video macro ROC，三项并列主指标）

| 方法 | HateMM | HateClipSeg |
|---|---|---|
| **SPVL-r2**（`runs/20260910_spvl/full2_dual_evid_stance/metrics_izv_plus_mean_rrank.json`） | **.8919 / .6831 / .6976** | **.7119 / .6664 / .6001** |
| SPVL-r2 + 每窗一帧（`full3_dual_evid_stance_w8/metrics_izv_plus_mean_rrank.json`，5 倍代价） | .8936 / .6786 / .6885 | .7199 / .6798 / .6004 |
| OMSL-v6（前一方法，`runs/20260829_omsl_v6/v6_migrated_seed0_20260909/metrics.json`） | .8507 / .5781 / .6494 | .6692 / .6622 / .5473 |
| MultiHateLoc-DMS 重跑，弱监督（`runs/20260829_omsl_v6/multihateloc_frozen_current4fps_v1_metrics.json`） | .7618 / .5188 / .6108 | .5056 / .4885 / .4996 |
| T3AL 重跑，611 视频（`runs/20260829_omsl_v6/t3al_anchor_s20250819_metrics.json`） | .6091 / .3096 / .5068 | .6246 / .5645 / .5003 |
| ZS-ImageBind 重跑，2026-09-12（`runs/20260912_baselines/zs_imagebind/metrics.json`；HCS 3 个视频无可解码视频流） | .5928 / .3108 / .5343 | .5917 / .5495 / .5241 |

PR 的随机水平 = 帧正例率：HateMM .242、HateClipSeg .473。within 只在正负帧都有的视频上算：HateMM 84 / 215，HCS 99 / 118。晋级门（相对 v6，噪声下限 pooled .005 / within .01）：HateMM +.041 / +.105 / +.048，HCS +.043 / +.004 / +.053，全过。消融表 `runs/20260910_spvl/ablation_table.md`；MHC 历史数字见 git 历史。

## 输入与缓存

`data/omsl_v6_inputs/`（约 82M，`PROVENANCE.md`）：manifest、A10 视觉曲线、Qwen3-VL-8B 分块文本 log-odds、ImageBind 音频 embedding、整视频 logit。`data/gt_4fps/`：GT 数组。`data/assets/imagebind/`：ImageBind 权重与缓存的文本锚点。1 fps 时代输出在 `runs/legacy_1fps/`（本机 17G + lab2 回传 51G），2026-08 idea discovery 中间产物在 `runs/legacy_idea_discovery_2026-08/`。lab2 上另有 `results/steward_private/thvl_bench`（23G，THVL-Bench 数据集材料，含加密标签），未回传，留在 lab2。

## 运行任务与监控

HVL（假设–验证闭环，`experiments/20260911_hvl/`）2026-09-11 试运行两轮结束：假设条件化、顺序状态链、相邻窗语境、判定修订全部低于 SPVL-r2（within 子集基线 .693 / .601），机制诊断见其 README §7–§8；按规则 9 归档为负结果，SPVL-r2 仍是当前方法。MLLM family / 尺寸鲁棒性研究（spvl README §11）2026-09-11 04:24 全部完成：7 个模型 × 7 个臂，结果表 `runs/20260910_spvl/mllm_table.md`，解读在 README §11 Results。结论：方法在 7 个 MLLM 上都有效（within 从模型自身的 .62–.64 / .49–.58 提到 .65–.70 / .55–.60），固定窗、M3、帧三个部件在 ≥5/7 模型上方向一致；立场条件化只在 HateMM 上过数；整段转录语境只对 Qwen3-VL 系列和 Gemma 有用。派发记录：2026-09-10 21:00 起并行跑在 uoa-lab3（Qwen3-VL-8B 一致性检查、4B、2B）、uoa-lab2（InternVL3.5-8B、LLaVA-OneVision-7B）、lab-server（Gemma-3-12B）、uoa-campus1（Qwen3-VL-32B，job 16689）、uoa-campus2（Qwen2.5-VL-7B，job 19985）。输出 `runs/20260910_spvl/mllm/<tag>/<arm>/`，汇总 `runs/20260910_spvl/mllm_table.md`。round-3 消融已完成（`runs/20260910_spvl/abl3_*/`）。

## 2026-09-12 这一轮：PWC 负结果 + 机制诊断

**PWC（窗间成对比较，`experiments/20260912_pwc/`）在 E0 被证伪，已归档。** 声明的门是比较的准确率比
`sign(z_i − z_j)` 在两语料都高 ≥5 点；实际 −1.0（HateMM）/ +0.5（HCS）。704 对，
`runs/20260912_pwc/e0b/summary.json`。读出本身没问题：交换一致率 .82–.86、A/B/C 边缘概率无偏好、撤掉转录
掉 .119/.054。所有读出方式（绝对、相对、联合上下文）都落在 .55–.69 同一带内，彼此符号一致率 .71–.83。
结论：视频内排序的上限不是读出方式，是模型能分辨多少（H2 而非 H1）。

顺带零成本否掉的机制：**语境对比**（`z(全局语境) − z(窗单独)`）within .467/.494，对照 `z(全局语境)`
的 .699/.602（`runs/20260910_spvl/mllm/q3vl-8b/{full,winonly}`）。

**机制诊断（PWC README §7c）**：把窗按 GT 标签 × 该窗是否提到目标群体交叉列表，"提到目标群体"值
**+8.1（HateMM）/ +7.0（HCS）** log-odds，"真的是仇恨窗"只值 **+4.3**。冻结 MLLM 的窗级判断主要是
话题检测而不是行为检测。这解释了 PWC 的失败、七个模型同一个 within 天花板、以及视频级强而窗级弱。

**TAD（`experiments/20260912_tad/`）两轮都没过门，已归档。**
- round 1 减掉话题维度：`a − β·t` 在两语料都掉，且随 β 单调下降（HateMM .6926 → .6419 → .6159 → .5749）。
  原因是 topic 单独就能排到 .6567/.5467——提到受保护群体在这两个语料里是正向预测的，减掉等于减信号。
  加法对照（秩和）也掉（.6858/.5811）。用别的视频的 t 作对照，β 中位数塌到 0。
- round 2 五选一言语行为：模型 79.6%/56.0% 的窗答 `attacks`，`unrelated` 18.6%/34.9%，三个豁免选项
  （reports/quotes/condemns）合计只有 1.9%/9.2%。五选一塌回二元，就是话题轴（与 act 读数 Spearman .73/.70）。
  within：actmargin .6800/.5998，与 act 的秩和 .6945/.6076，都在噪声内。
- **oracle 天花板**（真标签监督、按视频分折、out-of-fold，仅诊断）：在 MLLM 各路读数 + 窗形状 +
  ImageBind 音频 + 相邻窗读数上拟合，都打不过不拟合的原始窗分（HateMM .758 vs .742/.731/.744；
  HCS .621 vs .625/.626/.614）。唯一例外 GBT+音频在 HateMM +.035，HCS −.069 不迁移。
  结论：这一族标量特征的组合空间已到顶，伪标签自训练头也被它框住。
- 规则 4 review 的第一个对照（act 臂必须复现 SPVL-r2）抓到 compose 里一个重采样 bug，修好后 act =
  .6926/.6007，与 HVL 同代码路径基线一致。诊断的效应量按计数加权后是 1.15 倍（HateMM）/ 1.47 倍（HCS），
  不是之前写的 1.6–1.9 倍。

**表示层天花板也到顶**（`runs/20260912_tad/e0_hidden/`）：把窗分支读出位置的隐状态（Yes/No 投影丢掉的
那部分）拿去拟合，64/128/256 维分别是 .747/.608、.746/.594、.698/.552，都不如不拟合的 .758/.621。
局限已记：向量读在决策之后，前缀里的预决策表示没探。

**改模型这一族（`experiments/20260912_sdl/` 已归档，`experiments/20260912_nga/` 进行中）**

冻结模型的读出、特征组合、表示三条路都封死之后，唯一没试的杠杆是改模型本身。用模型自己的整视频裁定当
伪标签（零人工标注，与 T3AL 同属 test-time adaptation），rank-8 LoRA 只训语言层注意力投影，前缀 no-grad
且关适配器，推理与训练一致。

| 轮次 | 目标 | HateMM within | HCS within | 失败机制 |
|---|---|---|---|---|
| 冻结基线（同代码路径） | — | .6968 | .6020 | — |
| SDL r1 | MIL + 保留立场轮 | .5026 | .5091 | 立场轮把袋标签泄露给每个窗分支，学成按伪标签整体平移（伪负 −17.67 / 伪正 +1.09） |
| SDL r2 | 去立场轮，BCE | 中止 | 中止 | 冻结模型已满足袋约束且 log-odds 饱和到 ±15，损失 0.000–0.03，无梯度 |
| SDL r3 | hinge on raw log-odds | .5092 | .5337 | "只有一个窗为正"是假约束（仇恨占比中位 .24/.47），判正率 45.8%→12.3%，曲线被压平 |
| NGA r1 | 只约束伪负视频 | .6787 | .5875 | 可用整体压低满足，均值 −22.6，标准差 4.46→1.33 |
| NGA r2 | + 正例锚定（0.1） | .6812 | .5996 | 锚定修好压缩（标准差 4.40/5.50、判正率 48.2%/50.8%、Spearman .95），但模型几乎不动 |
| NGA r3 | 锚定 0.03（声明的扫描） | .6723 | .6009 | 三个锚定值都在基线下 / 噪声内，无趋势 |

**NGA 三轮用完未过门，已归档；整个"改模型"方向结束。**合并结论：模型自己产生的视频级伪标签
不足以教会它"视频里哪一段是仇恨的"。三种用法各自因不同且已诊断的原因失败——标签泄露进被监督者的
上下文、正例侧袋约束在数据上为假、只用负例侧可被整体压低满足；三处同时修好之后，剩下的监督量是
333 个视频里的 79 个（HCS 只有 10 个），模型不动。

**最后一个诊断：预决策的前缀表示也没有信息**（`runs/20260912_tad/prefix_probe/`）。用真标签拟合模型在
整视频前缀里对每个窗画面的上下文编码：.6568/.5042（64 维逻辑回归）、.6067/.5178（128 维 GBT），而同一批
窗上不拟合的冻结读数是 .7303/.6143。**比决策本身更差**，在画面承载的 HCS 上也是。所以视频内排序不是被
Yes/No 投影丢掉的，它一开始就不在表示里。局限：只定位了图像 token，转录行的映射没建。

规则 4 的三次 proposal review 全部放行，并抓到多个实现问题（compose 重采样 bug、适配器作用域不一致、
mean-pool 对照训反、稀疏系数被隐式放大、`--only-within-defined` 用 GT 选训练集违反规则 10），均已修复。

**新增 secondary 评测**（用户裁定 2026-09-12）：`data/gt_4fps_hate_only/HateClipSeg.npz`，只取 Hateful 这
一类（base rate .198 vs 主表 .471，含正负帧的视频 51 vs 99）。主表不变，只作并列诊断。

SPVL-r2 在两个口径下（`runs/20260910_spvl/full2_dual_evid_stance/metrics_izv_plus_mean_rrank{,__hate_only}.json`）：

| GT 口径 | pooled ROC | pooled PR | 随机水平 | within | n |
|---|---|---|---|---|---|
| 主表（offensive 并集） | .7119 | .6664 | .473 | .6001 | 99 |
| 只取 Hateful | **.7774** | .4323 | .200 | **.6236** | 51 |

PR 对随机水平的倍数：1.41 → **2.16**。口径对齐后三项全部变好，说明主表上 HCS 的数字被标签定义压低，
这一点现在有量化依据。

## 2026-09-12 收口：范式边界已测定，等用户裁定范围

一天内五个候选（PWC、TAD×2、SDL×3、NGA×3）全部归档为负结果，但它们合起来测定了一条边界：

**冻结 Qwen3-VL-8B 在 8 秒窗粒度上的视频内定位能力是窗级 .758 / .621（帧级 within .6968 / .6020），
下游任何东西都突破不了它。** 依据：
- 换读出（相对 / 绝对 / 联合上下文）全落在同一个 .55–.69 准确率带；
- **用真标签**拟合所有缓存特征（读数、窗形状、ImageBind 音频、相邻窗）打不过不拟合的读数；
- **用真标签**拟合分支隐状态（决策之后）打不过；
- **用真标签**拟合前缀视觉表示（决策之前）更差；
- 零标注的视频级自监督适配（六轮）全部低于基线。

**提问形式也全部试完**（`experiments/20260912_bnd/`，已归档）：问"违规内容是不是从这一窗开始/结束"，
begin .6466/.5605、积分成的状态 .6146/.5265、与 act 的秩和 .6956/.5949，都低于 act 的 .7581/.6212。
它是独立测量（与 act 读数 Spearman .644/.731，未退化），模型也有一点起点感（begin 的最大值落在第一个
GT 正窗上 22.7%/15.6%，随机约 4–5%），但问变化没能把话题混淆差分掉。

至此，冻结模型上六种提问形式（绝对、相对、减话题、五选一行为、问变化、反事实排除）+ 四道真标签天花板
（特征组合、决策后隐状态、决策前前缀表示）+ 六轮零标注适配，全部测完。

**2026-09-12 傍晚补充：上面那句"天花板"是在三个未被动过的常量下测的**——冻结模型、固定 8 秒网格、
全局共享 prefix。当天晚些时候的诊断（`archive/experiments/20260912_cva/` §1(b)，输出
`runs/20260912_cva/diag/frame_coverage.txt`）说明第三个常量本身有问题：20 帧共享 prefix 下，
**HateMM 24.2%、HCS 34.1% 的窗口一帧都没有**，而视觉分支在同一批视频内配对比较时，在**没有帧**的窗口上
排序反而更好（.5663 → .7251，.5417 → .5622）。它和语音分支的视频内 Spearman 只有 +.111 / +.176，
不是在抄语音分支。所以 .758 / .621 是这个决策网格的上界，不是模型的上界。这条诊断至今没有被任何候选解决。

### CVA（反事实归因，第 6 个归档候选）

`archive/experiments/20260912_cva/`。用整片判断的差分给区间打分：`s_i = z_video − z_excl(i)`，
`z_excl(i)` 是同一个整片问题、但要求模型忽略区间 i。规则 4 放行（检索确认 LOO/occlusion 归因在文献里只有
LLM 文本上下文归因、对已训练分类器的事后解释、弱监督 VAD 的训练期正则三种用法），规则 6 code review 干净。

E0（`runs/20260912_cva/e0/metrics_izv_plus_mean_rrank.json`，一次运行，333 视频 0 错误）：
HateMM `.8834 / .6572 / .6747`，HCS `.6724 / .6215 / .5779`。六项全部低于 SPVL-r2，规则 9 归档。
代价预测兑现：HateMM 186 s、HCS 173 s，读数约为 SPVL-r2 的一半。

三条有信息量的对照：
- 打乱对照（视频内置换 s）掉到 .5079 / .5143 —— 模型**确实**按被排除的区间响应，机制不是虚构的，
  只是比直接问窗口弱（.7183 / .5908 对 .7563 / .6190）。
- `rank(s) == rank(−z_excl)` 在 **100%** 的视频上成立。视频内 `z_video` 是常数，而残差本来就是视频内秩，
  所以减掉一个视频内常数**对 within 指标是空操作**。提案 §2 承诺要抵消的那一项，在 CVA 写出来之前就已经
  被秩残差抵消掉了。这是提案里的实质错误。抵消论证要有用，被减掉的那一项必须在视频内变化（TAD 减的
  确实在视频内变化，所以它能改变秩——只是改错了方向）。
- `s` 的均值是 +3.57 / +3.98（排除子句本身值约 4 log-odds，与排除哪个区间无关），而视频内标准差只有
  0.70 / 0.51，对比 SPVL-r2 直接读数的 6.20 / 5.69。子句自身效应约为区间效应的六倍。

**需要用户裁定的范围选项**（当前方法仍是 SPVL-r2，SOTA 门是过的）：
1. 放宽标注预算，允许真视频级标签做弱监督（失去 label-free 定位，但 backbone 远强于 MultiHateLoc）；
2. 把 HCS hate-only 口径扶正为主表（今天已建好 GT，口径对齐后三项全部变好）；
3. 加数据集（规则 1 需用户同意）；
4. 换任务粒度，报区间级指标（F1@IoU，从未报过）；
5. 接受经验研究框架（用户 2026-09-12 已明确否决）。

其它待办：
- LELA（GPT-4o-mini）对照在本评测器下重跑（规则 14f）。用户 2026-09-12 裁定：先不做，投稿前再补。
- OMSL-v6 目录保留为对照，下次整理时移入 `archive/experiments/`。

## 2026-09-22：TIL（区间测量的时序推断）—— 错位网格证伪，显式时长先验过门

`experiments/20260922_til/`（规则 4 放行、规则 6 无阻塞，审稿记录 `docs/reviews/20260922_til_proposal_review.md`）。
测量：与 SPVL-r2 相同的逐窗读数，跑在两套 8 秒网格上（A 从 0 秒起，B 从 4 秒起；`runs/20260922_til/gridA`、`gridB`，
lab3 / lab2，各 333 视频 0 错误）。推断：4 秒格上的显式时序模型（区间支撑观测模型 + 以秒计的停留先验，参数零标签）。

结果（`runs/20260922_til/infer/<arm>/metrics.json`，pooled ROC / PR / within）：

| 配置 | HateMM | HateClipSeg |
|---|---|---|
| SPVL-r2（当前方法） | .8919 / .6831 / .6976 | .7119 / .6664 / .6001 |
| **单网格 A + 时长先验 80 s（A1）** | **.8921 / .6840 / .7486** | **.7131 / .6677 / .6247** |
| 双网格 + 区间观测模型 + 先验（A4，候选） | .8920 / .6835 / .7321 | .7129 / .6677 / .6203 |
| 双网格平均 + 先验（A3，零假设） | .8920 / .6836 / .7366 | .7130 / .6677 / .6232 |

- **错位网格被证伪**：A4 − A3 = −.005 / −.003，加第二套网格反而比单网格差（A3 − A1 = −.012 / −.002）。原因：
  半重叠窗口的读数只有 .57 / .63 的 Spearman 一致性，逐窗读数不是窗内内容的稳定函数，没有可反演的边界信息。
  "测量几何 + 观测模型"的范式主张按声明撤回。
- **显式时长先验过晋级门**：within +.051 / +.025，pooled 三项都在噪声内；停留 40–160 s 扫描最差 .7459 / .6210；
  按语料或合并尺度一样；缓存的 8 个 MLLM 上 7 个方向一致（README §6）；去掉先验 −.074 / −.023（规则 14g 过）。
  但按规则 4 情形 (3) 它是纯平滑，不能作为新方法，只能作为 SPVL-r2 的显式部件（规则 3）。是否把
  "SPVL-r2 + 时长先验" 定为当前方法的报数，等用户裁定。
- 对比 HVL：同一个持续性，让模型在上下文里自己维护（状态链）掉 .03 / .04–.07；作为显式先验加在独立读数上涨 .05 / .02。
  这是"模型只做测量、推理放在模型外"这条设计原则目前最强的证据。
- 2026-09-13 的代码审计（四个独立 agent，覆盖 HVL / PWC / TAD / SDL / NGA / BND / CVA 与共享代码）：没有推翻归档结论的
  bug；四条表述待改（帧覆盖线索只在 HateMM 成立；前缀表示探针受因果掩码限制，"排序不在表示里"无证据；隐状态探针误用
  visual 分支，speech 分支 HateMM +.010 到噪声线；SDL/NGA 基线应为无立场路径 .6899 / .5881）。尚未写入上面各节。

## 2026-09-26：ASR 修复、基线重测、平滑对照、GLR 负结果

**ASR bug 修复**（`src/video_inputs.py` `load_asr`）：Whisper 最后一段缺结束时间戳（偶尔也缺开始）时，这一段此前被整段丢掉。
测试集 HateMM 42 条、HCS 95 条转录受影响（例：hate_video_321 在 14 秒之后没有转录）。现在补上：缺开始取上一段的结束，缺结束取
音频时长；`fill_untimed=False` 复现旧行为。SPVL 以来的所有 run 都受影响；`experiments/20260910_spvl/spvl.py` 里的旧副本没改。

**修复后重测**（lab-server，`runs/20260926_glr/base_gridA`，`til_measure.py` 网格 A，代码不变），pooled ROC / pooled PR / within：

| 组合 | HateMM | HateClipSeg | 来源 |
|---|---|---|---|
| SPVL-r2，修复前 | .8919 / .6820 / .6926 | .7129 / .6673 / .6007 | `runs/20260922_til/infer/A0_spvl_replicate/metrics.json` |
| SPVL-r2，修复后 | .8952 / .6867 / .6800 | .7134 / .6667 / .6101 | `runs/20260926_glr/infer/base_gridA_spvlr2/metrics.json` |
| + 时长先验 80 s，修复前 | .8921 / .6840 / .7486 | .7131 / .6677 / .6247 | `runs/20260922_til/infer/A1_gridA_prior80/metrics.json` |
| + 时长先验 80 s，修复后 | .8956 / .6888 / .7546 | .7136 / .6671 / .6364 | `runs/20260926_glr/infer/base_gridA_d80/metrics.json` |

变化都在按视频抽样的噪声内（within 均值的标准误 .028 / .021；规则里 .01 的噪声下限只考虑了换种子，没考虑换视频）。
之后的比较以修复后的数字为基线。

**平滑对照**（`experiments/20260922_til/README.md` §10）：同一批读数上用高斯平滑代替时长先验。σ = 8 s 最好
（within .6877 / .6312），σ ≥ 32 s（与先验时长同量级）比不平滑（.6642 / .6153）还差。先验的涨幅不是线性平滑能给的：
它在证据变化大的地方保留边界，只填弱的空隙。HCS 上最好的高斯只差 .005，HateMM 上差 .067。

**GLR（生成式似然比，`experiments/20260926_glr/`）负结果，已归档。** 思路：不再问模型"这一窗是不是仇恨"，而是比较这一窗
实际说的话在"违规说话人"和"合规说话人"（讨论 / 转述批评 / 粗口但不针对群体）两种条件下的概率，希望话题在两边抵消、只剩行为。
lab-server，333 视频 0 错误，约 12 s / 视频。预先声明的门（窗级 within 相对语音分支 `z_speech`，按视频配对 bootstrap，
两语料 95% 区间都 > 0）主变体和三个扫描变体全部不过：窗级 within .49–.57，`z_speech` 是 .6935 / .6035，差值区间全在 0 以下
（`runs/20260926_glr/analysis/table.txt`）。帧级把语音分支换成它，within 掉 .12–.22 / .05–.08
（`runs/20260926_glr/infer/glr_*/metrics.json`）。不是代码问题（校验通过、窗对齐无误、去掉长度影响后不变）。原因：口语的词
本身很难预测（每 token −5.6 / −6.5 nats），两种说话人条件平均只改 ±.01 nats / token；判断最明确的窗上方向是对的，但差值只有
窗间波动的四分之一左右。它剩下的那点信号在视频之间（视频级 AUC .61–.77），视频内部接近随机。

当前方法不变：SPVL-r2（+ 时长先验，是否定为报数方法仍等用户裁定）。

## 2026-09-26（续）：部件的概率化改写，第 1 轮不通过

用户方向：方法已经 work，但部件太简陋。保留每个部件的机制，改得更有原则；不掉分、消融还在起作用即可。
`experiments/20260926_twolevel/`（只用 CPU，缓存读数 `runs/20260926_glr/base_gridA`）：
- 时长先验和双分支改成每个模态一条链，参数由 EM 从无标签读数里估；
- 截距和秩改成 P(整片违规) × P(这一帧在违规段 | 整片违规)，并能输出区间。

按预先定的规则不通过（`runs/20260926_twolevel/analysis/table.txt`）。只换时序层，within 就掉 .042 / .018；
再换组合方式，HateMM pooled 再掉 .05 / .09。机制本身还在：去掉时间耦合，within 再掉 .075 / .028。
新增的区间输出 F1@.3 约 .30（现在的方法没有区间）。

诊断出的原因：EM 估出的读数模型把每个窗的读数当成很强、彼此独立的证据，持续先验几乎不起作用；
同样原因让贝叶斯的整片概率排视频不如 `z_video + 窗均值`。现在的方法恰恰靠"读数是弱证据、先验说了算"。
同一段里的读数高度相关（共享整段语境），有原则的改法要把这一点建模进去。
次要：静音处强制语音为 0 会掉分；两条链取"任一"在 HCS 上比先取最大差 .013。

## 2026-09-26（续）：部件改写第 2 轮通过（时序层）

`experiments/20260926_twolevel/README.md` §10（CPU，同一份缓存读数）。组合方式不变，时序层改了三处：
- **证据**：每个模态的"非违规均值、违规均值、方差"由 EM 从无标签读数估出，代替"除以语料标准差"；
- **持续时间**：违规段和间隔的长度服从负二项分布（形状 4，平均 80 秒），一个窗不能单独成段，代替几何分布；
- **模态**：每个模态一条链，任一条处在违规状态就算违规，代替取两分支最大值。

结果（`runs/20260926_twolevel/analysis_r2nl/table.txt`；k = 4、按模态分链、去掉泄漏项都是看 test 选的，
development-selected）：

| | HateMM | HateClipSeg |
|---|---|---|
| 现方法（SPVL-r2 + 时长先验） | .8956 / .6888 / .7546 | .7136 / .6671 / .6364 |
| 改写后（`r2_noleak`） | .8955 / .6888 / .7579 | .7137 / .6664 / .6428 |

- 六个数都在噪声内：不掉，也不算涨。
- 去掉时间耦合，within 掉 .147 / .043（区间都不含 0），持续先验仍在起作用。
- 换回几何分布只在 HateMM 掉 .045，所以"段长分布"不能单独作为 novelty 主张。
- 两个模态共用一条链的融合，在两个语料上都比按模态分链差。
- 新增区间输出，F1@.3 .321 / .283。

找到的机制：EM 估出的证据很强（是真实强度的 5–14 倍）。在几何分布下，一个窗的强读数就能自成一段，平滑失效；
规定一段至少跨两个窗以后，平滑恢复。现方法靠"除以标准差把证据压弱"达到同样效果。

试过、没用的：
- 每个视频内先减均值再跑 EM；
- 按"留一窗预测"选证据强度（选出的正是第 1 轮的设置）；
- 模型里保留立场泄漏项（去掉反而更好）；
- 五种原则化的视频层写法，都让 HateMM pooled PR 掉 ≥ .013。

视频层的原则化写法都不如现截距。原因：现截距用 MLLM 原始 logit，数值跨度大，不同视频的帧几乎不交错；换成校准过的后验，
跨度变小，交错增多，PR 下降。

**组合方式（同一 README §11）。** 截距 K = z_video + 窗均值保持不变，改成它的对数几率：logit P(V=1 | K) = aK + b。
a、b 由 K 在本语料上的两类高斯混合无标签估出（a = .357 / .341）。视频内项仍是居中秩。

| | HateMM | HCS |
|---|---|---|
| 时序层改写 + 校准截距（`c_m2`，`runs/20260926_twolevel/analysis_c/table.txt`） | .8970 / .6959 / .7579 | .7170 / .6706 / .6428 |

- 相对现方法六个数都不掉；只有 HateMM pooled PR +.007 超过噪声下限。
- 去掉视频项，pooled ROC 掉 .33 / .15；去掉视频内项，within 掉到 .5。
- 扫描发现：截距缩得越小（视频内排序的权重相对越大），两个语料的 pooled 都越高（缩到 1/8 时
  .8993 / .7010、.7217 / .6749）。但目前没有无标签的办法定这个宽度，所以没用，只作开发期证据。
- 区间输出来自乘积 P(V=1 | K) × P(帧违规 | V=1)：F1@.3 .318 / .316。


## 2026-09-26（续）：部件改写第 3 轮、跨模型检查

`experiments/20260926_twolevel/README.md` §12–§14（CPU，缓存读数）。

**跨模型检查。** 第 2 轮的时序层在 8 个 MLLM 的缓存读数上，within 不掉的只有 5/8（HateMM）和 7/8（HCS）。
掉分的是 EM 把证据估得极强的模型：LLaVA、Gemma 的画面分支达到现方法证据的 13–20 倍。

**第 3 轮（最后一轮）。** EM 之前，把每个模态的读数换成它在语料内排名的正态分数：只用读数的先后顺序，不用各模型不同的
logit 尺度。

| | HateMM | HCS |
|---|---|---|
| 现方法（SPVL-r2 + 时长先验） | .8956 / .6888 / .7546 | .7136 / .6671 / .6364 |
| 第 3 轮（`r3_m2`，`runs/20260926_twolevel/analysis_r3/table.txt`） | .8971 / .6953 / .7525 | .7168 / .6705 / .6397 |

- 六个数都在噪声内，不掉。
- 去掉时间耦合，within 掉 .116 / .060（区间都不含 0）；换回几何分布掉 .014 / .010。
- 8 个 MLLM 上 within 不掉 7/8、8/8，平均 +.021 / +.025（`runs/20260926_twolevel/robust/table_r3.txt`）。
  仍掉的：Qwen3-VL-2B 在 HateMM 上 −.027，LLaVA 在 HateMM PR 上 −.014。
- 区间输出 F1@.3 .322 / .273。
- 读数部件在新方法下：去掉立场掉 .014 / .011，去掉帧掉 .060 / .109。整段转录在 HCS 上不再有作用（+.001），
  双分支在 HateMM 上不再有作用（+.009）。
- 所有选择都是看 test 定的（development-selected）：正态分数、形状 4、按模态分链、去泄漏项、校准截距。

改写后的方法和现方法相比，改了五处：
1. 读数变证据：排名正态分数 + EM；
2. 段长：负二项分布；
3. 模态：分链取"任一"；
4. 截距：校准成对数几率；
5. 新增区间输出。

读数模块（SPVL-r2 的 MLLM 调用）不变，没有新增模型调用。是否用它替换现方法，等用户裁定。

## 2026-09-27：让模型自己学"失手"和持续时间，不通过

`experiments/20260926_twolevel/README.md` §15（CPU，缓存读数）。

**先用标签做的分析（只作分析）。**
- 违规视频里，高分却不在违规段的连续窗，55% / 74% 只有一个窗长；真违规段中位数 4 / 3 个窗。
- 孤立误报窗在视频内的平均排名，直接用读数时是 .63 / .78，第 3 轮压到 .34 / .49，低于真违规窗的 .55。
- 加上立场后，判为违规的视频里所有窗整体抬高约 2.4 / 2.1 logit，窗之间的先后几乎不变（Spearman .93 / .92）。

**试的改法：** 在时间层加一类"失手"时段，它的读数和违规一样高，但可以出现在任何视频里。所有时段的时长由 EM 学，
代替手设的"形状 4、平均 80 秒"。

**结果（`runs/20260926_twolevel/analysis_s/table.txt`）：不通过。**
- HCS within 掉 .019；去掉"失手"类反而更好（+.002 / +.011）；8 个 MLLM 上 within 不掉的只有 6/8、5/8。
- 学出的"失手"平均持续 48–104 秒，并不短。
- 原因：不用标签时，短暂的误报和短暂的真违规分不开（真违规段有 22–25% 只有一个窗长），多出来的那一类被拿去解释别的结构。

**附带试了"两类时段、时长由 EM 学"：** 主结果不掉（.7586 / .6284），但跨模型只有 6/8、7/8 不掉，LLaVA 在 HateMM 上掉 .102，
也不通过。

**结论：** "违规会持续"只能作为事先声明的假设放进方法（第 3 轮的最短时长），无法从读数里学出来。候选仍是第 3 轮（`r3_m2`）。

## 资料与历史

[试过的做法（方向索引）](DIRECTIONS.md)、[CLAUDE.md](../CLAUDE.md)、[1 fps 协议与 baseline 表（历史）](../docs/protocol_1fps_legacy/)、[基础论文 TRIAGE 与检测时代记录](../archive/README.md)、[2026-08 idea discovery 报告](../archive/idea-stage-2026-08/idea-stage/IDEA_REPORT.md)。


候选34有序条件事件槽来源选择：原九池C8/rank7一次方案PASS，实际Q2E v1 §3.1–3.4/A.3/A.4及官方生成入口/模板核读；不是原多模型熵融合复现，三槽目标可分离，不主张DP复杂性。入口`experiments/20261006_m1_ordered_slots/README.md`。完整prototype/全333真实输入/8组实际36层新图cached/fullreference/精确正文pooling/有序可行解枚举及20组生产reader CPU PASS；仅软件输入检查，唯一独立Rule6 code review进行中，无本候选GPU/GT/性能结论。来源`runs/20261006_m1_ordered_slots/`各CPU summary及manifest。

候选34唯一独立Rule6审查PASS，来源`docs/reviews/20261006_m1_ordered_slots_code.md`：实际合成video acquire/validate与20组真实36层CPU生产reader/独立token pooling/原始输入归属和计费验证通过；只代表软件输入检查，实际8B固定5待提交。

候选34 actual8B固定5已在sc474398提交Slurm205，派发检查通过、来源头部CPU记录已回传本机；等待QOS预算，无GT/性能。来源仍为实验README/manifest。


候选35完整视觉时间工具交互：原九池C1/rank8一次方案PASS，VTimeCoT v1方法/Algorithm1及实现细节实际核读，官方code未发布不声称复现。入口`experiments/20261006_m1_vtimecot/README.md`。冻结1fps真实来源/同Qwen clip相关性prefix共享/模型驱动progress/highlight/cut/真实更新与history views进入V、G/S固定；不是旧1fps评测。完整prototype、全333输入、实际36层CPU source cache/cachedvsfull/allKV/最多24新图、实际10窗video全部工具和只读重放、12组productionreader作者CPU PASS，仅软件输入证据，唯一独立Rule6审查进行中，无实际GPU/GT/性能。来源`runs/20261006_m1_vtimecot/`各CPU summary及manifest。

候选35一次独立Rule6审查PASS，来源`docs/reviews/20261006_m1_vtimecot_code.md`：实际collector/缓存共享全部KV与三轴/fullreference/12组生产reader/nativeG/S/allraw/24图history及计费核验通过。same-family provisional，仅软件输入证据；actual8B固定5待提交，未GT/性能。

候选35实际8B固定5已在sc474398提交Slurm206，派发检查通过/source与reader同机，等待activeQOS2；未本候选GPU/GT/性能。来源实验README/manifest及本机机器检查。

2026-10-06调度顺序：尚未分配GPU的完整192/193由主agent hold，先取得201/202/205/206实际8B固定5结果；168/186完整运行继续。没有方法/修订/成本重置，原192/193作业保留待主agent释放。本机记录`runs/20261005_m1_{spatial_search,verification}/scheduling/hold_before_start.json`；属于实验室own hold，非校区初始自动held任务。

2026-10-06 actual反馈：26完整333 DONE、来源全部本机；时间原点差异为av17/18生成与审计runtime差异，仅prepare切换后原精确帧/像素条件保留、独立PASS，全轮核对重跑中。33固定5本机严格PASS；32/34/35固定5原执行guard FAIL，真实cap/UNKNOWN保留，未GT/指标/idea裁定。原192/193 own lab hold将按较低成本完整候选恢复；细节与权威路径在各实验README。

空间搜索31原完整333作业192已释放并RUNNING/sc474398，短fixed5反馈已经BOTH回传；按smoke实测新处理成本选为下一完整候选，不评价尚未生成的主指标。33完整ready，27/193保留ownlabhold。来源实验README与本机释放机器检查/调度记录。

有序事件槽34接口A实际caption全部不可用，独立窄诊断无实现偏离（153wordcap/4tokencap/1UNKNOWN）。显式B只增加模型可见12/6words结束指令，原caps/guard/科学计算不变，独立缓存/输出，默认A及原失败保留；作者CPU/独立窄确认PASS，来源`docs/reviews/20261006_m1_ordered_slots_interface_B_code.md`。同固定5 B actual8B ready，未GT/性能/预算重置。35窄diagnosis也无实现bug、全部query/reason触wordcap；来源对应review，尚未改guard/数据。


2026-10-06 区间26 R1完整333统一评测结束：HMM ROC/PR/within .877271805179/.645888527462/.767156028967（84），HCS .691475741779/.655757374847/.628760810771（99）。权威`runs/20261005_m1_interval_witness/r1_full_main_decoded/optimized/metrics.json`，native allraw/六项精确；HMM within+.016374（CI跨0）为正向信号，但pooled−.019847/−.048346、HCS−.025349/−.015315/−.008588，共同主门/噪声门FAIL。实际新视频处理591.48min含全部269.19min来源获取，无机制结论。实际GT/error文件及设计关联已记录实验README和`r1_error_analysis/summary.json`，全部development-selected。R2修订1/3保留原native G/ownstance/S并在该conversation实际重新计算source-path V，不复用旧R1 margins；CPU/独立窄reader/analyzer确认PASS，来源`docs/reviews/20261006_m1_interval_native_context_visual_code.md`，新增launcher窄确认PASS，同固定5已提交ROOT Slurm208，PENDING(QOSMaxGRESPerUser)。累计归档仍27、性能与机制目标均未完成。

视觉时间工具35显式字数接口B只增加query<=6word/reason及feedback<=12word的模型可见结束指令，原8/16word/content-token/wholecap/UNKNOWN及实际执行guard不变。A真实输入只读重放、B软件工具状态/像素/token/路径隔离及独立窄code/launcher PASS，来源`docs/reviews/20261006_m1_vtimecot_interface_B_code.md`；同固定5 B已提交ROOT Slurm209/PENDING(QOSMaxGRESPerUser)，未GT/实际8B成功/性能，不重置预算。

候选36相关连续事件/代表背景来源：原九池C9/rank9一次方案PASS，VideoEvent原始方法§3.1–3.5/Fig4及4.1实际核读并保存；单Qwen中性请求/局部固定3点是声明适配，不声称原MCQA复现。入口`experiments/20261006_m1_videoevent/README.md`。完整原型/333真实输入/30,948选择oracle/实际pixel-token collector/8组36层2与11图完整reference/16组生产reader CPU PASS，仅软件检查；独立Rule6 code review待启动，无GPU/GT/性能。

候选36唯一Rule6科学审查已闭合PASS，来源`docs/reviews/20261006_m1_videoevent_code.md`。空闲sc448960已有同版本runtime/原生缓存/模型，全333既定test原始视频已同步至规定实验室原始媒体位置；实际333 raw/native/ASR CPU预检PASS并回传本机`runs/_setup_lab_server_hatevlm/input_preflight/summary.json`。新增lab-server启动/runtime输出隔离独立窄确认PASS；先实际native5，再同5科学source+reader，不据CPU宣布8B成功。34只读closing diagnostic已独立窄PASS，仅在B原guardFAIL后允许提交；仍未实际GPU/GT/截断原因结论。

sc448960 Slurm210实际native5在08:28:55 DONE/COMPLETED19s/0:0，全部原生G/stance/V/S精确，已回传本机`runs/_setup_lab_server_hatevlm/native_smoke/summary.json`。优先保留正向信号的26R2：整333原source cache已复制且server fixed5 currentraw/pixel/token及Yes/No路径CPU binding PASS并回传`runs/20261005_m1_interval_witness/r2_lab_server_input_check/summary.json`。ROOT208零执行ownlabhold避免重复，相同R2将在server完整读，不重取source/不拼旧margins/原source成本保留。GPU前binding CPU秒计费遗漏两行修复、独立窄确认PASS，无分数或预算变化。36相同fixed5科学ready、随后调度，无科学GPU/GT。

26R2同原fixed5/sc448960/Slurm211于08:52:10 DONE/3:32/0:0并回传，本机samebackend noGT/source/global/nativeallraw/Sexact/158freshV/5repeat PASS；权威`runs/20261005_m1_interval_witness/r2_full_smoke_analysis/plumbing_summary.json`。原source成本全计，ROOT208零执行取消避免重复，同R2修订1/3 complete333 server ready，未mainGT/指标/机制。候选36科学同5/sc448960/212运行，原方法与guard不变；source实际event/background进入后仍需BOTHreturn/current/native读数核对，无GT/性能结论。

26R2完整333/sc448960/213已运行（同原R2/code/常数/修订1/3；全部source原获取成本保留），未mainGT/指标。36同5/sc448960/212于08:55:50 DONE并BOTH回传，本机noGT/source/nativeallraw/G/5V+5Sclone/真实eventBG→V/S guard PASS，权威`runs/20261006_m1_videoevent/r1_full_smoke_analysis/plumbing_summary.json`，完整333 samehost ready；实际F5总处理167.63s包括146.58s来源成本，仅执行证据不作性能/机制。

Spatial31 fullsource333与partialpaired137/sc474398/192 FAILED2:45:02/1:0（图像processor intrinsic aspect>200，actualcrop366），BOTH回传ROOT，旧lab2pilot源snapshot保留，原框/图像/来源/成本不改，窄diagnosis中，未GT/性能/idea裁定。现空闲lab3选作36完整333 freshsource+reader host，不混serverpilotcache/读数；同原算法/常数，167.63s实际F5成本低于MERIT334.08s，正常等待207/209预算。R2/sc448960/213继续完整运行。

34同fixed5 B/207 ROOT严格source/nativeallraw/G/5V+5Sclone/实际有序remote→V/S PASS，权威`runs/20261006_m1_ordered_slots/r1_full_smoke_B_analysis/plumbing_summary.json`；total实际处理189.32s、原caps/guard不变，complete333B ready。35B/209仍原完整toolguard FAIL：query/relevance已执行，5reason wordcap/0实际工具，原数据保留、未GT/性能；具体源记录实验README。36 freshcomplete333/sc474398/214已运行，不混serverpilotinputs/读数。31独立诊断纠正已完成计数137，8/6767crop intrinsic不支持，具体fallback修复CPU/独立确认中，未GT/性能。

31 intrinsicunsupported crop具体fix独立窄PASS，来源`docs/reviews/20261006_m1_spatial_search_crop_interface_fix.md`；8crop沿既有unavailable nativeV路径明确记录、source框/PNG/费用/原137supported读数保持，10组36层fixture旧支持路径逐值同与全6767实际processoreligibility对齐。SameR1 originalhost sc474398 full333 resume ready，版本/预算不变，未GT/性能。

31同R1全333原host/sc474398/215已提交续跑（正常等待214资源），保留原333source与137supported原子读数/成本，8unsupported显式fallback已独立确认，无GT/版本预算重置。34同B完整333source+reader ROOT216正常QOS排队，actualfixed5及原guard PASS、方法/常数统一未变，未GT/主指标。R2/sc448960/213、VideoEvent36/sc474398/214、PV25/sc474399/186仍运行。

35B独立真实输入诊断PASS（没有实现偏离、五个reason16wordcap/whole30–41tokens未到128），原guard仍FAIL、无GT/性能。原选择不变的首planner logits观察器和ROOTlauncher独立窄PASS，来源`docs/reviews/20261006_m1_vtimecot_closing_diagnostic_code.md`，准备actual诊断，不从synthetic判断原因，不改B/caps/guard/预算。

35只读原B首planner logits诊断ROOT217已提交，正常QOS排队，不改原source/choices/caps/guard/预算、不GT，无实际原因结论。

26R2/213完整333 COMPLETED2:22:24/0:0，全部新runs已返回本机；36/214完整333 COMPLETED2:34:07/0:0，BOTH freshsourcecache和runs已返回本机、原pilot源snapshot保留。本机matchingruntime严格prepare→唯一评测器all6/fixedr6报告正在运行，无主指标/机制新结论。31/215同版本原host续跑超过320/333，34/216、35diagnostic217正常等待预算，PV25/186 source获取继续；目标未完成。

31同R1/sc474398/215完整333 DONE40:07/0:0，原source/137supported读数保持，BOTH已回传；严格prepare/canonicalall6/fixedr6进行中。MERIT33实际server333输入预检PASS已回传，本机权威lab_server_input_preflight/summary.json；新launcher独立窄PASS后完整333/sc448960/218提交，freshsource+reader同机无pilotsplice/GT。34/216已RUNNING ROOT、25/186继续来源获取，217正常排队，当前目标未完成。

VideoEvent36完整333/sc474398/214统一评测结束/native allraw与六项精确：HMM ROC/PR/within .895782/.679467/.749919（84），HCS .722114/.670560/.633512（99）。权威`runs/20261006_m1_videoevent/r1_full_main_decoded/optimized/metrics.json`；无任一+.01，HMM PR−.014767，按规则9归档第28项，不跑R2/控制GPU。实际新视频处理121.34min含104.76min来源获取，development-selected，无机制结论。完整机制/成本/去向唯一明细`archive/experiments/20261006_m1_videoevent/README.md`；区间R2/空间搜索评测仍进行中，目标未完成。

空间搜索31完整333/原sc474398/192+215统一评测完成，native allraw/六项精确。HMM ROC/PR/within .898964/.695923/.757744（84），HCS .719958/.680264/.642826（99）；六项均正向，within+.006962/+.005477、HCS PR+.009192，但无任一+.01，按规则9归档第29项，不跑R2/控制GPU。权威`runs/20261005_m1_spatial_search/r1_full_main_decoded/optimized/metrics.json`；实际新视频143.58min含127.96min完整来源获取，全部development-selected，无机制结论。完整方法/正向趋势/原故障修复/成本唯一明细`archive/experiments/20261005_m1_spatial_search/README.md`。目标仍未完成，区间R2核对继续。

区间26 R2完整333/sc448960/213本机严格重放/统一评测结束，native allraw/六项精确、G/S不变。HMM ROC/PR/within .892297/.689460/.753639（84），HCS .725252/.680348/.647080（99）；within+.002857/+.009731、HCS ROC/PR+.008427/.009276，losses均在噪声内但无任一标准主指标+.01，按规则9归档第30项，不跑R3/控制GPU。权威`runs/20261005_m1_interval_witness/r2_full_main_decoded/optimized/metrics.json`；rawV双语料改善而rawmax下降，HMM rawmax CI全负，机制未成立。实际新视频341.22min含原source269.19min，development-selected；R1 HMMwithin+.016374及全部审查/修复/成本证据保留，唯一明细`archive/experiments/20261005_m1_interval_witness/README.md`。

**累计三十个归档小结（规则11，不超过10行）**：
- 最近五项为Program最终R4、OTT、VideoEvent、SpatialSearch、IntervalWitness；完整主轮均已回传并通过原生/统一评测核对。
- Spatial六项正向但最大HCS PR+.009192，Interval R2 HCS within+.009731且pooled恢复在噪声内，未达到+.01；趋势保留，不靠四舍五入晋级。
- Interval R1 HMMwithin+.016374保留，但pooled退化；R2 rawV改善未转为rawmax/完整主指标同门，机制尚未成立。
- 当前Provenance25、MERIT33、有序槽34继续完整333；事实核验27保留调度持有，32/35接口失败仍不作性能裁定。
- 用idea-creator准备新三个只读来源镜头，全部候选交一次fresh独立Rule4审查；不复活归档家族/重置预算。
- 当前r6、数据/GT、4fps、唯一评测器与共同性能/机制门不变，目标未完成，继续自主迭代。

2026-10-06下一池idea-creator三个fresh同模型readonly镜头各3项完成：KV媒体记忆、转变/依赖状态、语音来源绑定。实际finalJSON由主agent保存/解析，精确dedup_key去重0，全部9项原样进入`experiments/20261006_m1_ideation/CANDIDATES.json`；未质量预筛/选题/GPU。独立fresh一次Rule4 jury正在实际核读/检索，same-family provisional；原生/双语料共同性能/机制门与所有旧家族预算不变。主任务25/33/34继续，27仍调度持有、35只读诊断217排队。

20261006新池一次fresh独立Rule4审查9PASS/0STOP（same-family provisional），来源`docs/reviews/20261006_m1_ideation_jury.md`及本机jury_evidence。选首位ReKV为候选37，`experiments/20261006_m1_rekv/README.md`/spec已事前明确实际0.5fps媒体、逐层query/key检索、nativeG/S/ownstance、三轴位置与逐视频临时KV/全部新视频成本；不是新4fps协议/encoder/旧家族重启。原型尚未实现/未GPU/GT/性能，唯一code review仍需完成；原25/33/34完整运行继续，目标未完成。

来源图25/186原B整333获取结束并开始pairedreader；原检查点/源费用/版本预算保留，无主GT/性能。B本机审计launcher匹配实际HateVLM18 prepare后仍原HateVideo唯一评测/r6，独立窄环境/失败阻断PASS（非actualmainprepare），来源`docs/reviews/20261006_m1_provenance_audit_runtime_fix.md`。ReKV37初始GQA/3axis/mask算术CPU检查PASS仅软件证据，完整collector/reader未实现/未code-review/GPU/GT，旧全量任务继续。

ReKV37 sourcefps/actualPTS/pixel采样及缺目标/半开8s归属的真实合成videoCPU检查PASS，authority`runs/20261006_m1_rekv/source_frame_cpu_checks/summary.json`；此前GQA/rotary/mask算术PASS保留。仅软件输入/算子，非36层完整source读数/8B/性能；完整collector/reader与唯一code review仍待完成，旧全量运行继续。

ReKV37完整prototype与一次独立Rule6 code review PASS，来源`docs/reviews/20261006_m1_rekv_code.md`/independent_code_review。三个具体输入/runtime绑定、断点denseKV重建与失败/完整wallcost问题已修复独立确认，非性能修订。actual333raw/native/realprocessor/token preflight、实际36层随机权重CPU/fullreference/像素效应/native恢复与生产reader/validator PASS；scope均为软件，非8B/性能。真实固定5ready待Slurm资源/代码同步，目标继续。

ReKV37实际8B原fixed5/sc474398/222已提交，正常QOS排队；唯一code审查/作者CPU与333真实输入预检PASS，all4 operativecode一致/旧foreignwork与STRAY保留。source+reader同机，未GPU执行/GT/性能；原共同性能/机制门与R1预算不变。

有序槽34原B/216全333source于14:51:52齐，pairedreader进行中；B ROOTanalysis的日志/PID路径已修为_B_analysis，default/A未变，独立窄18shell案例确认PASS，无科学/eval/guard变化。来源`docs/reviews/20261006_m1_ordered_slots_analysis_B_log_fix.md`，原预算与共同门不变，未主指标。

2026-10-06 更新：OrderedSlots34B完整333/ROOT216于15:30:51 DONE，严格本机prepare/统一评测运行中，尚无主指标。VTimeCoT35B只读217 fixed5完成，原token逐值一致；实际多个合法compound quote终止token优于当前继续token，当前bare-quote接口仍原guardFAIL，未改source/guard或读GT。ReKV37 fixed5/sc474398/222 DONE并立即BOTH回传，本机noGT/sourcepixel/PTS/layer检索/native allraw/G/S/5clone PASS，实际624源prefills/158newV；同host完整333待提交，未主性能/机制。TextTiling38一次code review与333inputs PASS；ROOT错误activation已在尚PENDING223执行前取消并修，独立窄确认PASS，待重新fixed5；均development-selected，正式r6/目标不变。

已提交：ReKV37实际fixed5 guardPASS后的同host完整333/sc474398/225，正常QOS等待；TextTiling38修正ROOT启动环境后的原fixed5/sc474397/224已运行，未主指标/机制。38原223取消前未执行；版本/修订预算不变。OrderedSlots34B严格完整preparePASS，唯一评测器+固定r6分析继续。

最新完整34B主结果：HMM ROC/PR/within .894458/.674780/.757994（84），HCS .725932/.677985/.653961（99）；HCSwithin+.016612保留正向进展，HMMPR−.019455、共同门FAIL。权威runs/20261006_m1_ordered_slots/r1_full_main_B_decoded/optimized/metrics.json，按规则9做真实误差分析/最多三修订，未完整controls。38原fixed5/224 DONE、本机noGT/source/native allraw/G/V/clone/compiledboth strictPASS，准备同host完整333；未主性能。均development-selected。

38原fixed5/224实际52 compiled/122 changedS、native allraw/G/V/5clone/source/audio/DTW/Pixels strictPASS后，同host完整333 ROOT226已提交，NORMAL QOS排队，原source成本保留。34实际GT/raw/source误差分析已记录：HMM rawmax within−.023753且CI全负；R2事前声明 nativeS原样/视觉suffix去ASR/真实REMOTE+LOCAL才用newV，修订1/3；36层CPU PASS，独立窄delta确认进行中，未R2GPU。

34 R2科学delta/20真实36层CPU/333sources实际tokens/pixels/assignment核对及独立窄确认PASS，原fixed5ROOT227排队等待225/186；38完整226由主agent调度持有以先做该短验证，非goal暂停/非版本重启。35 C合法复合闭合接口已实现，原caps/UNKNOWN/tools守门不变、A/Bactualfixed5源重放和C syntheticcollector/token CPU PASS；独立窄确认进行中，未C GPU/GT/性能。

35C复合closing具体修复独立窄确认PASS（49tokenizer组合/51smallmodel实际append/位置/cache、A/B源各5重放、C三tools/拒绝/guard/scope隔离）；原caps/UNKNOWN/执行守门不变，准备原fixed5实际8B，未性能或版本预算消耗。

35C原fixed5 ROOT228正常QOS排队（227后），同host freshCsource+reader/旧A+B保留，unique narrowPASS后提交；未实际C GPU/GT/性能。226暂由主agent调度持有，待两项短验证227/228先完成再释放；用户goal持续active，不是暂停。

34R2 ROOT227原fixed5 DONE/matchingruntime noGT strictPASS（nativeallraw/G/S、真实source pixels/positions、缺源回退、nativeS exact/10clones/sourcecost）；准备samehost完整333，revision1/3，未R2主性能。37完整333/225已GPU DONE，BOTH回传中，指标未核对。35C 228实际source已在BOTH执行全部3tools，仍等待完整5/source/native守门，不作性能结论。

ReKV37全333/225 DONE17:26:55，1:46:20/0:0，BOTHinputs+runs20.37GB已完整回传ROOT，matchingruntime严格prepare/唯一评测+固定r6启动，尚未指标。34R2原fixed5 strictPASS后同ROOT完整333/229排队，低新增计算成本优先；38原226继续调度持有，R2完整比较结束后释放。35C/228 sourcefixed5全齐且两语料均actual3tools，配对读取开始，未source/native整体守门与指标。goalactive/正式r6不变。

35C ROOT228原fixed5 source+reader DONE17:36:55/9:10/0:0，matchingruntime noGT completeguardPASS：两语料各2次3tools、158clipprefix/316relevance、158newV，nativeallraw/G/S/10clone/source/currentpixels/positions/cost exact；原A/B失败保持。阶段346.45s含source238.29s，较低新增成本R2/38完整比较优先，Cfull333待调度，0/3预算无主GT/指标。

**ReKV37完整主门PASS但goal未完成**：HMM ROC/PR/within .896565/.692932/.764466（84/215），HCS .733478/.684667/.653242（99/118），within提升+.013684/+.015892，HMMpooledloss在噪声内。权威runs/20261006_m1_rekv/r1_full_main_decoded/optimized/metrics.json；nativeallraw/decodedall6精确。Fresh result-to-claim partial(C1支持/C2待消融)、integrity WARN（独立复算/333记录/28895blocks/264672choices与raw/decoded指标精确；仅口径/范围/cost/未机制限定）。原GTfloor/predceil/canonicalmin及HCS119GT中固定118预测scope已明确，未改GT/evaluator。正式r6未晋级、全部development-selected；新独立消融方案已prepared，正在实现完整matched/deletion/wrongsource/time/ancestry控制，达到机制门才停。

34R2完整333 ROOT/sc474397/229 DONE18:09:43，本机严格prepare与统一评测结束。HMM ROC/PR/within .897993/.696758/.768152（84），HCS .722316/.677426/.642156（99）；六项改善，within +.017370/+.004807，仍无双语料共同+.01。权威 runs/20261006_m1_ordered_slots/r2_full_main_B_decoded/optimized/metrics.json；native allraw/六项/S精确，revision1/3保留，未机制/晋级。R2比较结束后原38 full333/226于18:27正常释放并运行，source/version/budget不变。33完整333/sc448960/218 DONE18:20:32，BOTH全部回传ROOT后 matching-runtime严格prepare/统一评测启动；25原B/186同样已BOTH回传，本机strictprepare进行中，无25/33主指标结论。37性能通过后的完整机制对照实现中，正式r6/目标不变。

37完整对照作者actual36layer FP32/BF16/native/query/clone软件检查PASS，真实native processor fixed5全部624source wrongtimestamp确实进入input且pixel/token/grid/positions保持；全333token-bucket permutation PASS，未控制GPU/指标。三份既有claim/audit/planner原始trace已补齐，本机runs/.../traces，原partial/WARN/方案不变。Postwhole rawV/S/max canonical诊断HMM −.034702/0/−.014338、HCS +.021886/0/+.015502；finalwithin提升但CIs含0，不能声称直接raw视觉排序/显著性，完整机制验证仍待执行。独立controls代码审查在进行，具体失败成本/批次峰值问题已修待确认。

37新增完整机制对照一次独立code review PASS，来源 docs/reviews/20261006_m1_rekv_controls_code.md 与本机完整trace。独立timestamp-aware actual36layer FP32/BF16 actualkeys/margins变化/固定IDs与packing、非空S/无LOCAL/异常恢复及真实native processor624inputs验证通过；两cost修复已独立确认，无GT/GPU/机制结论。准备同sc474398原fixed5 Slurm验证，完整333须守门通过后再提交。

37真实8B原fixed5完整对照已提交sc474398/Slurm230，samehost原source/native/mainproof、顺序selection/T0/H0、freshKV，独立codePASS与all4代码一致/旧foreign+STRAY保留/1.3Tfree检查通过。正常调度，ROOT226为另一运行GPU；未GT/控制指标，full333须实际守门通过后提交。

33完整333 ROOT严格source/native/allraw/六项baseline精确并统一评测结束。HMM ROC/PR/within .898750/.684632/.768536（84），HCS .719679/.673320/.644979（99）；共同门FAIL，HMMwithin+.017754正向保留，HMMPR−.009602超噪声。权威 runs/20261006_m1_merit/r1_full_main_decoded/optimized/metrics.json；Rule9保留budget0/3，实际GT error analysis启动，未新修订/控制/机制。全部development-selected，source874507 forwards及新视频304.47min processing含266.36min来源完整保留，37机制优先。

37真实8B原fixed5全部对照/230 DONE18:49:02，7:23/0:0，BOTH完整回传后ROOT strict noGT prepare PASS。R0源/query/选块/读数及nativeallraw精确；非identity各控制真实改变158V、T0/H0keys真实改变/nativeG/S不变、50clones精确；D0/T0真实替换/跨窗 exposure通过。权威软件执行 runs/controls_smoke_analysis/{plumbing_summary,actual_intervention_summary}.json；尚无GT/control主指标，完整333准备提交，formalr6/目标不变。

37完整333全部必要对照同sc474398/Slurm231已提交，原fixed5真实8B+ROOT strictPASS后派发，当前all4代码一致/旧foreign+STRAY保留/1.3Tfree/idle检查已记runs/machines_before_controls_main{,_note}.txt。顺序selection/T0/H0，全部215/118同host，fresh每videoKV，all9arm/all6结果与成本/负结果全部保留。预计5–8GPUh仍为预测；未控制主指标/机制结论，正式r6/目标不变。

34R2实际postwhole原始V/S/max分析HMM+.029488/0/+.003635、HCS−.003863/0/−.000128；两HCS实际源例子显示去视觉包ASR伴随ordering损失，非单因果证明。R3已事前声明revision2/3：只恢复原R1视觉包literalASR，保留R2 nativeS与实际REMOTE+LOCAL守门，其余完整B source/模型/常数/r6不变，新鲜完整读数不拼旧输出。作者20actual36layer CPU与旧R1/R2逐值比较PASS，独立窄delta确认进行，尚未GPU/主指标；37完整机制231仍优先，38/226持续读数。

25原B完整333本机严格prepare/统一评测结束，nativeallraw/六项baseline精确。HMM ROC/PR/within .895410/.688659/.754772（84），HCS .720096/.670261/.656055（99）；HCSwithin+.018705正向保留，HMMwithin仅+.003990/PR−.005576超噪声，共同门FAIL。权威 runs/20261005_m1_provenance/r1_handles_full_main_decoded/optimized/metrics.json，budget0/3保留、实际raw/source erroranalysis继续；HMM rawS/max下降且CI负，未机制。全部development-selected，实际新视频23.24h处理含20.21h原source/4391080 forwards，完整成本不隐藏；37机制231优先。

34R3原fixed5 ROOT/Slurm232已提交，独立窄delta/作者CPU/all333source processor及all4code一致通过，正常QOS等待226/231，不dependency/chain/bypass。预算revision2/3不变，无R3 GT/主指标；full333须实际守门通过后提交。37全部机制231继续完整333。

33R2已事前声明revision1/3：仅恢复freshnativeS，视觉R1（含原ASR/LOCAL-only）及全部source/filter/常数/r6不变，避免同时改两个因素。作者20actual36layerCPU/旧R1snapshot与V逐值精确、独立窄delta PASS docs/reviews/20261006_m1_merit_R2_delta.md（all333输入/cost/82processor refs/state/naming/guard），real8B原fixed5待提交；原source266.36min/874507forwards完整计费。37全机制231与ROOT38/226继续；34R3/232正常QOS等待。

33R2原fixed5 sameR1sourcehost sc448960/Slurm233已提交，原完整333source只读复用、无新source generation，作者CPU+一次独立narrowdelta PASS与all4code一致/旧foreign+STRAY保留/702Gfree/currentidle检查通过。配置内normalSlurm/account，未改QOS/持有作业；full333须实际守门，未GT/R2指标。37机制231与ROOT38/226继续，34R3/232正常QOS等待。

33R2真实8B原fixed5 samehost/sc448960/233 DONE19:36:40，1:30/0:0，BOTH回传ROOT后matchingruntime strictpreparePASS；directsamehost完整R1→R2所有V/sourcebranch逐值精确、nativeG/allraw/S原生精确、158新V与0S改变/10clones源输入/positions/cost守门通过。权威 runs/r2_full_smoke_analysis/{plumbing_summary,R1_R2_actual_identity}.json；完整333准备提交，无R2 GT/主指标/机制。37所有机制231继续，ROOT38/226与34R3/232正常顺序。

33R2完整333 sameR1sourcehost/sc448960/Slurm234已提交，原fixed5真实8B/ROOT严格守门后正常派发，all4code一致/旧foreign+STRAY保留/701Gfree/currentidle。仅fresh reader、原完整source只读复用且874507forwards/266.36min成本保留，source/常数/r6/预算revision1/3不变，all6/负结果全部保留；未主指标/机制。37全部机制231与ROOT38/226运行、34R3/232正常等待。

38原R1完整333 source+pairedreader ROOT/226 DONE19:53:19，1:27:08/0:0，本机所有input/run齐，matchingruntime strictprepare+唯一评测/固定r6启动，尚无主指标。34R3原fixed5/232已调度，正在核对实际完成/守门；37全部机制231/33R2完整234继续，正式r6/目标不变。

34R3真实原fixed5 ROOT232 DONE19:54:13/0:53/0:0，本机matchingruntime strict noGT守门PASS；nativeallraw/G/S原生精确，activeV/sourcebranch=原R1逐值、缺来源nativeV、原B全部源/3axis/成本与10clones通过。权威 runs/r3_full_smoke_B_analysis/{plumbing_summary,R1_R3_actual_identity}.json。完整333准备提交，revision2/3，原source成本保留；38完整333/226已结束，CPU严格准备进行。37机制231/33R2主轮234继续。

34R3完整333 sameROOTsourcehost/Slurm235已提交，原fixed5真实8B/本机strict守门后，all4code一致/旧foreign+STRAY保留/382Gfree/ROOTidle检查通过。原完整B source只读复用/127.26min与458703forwards完整计费，fresh统一R3过程，两语料all6与负结果保留；revision2/3，无主指标/机制。37全机制231、33R2完整234继续；38完整原R1 CPU strictprepare进行中。

38完整333/ROOT226本机strict currentaudio/DTW/compiler/时间/nativeallraw/G/V及统一all6 baseline精确。HMM ROC/PR/within .897858/.681488/.767684（84），HCS .722572/.675367/.647694（99）；within+.016902/+.010345双语料正向保留，但HMMPR−.012746超噪声，overallperformanceFAIL，未机制/晋级。权威 runs/20261006_m1_texttiling/r1_full_main_decoded/optimized/metrics.json，Rule9保留budget0/3，actualGTerroranalysis启动，未R2声明/控制GPU。37机制231/33R2完整234/34R3完整235继续。

38R1实际erroranalysis发现cap/UNKNOWN未编译仍wordlist augmentation的损失例子（HMM330/247 GTpositive窗口nativeS≈11→负分），compiled与uncompiled均有正帧分数下降，不预设修复有效。R2事前声明revision1/3：仅compiled有效LOCAL act使用源S，其余freshnativeS/原生缺S为None，保留全部word/ASR/DTW/partition/parser/compiledprompt/nativeG/V/r6/常数。全7359问句/defaultR1snapshot与actualnarrow36layer CPU数值/状态/计费检查PASS，独立窄delta确认进行中，尚未R2GPU/指标。37全机制231、33R2完整234、34R3完整235继续。

38R2独立窄delta确认PASS docs/reviews/20261006_m1_texttiling_R2_delta.md（same-family provisional）：8actual36layer FP32/BF16含原生S缺失/UNKNOWN/无LOCAL/compiled、native/packet/clone/KV/rope/host/成本与篡改拒绝；完整333/7359真实未标注包重放/defaultR1兼容/命名/启动/失败阻断通过。未GPU/GT/实际预测/指标；原fixed5准备提交，revision1/3。37全部机制231、33R2主轮234、34R3主轮235继续。

38R2原fixed5 sameROOTsourcehost/Slurm236已提交，一次独立窄delta/作者actualCPU/all7359source包与all4code一致、旧foreign+STRAY保留/382Gfree检查通过；仅freshparser+reader，原ASR/DTW/source只读且全部成本保留。正常QOS排235/231后，不dependency/chain/bypass。revision1/3，无R2 GT/指标，full333须actual守门。37机制231/33R2主轮234/34R3主轮235继续。

34R3完整333 ROOT235 DONE20:32:01，33:00/0:0，本机所有input/run齐，SOURCE_INTERFACE=B READER_REVISION3 matchingruntime strictprepare+唯一评测/固定r6启动，尚无主指标。38R2原fixed5/236已开始运行；37全部机制231/33R2完整234继续，正式r6/目标不变。

38R2真实原fixed5 ROOT236 DONE20:33:31/1:29/0:0，本机matchingruntime strict noGT准备PASS：nativeallraw/G/V原生精确、compiledS与原完整R1逐值/其余nativeS或None、同parser选择、source/audio/3axis/绑定/成本与5clones守门通过。权威 runs/r2_full_smoke_analysis/{plumbing_summary,R1_R2_actual_identity}.json；完整333准备提交，revision1/3，原source与freshparser全部计费，未主指标/机制。34R3完整235已结束、CPU strictprepare进行；37机制231/33R2完整234继续。

38R2完整333 sameROOTsourcehost/Slurm237已提交，原fixed5真实8B/本机strict守门后，当前all4code一致/旧foreign+STRAY保留/382Gfree/ROOTidle检查通过。ASR/DTW只读复用、全新parser+reader，原source21.06min与所有调用/freshparser成本保留；all6/负结果全部报告，revision1/3，未主指标/机制。37全机制231/33R2主轮234继续，34R3完整235的CPU strictprepare进行中。

34R3完整333/235本机strict当前/source/nativeallraw与统一all6 base精确。HMM ROC/PR/within .897574/.694718/.761832（84），HCS .721462/.676807/.636193（99）；within+.011050/−.001156，无超噪声损失但共同门FAIL，HMM正向保留。权威 runs/r3_full_main_B_decoded/optimized/metrics.json，revision2/3，最后一修订先actualerroranalysis，未R4声明/机制。37全机制231/33R2完整234/38R2完整237继续。

33R2完整333 sameR1sourcehost/sc448960/234 DONE20:46:24，1:03:15/0:0，BOTH全部回传ROOT后READER_REVISION2 matchingruntime strictprepare+统一all6/固定r6启动，尚无R2主指标。原source/模型/常数/预算revision1/3保持，全部成本/负结果保留。37全部机制231、38R2完整237继续。

33R2完整333/sc448960/234全部ROOT strict/source/nativeallraw/all6 baseline精确并统一评测结束。HMM ROC/PR/within .898657/.691578/.757201（84），HCS .721031/.678228/.653145（99）；HMMPR损失收窄噪声内、HCSwithin+.015796，但HMMwithin+.006419，共同门FAIL。权威 runs/r2_full_main_decoded/optimized/metrics.json，revision1/3、两次修订仍须actualerroranalysis，未R3声明/机制/晋级。37全部机制231/38R2完整237继续。

38R2完整333 sameROOTsourcehost/Slurm237 DONE21:35:02，58:53/0:0，本机所有input/run齐，READER_REVISION2 matchingruntime strictprepare+统一all6/固定r6启动，尚无主指标。原ASR/DTW/source/freshparser/读数成本与全部UNKNOWN/负结果保留，revision1/3。37全机制231继续，正式r6/目标未变。

38R2完整333/ROOT237本机strict audio/source/compiler/nativeallraw/G/V与统一all6 base精确后评测结束。HMM ROC/PR/within .896959/.679984/.762378（84），HCS .721299/.672548/.639326（99）；within+.011596/+.001977，HMMPR−.014250超噪声，共同门FAIL。权威 runs/r2_full_main_decoded/optimized/metrics.json，compiled-only假设未改善PR且HCSwithin变弱，R1双语料within正向仍保留。revision1/3，actualerroranalysis后才能继续两修订，未R3声明/机制。37全部机制231继续。

37全部7项selection对照完整333/sc474398/231阶段DONE21:55:12，输出回传ROOT中；同job全333 T0 wrong-presented timestamp重建已开始，之后H0零历史。只是执行阶段齐全，未对照主指标/机制结论，原R0/native与所有费用/negative输出保留。目标active/正式r6未变。

37完成的7项selection对照全333已ROOT strict noGT绑定PASS（1058.226s），R0源/query/选块/读数精确、nativeallraw/当前actualpixels/控制query与完整token预算重放通过。权威 runs/controls_selection_binding/summary.json，仅执行输入证明，未效能/机制。T0 full333远端继续，之后H0；全部完成后再统一评测，目标仍active。

37 T0错误presentedtimestamp完整333阶段DONE23:07:35，输出回传ROOT中；同host/job231 H0零directsourcehistory完整333已开始，nativeglobal上下文保留，不能称无上下文。整体job仍在运行、未对照指标/机制结论；全部完成BOTH回传/strictprepare后统一评测。

37 T0完整333输出/proofs约20.37GB已ROOT回传，当前native/actualpixels/真实模型可见wrongtimestamp/R0冻结选块与packing输入绑定核对开始，权威待runs/controls_time_binding/summary.json。H0 full333远端继续，未对照指标/机制结论；整体完成后BOTH回传及全模式prepare再统一评测。

37 T0全333已ROOT strict noGT输入/绑定PASS（499.345s）：native精确/实际pixels当前/wrongpresentedtimestamp真入输入/R0冻结选块与packing精确，权威 runs/controls_time_binding/summary.json。H0继续完整333，仍缺control效能指标与机制结论；原共同性能与机制门/正式r6不变。

37全部必要selection7/T0/H0对照整333同sc474398/231 DONE2026-10-07 00:07:34，5:13:18/0:0。立即finalBOTH全部run/cache回传ROOT完成00:13（最后H0约20.36GB；此前selection/T0已齐），全3模式strict输入/native/source/intervention/成本绑定+唯一评测all9/固定r6启动。尚无对照效能数字或机制结论；原主门PASS/各阶段输入PASS不替代机制，目标active/正式r6不变。

37完整all9对照与统一all6/固定r6评测结束，R0全部精确；L0/L1/L2/H0共同>=.01部件贡献门全部FAIL，D0/T0共同超噪声绑定门全部FAIL，H0/T0效应只在HCS明显，HMM不支持共同机制。权威 runs/controls_main_decoded/<arm>/metrics.json与controls_main_analysis/summary.json，所有输入proof/预算/真实干预PASS不能代替贡献。R1涨点保留但不晋级/不goalcomplete；rawV/S/max及必要独立机制解释继续，unsupported部件必须删除/降级或实际erroranalysis后改设计，未R2声明。

37完整controls独立result-to-claim复算66指标/原始R0/nativeG/S/stance精确：partial，C1yes/C2no（same-family provisional），来源runs/20261006_m1_rekv/mechanism_claim_review/。原检索/逐层/历史必要性/正确绑定主张删除或降级，涨点仍保留，未晋级。仅补原计划priority2 H0+L0因子格，零源历史与零显式REMOTE同时执行、保留全部LOCAL/nativecontext/G/S/stance/r6，fresh H0全proof/读数identity后单L0查询；全部重建/额外replay与成本计费，forecast1–2GPUh（未测）。作者actual36层FP32/BF16 native18/20含非空S CPU PASS，一次独立narrowdelta确认进行中，未HL0 GPU/指标/新R2修订。35C当前完整333实际C输入预检PASS，原fixed5严格PASS后准备ROOT主轮，预计4–8GPUh，source/预算不变。goalactive。

35C完整333同ROOT/sc474397/Slurm238已提交并RUNNING，原fixed5真实8B+strict noGT与当前C全333实际输入预检PASS后正常派发；all4代码一致/旧foreign work+STRAY保留/ROOT300Gfree，机器证据runs/20261006_m1_vtimecot/machines_before_C_main{,_note}.txt。所有source+reader同host/C，不拼不同hostpilot，原samehost完成5源成本保留，budget0/3，预计4–8GPUh不是实测，原生获取另计。标准后台wait_C_main.log同时检查Slurm消失/Traceback/FAILED/readerDONE，无mainGT/指标/机制结论。37HL0独立narrow确认继续，未GPU。目标active。

37HL0一次独立narrowdelta确认PASS，docs/reviews/20261007_m1_rekv_HL0_delta.md/fulltraces：四actual36层FP32BF16native18/20全部包含nonemptyS/noLOCAL/clone/state，full333currentH0/rawPTS/pixel/runtime/query/selection严格无GT重放28895source/7missingLOCAL/522.824s PASS；原7臂default/L0子集数值精确，cost/resume/fail/peak/launch守门PASS。准备samehostlab3 originalfixed5真实8B，无HL0性能或机制结论。39为原池rank3 StreamingTOM已审候选，实际原文/官方CTR/OQM读取后准备spec与独立prototype算术；部分静动分组/uint4 isolatedCPU PASS，仅软件，无完整collector/reader/code review/GPU/GT。正式r6和全部旧预算不变；35C ROOT238继续完整333。

37HL0原fixed5同sc474398/Slurm239已提交，独立narrowPASS/作者CPU/full333currentH0无GT proof PASS与all4代码一致/lab3idle1.2T后正常派发；ROOT238另一个active，held193不动。完整source重建+H0identity+LOCAL-only读数计费，原方法/主门/预算不变；标准等待含job消失与失败，尚无HL0 GPU结果/GT/指标，full333未提交。

37HL0原fixed5 samehost/sc474398/239 DONE01:18:31/1:47/0:0，BOTHrun/input已ROOT回传，strict noGT preparePASS，authority runs/20261006_m1_rekv/history_local_smoke_analysis/{plumbing_summary,actual_intervention_summary}.json。H0全sourcekeys/query/selection/raw/native exact，HL0无history/REMOTE且真实LOCAL保留，G/S/stanceexact/10clones，全部158V真实改变/与H0不同；624source，81.407s processing/peak18.117GiB全部成本保留。完整333samehost准备提交，无HL0GT/指标/机制或新科学修订。ROOT35C/238继续完整333。

37HL0完整333同sc474398/Slurm240已提交，originalfixed5真实8B/BOTH ROOTreturn/strict PASS后正常派发，all4代码一致/foreignwork保留/lab3idle1.2Tfree；ROOT238另一active，held193不动。Fresh H0 source+exact H0identity+HL0单独查询全部计费，nativeG/S/stance/r6保留，无sharding/GT；1–2GPUh仍预测。只补原计划条件交互诊断，不能补救原失败novelty；no R2budgetspent/no指标/机制结论，完整BOTH回传/strict/唯一评测后判断。标准wait_HL0_main.log含Slurm消失与失败。

39原池StreamingTOM rank3完整原型/运行前spec已实现（原proposalPASS，不重启旧family）：静动CTR50tokens+uint4视觉/fullBF16文字源KV+last4与继承/真实LOCAL未压缩+逐层真实Q检索，无Probe/G/S/stance/r6不变。作者actual36CPU四model/two完整measurement/strict链及孤立vision、quant/成员、memory均PASS；真实全333当前rawPTS/PNG/nativepixel/IDs/3axis/source/LOCAL实际image-expansion与question span绑定PASS，28895sources/7359windows/7缺LOCAL，603.021s CPU，authority runs/20261007_m1_streamingtom/full_input_preflight/summary.json。完整+compressedfeaturesproof132.288GB估算，native/rep/JSON/temp另计，提交前须ROOT/host容量。一次独立Rule6code review进行中，未39GPU/GT/性能。37HL0/240继续完整333（约279/333），35C/238来源获取继续（约133/333）；正式r6/原全部门和预算不变，目标active。

39一次独立Rule6科学审查PASS（same-family provisional），docs/reviews/20261007_m1_streamingtom_code.md/fulltraces；4actual36/native18/20/F32BF16逐层独立dense GQA/三axis/causality与NumPy量化/text/history exact，2完整生产CPU链及失败/永久proof/corruption、actualnativeprocessor fixed5 624F/158W raw-token-question binding PASS，未GPU/GT/metrics。作者full333真实inputsPASS单独标明非独立复跑；准备originalfixed5 real8B，未39主性能。37HL0/240约322/333、35C/238来源继续，goalactive/正式r6不变。

37HL0完整333/sc474398/240 DONE02:34:57.639/1:12:12/0:0，立即BOTH回传ROOT中（inputs已完成/newruns约20GB传输中），未HL0GT/指标/条件机制裁定，须完整回传+strict+唯一评测。39原fixed5实际8B/sc474398/241已提交并运行，author/full333真实input/一次independent codePASS+all4code一致+lab3actualidle1.26TB后正常派发，ROOT238另一active/held193不动；全部source与reader同host，新模型源完整计费，前2视频完成，无GT/性能。ROOT容量计划余86.49GB(扣132.288GBfeatures及其它预算后，非实测保证)，full333仍守门后提交。正式r6/目标不变。

39 originalfixed5实际8B/sc474398/241 DONE02:39:55/3:38/0:0、BOTHROOTreturn3.213GB；ROOTstrict初FAIL为线程1对生成4，只有DPC末位诊断不等、科学分组选择完全一致，独立全624在4线程逐值exact。仅validator设置相同4线程/报告记录，保留全部exact条件/原失败成本；独立修复确认PASS docs/reviews/20261007_m1_streamingtom_group_replay_diagnosis.md。官方matchingruntime strictPASS r1_full_smoke_analysis/plumbing_summary.json，nativeallraw/G/S/stanceexact、624source/1099LM629vision/158newV/10clones/双静动路径真实/nonzero5688remote，peak18.153GiB；无GT/性能。完整333同host准备派发，forecast3–5GPUh不是实测/原input获取另计，budget0/3。37HL0 strict已齐开始canonicalfinalmetrics，35C/238来源继续，正式r6/goal不变。

37HL0 full333/240完整BOTHROOT+strict/canonicalDONE：HMM .899281/.690792/.762471(84)，HCS .731430/.685063/.657905(99)，withinvsnative+.011689/+.020556其它lossnoise，性能正向保留。权威runs/20261006_m1_rekv/history_local_main_decoded/HL0/metrics.json。HistoryWithoutREMOTE within仅+.001343/+.001566、jointdeletion+.001995/−.004664，仍无共同机制贡献门；HCS无history时REMOTE反而伤，rawV/max HMM下降而final上升，不能以dense-only升格novelty。完整raw/factorialauthority相应history_local_main_error_analysis/summary.json/history_local_main_analysis/summary.json，必要independentfactorialclaim解释中，预算0/3/正式r6/goal不变。39同sc474398/full333 Slurm242已RUNNING02:57–58，原fixed5真实8B+strict/独立线程fixPASS后all4代码一致/lab3idle1.2T/ROOTcurrentbudget余79.289GB检查，预计3–5GPUh未测，完整source成本/负结果保留；无39main指标/GT/机制。ROOT35C/238继续完整source+reader。

37完整factorial必要独立解释完成：C1/HL0共同performancepositive保留，C2/上下文替代/正向共同conditional贡献不支持；同原独立planner/mechanism实例非blind/samefamilyprovisional，原6HL0/30five-arm指标及333H0完整proof/currentLOCAL/nohistory/REMOTE/nativeparity独立复现。权威runs/20261006_m1_rekv/factorial_claim_review/。撤下原显式检索/逐层选择/源历史科学贡献，HL0仅development-selected输入简化参照；不再追加原救援controls、不自动archive正结果、不重置0/3、不goalcomplete。39full333242继续实质性新机制；35C238已完成HMM来源并进入HCS来源，正式r6不变。HL0实测58551LM29228vision/59.00minprocessing/67.60minstandalone/peak18.098GiB，全部source/native获取与分配/验证/I/O另列，未效率结论。

40原池MuKV rank4一次proposalPASS候选开始source/spec准备，experiments/20261007_m1_mukv/。实际原文eq1–9/7.2和官方源核读发现code默认diff/highpass逆FFT/末tokenK/初始cache与paper定义不同，已明确paper-anchored literal FFTbin+meanQ+allpast同grain历史，不写数值复现。运行前完整spec冻结：当前8s四个真实分点(1/8、3/8、5/8、7/8)、segment/frame/4quadrants独立source最多6WLM(非3W)+W未评分probe，.8/.1/.1保留、λ.3coarse rerank/每grain最终2块、nativeG/S/stance/max/r6原样，两语料同一。isolatedFFT/coherence独立数学CPU检查PASS仅软件；完整模型链/独立CodeReview/真实输入/GPU/GT未做，预算未用；不重启旧family/不停止goal。39/242约73/333完整实验继续，35C/238来源约234/333，均无新主指标；正式r6不变。

40 MuKV fullsource/read computationalprototype CPU两actual36层F32native18/BF16native20 PASS：12actualsourcevision/18sourceLM(6/window)、三grain/四真实空间quadrants、all earlier samegrain历史且siblings排除、lastLMattention+literalFFT、1未评分probe及6块一致性context、LOCAL全3DeepStack/nativeS/KV/rope/clone exact。来源runs/20261007_m1_mukv/model_cpu_checks/summary.json，仅toyTokenizer/randomweights，不是8B/语义/性能。实际原fixed5 CPU取帧缓存/RAW RGBPTS重放已ROOT完成，无GT。测量/严格validator/唯一评测wrapper尚待，未independentcode/GPU/GT/metrics，预算未用；39/35完整主任务继续。
