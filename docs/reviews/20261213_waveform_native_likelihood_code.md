# Waveform study R3 native likelihood：独立窄代码确认

2026-12-13。**PASS，未发现阻断问题。** 仅审 `experiments/20261213_waveform_only/native_likelihood.py` 与 README 的 R3 事前登记，复核其直接依赖的同目录 score 工具和共享 fixed_binary_logodds；不重开 novelty，不改变已归档候选4。不读取真实GT、不运行真实语料指标/GPU、不修改作者代码或冻结报告。

## 实际计算

输入 x 直接由原生 `z_visual`、可用 `z_speech` 与严格 waveform-only `z_audio` 组成；missing S=0，finite断言覆盖全部 x。没有 empirical CDF、norm.ppf、乘2或新温度。separate分别将 V/S/A 原始LLR以系数1交给共享固定链后OR；product将 S+A 作为一个链的原始LLR，与V链OR；no_audio只使用V/S两链。k1/k2均用共享 fixed_binary_logodds 默认mean10窗口，与注册固定80秒/HMM及phase2控制一致。raw_posterior实际为posterior logodds，不是校准概率。

三种原视频key为 raw_three meanmax/std、native_window meanmax/std、native_signed加G/stdG。consistent_raw_OR使用当前结构**未解码**的原LLR通道OR logodds，按原8秒窗口等权平均，再除自己的跨视频std；separate、product、no_audio分别使用三独立通道、V与S+A、V/S。这是明确登记的窗口测度，不是duration加权。每个结构的key在k1/k2之间固定；每个posterior上的key+centered-rank读出保留其within顺序及ties。四个key-only均为对应视频常数。

no_audio的consistent/native_window/native_signed及raw_posterior确实不包含A；raw_three仍含A视频key，只能称删除音频时序贡献，不能称完整音频删除。README已经正确区分。这次使用原始跨模型logodds不自动带来共同校准或条件独立性保证；这是待实测的建模假设，不是本代码检查的先验STOP。

## 对齐、输出与GT隔离

固定原native源与waveform源，要求ID集一致且215/118完整；read拒绝重复成功ID。核对waveform模型名称、duration与完整窗口start/end序列，strict zip防长度截断。逐窗frame映射直接复用已审frames：floor(duration×4)帧中心、每帧恰一次覆盖、finite输出。无Omni、ImageBind或新模型来源；同目录import不跨实验，核心时序来自src。

3结构×2k×(4key+raw+4key-only)=54文件/语料，108合计。输出目录要求不存在；全部预测关闭后才调用唯一 evaluate_four_datasets，每个文件一次。GT只交给最终评测，未进入发射、key、std或任何选择。config/timing记录原始来源、系数1、缺失规则、固定参数及0新增模型调用。实际 HateVideo CLI `native_likelihood.py --help` 成功。

## 独立CPU证据

实际运行main处理215个合成视频，每视频8秒+0.5秒尾窗，含缺失S；拦截canonical入口不访问GT。得到54输出/54评测调用。独立枚举两个窗口的k1二状态、k2四substate路径，并用直接概率OR对照三结构原始posterior，最大logodds误差 `1.3322676295501878e-15`，验证原始系数1及缺失中性值实际进入推断。

再仅对A作非线性替换，运行同一合成main：no_audio的raw_posterior、consistent/native两key及其key-only逐值不变；no_audio/raw_three改变，验证其确实仍携带音频视频key。证据 `runs/20261213_waveform_only/check/native_likelihood_independent/result.json`，同目录保留两组合成输入/输出。未生成真实候选指标。

允许执行已冻结R3诊断。主配置仍为separate_k1/consistent_raw_OR；本PASS不预判有效性、不授权按语料选配置或以细小过线替代既有全门/CI/必要性判断。
