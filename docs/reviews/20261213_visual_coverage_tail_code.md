# Old-input elapsed-time key control：独立窄审

2026-12-13。**PASS。** 范围仅新增 `tail_control.py` 与 README 的对应登记，不重审正在采集的三视图 R1，也不授权将结果与 density 组合成已选 R2。未读取真实 GT、未执行真实语料评分或 GPU，未修改代码及旧报告。

参数 dataset 限 HateMM/HateClipSeg；原始 V/S/G 固定来自 20261209 native Reader，成功记录数断言215/118。每窗取可用原始 V/S margin 的 max，以 `end-start` 秒数为权重，要求所有权重正且总和等于 duration。`np.average` 正确计算 `sum(seconds*max(V,S))/duration`；再除该新均值在全部同语料视频间的标准差，不中心化。signed-global 分支加原 G/原 G 跨视频标准差，无额外拟合、阈值或 global 权重。缺失 speech 不进入 max。

后验固定读取 `reference_scored/<DS>/results/native/{hmm_fixed,hsmm_fixed}/raw_posterior/predictions.jsonl`，ID 集等于原始 Reader cohort；duration、floor(duration×4) 长度和 finite 曲线均验证。脚本不重新运行发射、decoder 或时间映射，只对固定帧曲线取 average rank，保留原大小次序与 ties，然后加视频常数。因此两种 key 读出的视频内 ROC 应与各自 reference 相同；任何 pooled 差异包括时间加权与新标准差对秩幅度相对比例的共同影响，不能只归因于“短尾纠正”。README 已登记新标准差及 key-only 控制。

两个 decoder × 两 key + 两共享 key-only = 每语料六行、两语料十二行。key-only 为同长度视频常数。预测句柄全部关闭后才调用唯一 canonical `src.eval.evaluate_four_datasets.main`；GT 路径仅传入该评测入口，不进入权重、尺度或分数。新输出目录要求不存在，不覆盖 reference 或三视图结果。无模型调用，也不组合新模型输出，符合该独立无标签读出诊断范围。

独立实际执行 main：用215个合成视频满足固定 cohort 检查，每视频8秒首窗与0.5秒尾窗，包含缺省 speech 与固定 posterior ties；直接按 `(8*x+0.5*y)/8.5` 计算期望值并核对六路全部输出。最大公式误差0，非 key-only 曲线的 rank/ties 完全保持；拦截到六次 canonical evaluator 调用而未访问 GT。证据 `runs/20261213_visual_coverage/check/tail_independent/result.json`。

未发现会改变本轮观察的实现 bug。结果应与相同 decoder 的原等窗口 reference 比较全部三指标；本 PASS 仅允许这项登记诊断，不代表改动中的 density 实验或最终晋级结论。
