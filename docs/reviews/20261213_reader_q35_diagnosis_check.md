# Qwen3.5 HateMM 事后诊断与转录：独立窄审

2026-12-13。**PASS。** 仅审 `diagnose.py` 及 README 已完成 HateMM 的指标/CI/成本/例子转录；不改方法、推断、论文，不提交，不等待或改变HCS2818。按任务授权只读GT用于事后核验，未让标签进入任何方法计算。

## 诊断代码与独立复核

代码直接调用唯一 `src.eval.evaluate.within_video_macro`，按video单独传入GT和对应预测，没有复制ROC计算。GT只选test；negative=全0，positive=全1，mixed=同时有0/1。全部五个prediction来源先要求ID集一致；undefined within保持None，不将全正/全负视频当作0.5纳入macro。delta为main−locked，最坏/最好只在within定义的视频中排序。

独立读取本次215视频预测、GT及diagnosis，确认GT/预测/报告ID完全一致，五路全部长度与GT相等，无canonical截断导致的分组差异。分组精确为130 negative、84 mixed、1 positive。对每视频五路重新调用canonical within，全部与存档值精确相等；main/raw/signed的整条rankdata排序及ties也逐值相同，验证了“保序”而不仅是相同一个ROC标量。

engine/full_read/read不import诊断或GT，score仅在最后canonical评测调用传GT路径；diagnose输出独立diagnosis.json，未写预测或修改参数。GT分组均值和worst/best是development-selected事后解释；不同readout的原始数值尺度不同，group mean不能当作跨readout校准质量的证明，单视频坏例也不能单独证明失败机制的因果归属。

## README转录核对

canonical metrics核实（ROC/AP/within，百分数）：main `90.678546/72.498946/77.858207`；key-only `90.052448/69.407703/50`；raw `88.560266/67.968899/77.858207`；signed `90.896345/70.794360/77.858207`。locked为 `90.226947/70.699297/76.897240`，main差值 `+.451599/+1.799649/+.960967` pp，均与README相符。

`paired/HateMM/full_key/intervals.json` 对应 Full−Key：AP `+3.091243 [.806413,5.256781]`，ROC `+.626098 [−.055426,1.461490]`。full_locked对应AP `+1.799649 [−2.969674,6.738851]`、ROC `+.451599 [−1.471279,2.560290]`、within `+.960967 [−2.114412,4.022879]`；README全部正确。Full−Key AP区间为正，不能外推为对locked模型替换优势；后者三项区间均跨0，README的限制正确。

`runs/20261213_span_audit/reader_q35_r1/HateMM/intervals.json` 的六个within配对差及区间均与README按三位小数转录一致：HSMM `−.100 [−1.578,1.153]`，independent `+6.194 [2.510,10.128]`，moving `+5.130 [1.308,9.098]`，Gaussian `+4.355 [.610,8.129]`，median `+5.877 [1.948,10.048]`，locked `+.961 [−2.157,3.824]`。相关configs为seed20261213、2000次；within-only的84个mixed视频与全指标bootstrap的215个视频抽样母集不同，不能要求区间逐位相同。没有固定HMM优于HSMM的证据主张。

HateMM/results/verification.json与completion核实7415正式调用、163017图像次数、28247067输入tokens、峰值18.931780GiB、验证耗时0；G/V/S时间之和4722.668026秒、load3.489955秒/process4729.499889秒，与README一致，formal比3948.4秒预测高约19.6%。本审查未重新执行GPU或整套bootstrap，只核查原文件转录与含义。

## 三个例子与边界

- hate_video_347：GT54帧中52正/2负，正帧区间为[0,13)秒，GT数组覆盖13.5秒；locked/main within为.807692/.192308。实际第二窗口到13.722993秒，README所述13.5是GT数组长度，不能混作媒体duration。仅两负帧使macro within对窗口顺序敏感，解释成立。
- hate_video_408：GT212帧、12正帧恰在[50,53)秒；within .5→.02。末窗S为−5.003382，最大S出现在[24,32)秒、+.351383，原生输出支持README描述。
- hate_video_279：within .145→.855，global margin−4.801044，与README一致；局部排序改善并不证明视频级判别改善。

独立证据 `runs/20261213_reader_q35/independent_diagnosis_review/checks.json`。未发现影响当前HateMM观察或结论的实质bug/转录错误。该PASS仅核验已完成一语料证据，不能当作两语料共同门或最终晋级通过，也不授权根据它改变正在进行的HCS配置。
