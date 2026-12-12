# Qwen3.5 完整输出核验工具：独立窄审

2026-12-13。**最终结论：PASS，三项成本核验缺口已窄修并独立复验。** 范围仅 `verify_full.py`，不重审推断/score，不等待真实完整输出，不运行GPU或读取GT。报告在本次尚未冻结期间更新，未提交。

## 首轮发现

**修复前曾需补三项成本核验断言。** 首轮合成前馈实际确认原脚本会接受：

1. verification_calls/images/tokens均0，但verification_seconds=1。它与正式无验证运行的成本语义不一致，却只受到非负检查。
2. peak_gib=NaN。该字段未作finite检查，Python max可将此值隐藏为既有峰值0，误报有效显存统计。
3. input_tokens=0。完整图文forward的总输入token必然是正整数，当前仅检查非负。

这些是核验工具的拒绝路径问题，不是证据表明正在运行的Reader输出已错；不要求因此中断或重跑推断。已向作者及时回报，仅需补对应断言再窄确认，不重开一般审查。

## 已通过的范围

固定215/118成功native cohort与新输出精确ID集比较，并拒绝重复新ID；每行dataset/duration/窗口start-end与native一致，speech missing pattern一致，V/S/G finite，z=max(V,S)及ownstance符号匹配。模型名/nonthinking/stance_cache_tokens=None、config无cache/无verify、严格loading字段及completion视频数均有检查。

正式calls=1+N+S，同时对照行calls与cost.model_calls；图片总次数由真实source global frame数量×calls加各窗实际local图片数计算，未误将global prefix只计一次。4fps预览curve长度按Reader的ceil协议检查，最终评分floor协议不在本工具重实现。三项验证调用/图像/token计数为0、verification记录为空已检查。工具不加载GT、重新编码图片或复制指标逻辑。

## 独立合成证据

使用215个合成记录实际执行main，将frame_paths/local_frames替换成已知20全局+2局部的输入几何fixture；有效记录通过。重复ID、错误model、错误调用数、错误窗口边界、额外speech均被拒绝。逐一改变上述三个cost字段，当前均被接受，复现了缺口。证据 `runs/20261213_reader_q35/independent_full_output_review/pre_fix_checks.json`，同目录保留有效合成source。

真实全量Reader尚未由本审查核验；该工具的verification.json只有在成功完成全部断言后才写出。此报告不修改任何冻结报告或推断代码。

## 三项修复的独立窄复验

作者仅补：verification_seconds必须0；peak_gib必须finite且非负；input_tokens必须严格int（不接受bool）且大于0。原推断/score未改，未重开一般审查。

重新实际执行同一215视频合成fixture：有效记录仍通过；verification_seconds=1、peak_gib=NaN、peak_gib=-1、input_tokens=0均拒绝。另核对100.0及True也被严格int检查拒绝。最后恢复有效fixture并再次成功运行。证据 `runs/20261213_reader_q35/independent_full_output_review/post_fix_checks.json`，修复前证据保留。

已解除本轮阻断，可将修复后的工具用于完整回传结果核验。该PASS不提前断言真实215/118数据已通过；正式运行仍须检查成功退出、DONE及其verification.json。
