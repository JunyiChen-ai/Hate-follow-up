# Shared states native-sign initialization：独立窄审

2026-12-13。**PASS。** 仅审初始化、默认兼容性、iid 路径及 runner 参数传递；未重开 proposal，未真实语料拟合、读取 GT、评测或运行 GPU。

`native_signs` 只赋初始路径标签：2×(V>0)+(S>0)，零与 NaN S 在这一步为非正。原 x 数组未被改写，之后 emission/sufficient-statistics 仍按 finite mask 忽略缺失 S。它没有把缺失值变成实际零观测，也没有把状态语义固定为四种 carrier。

初始仅使用 0–3 四个标签，但后续 beta、transition、Gaussian mean/variance 的参数空间仍为 K40，使用原 priors、collapsed MH、条件抽样和 semantic mean-sign 规则；不存在只允许四类、固定正负 mean 或禁止访问其他状态的约束。改变初态会改变有限链轨迹，不改变解析目标后验；能否改善混合仍需真实数值验收。

默认 `initialization='kmeans'` 保留。iid+kmeans 直接委派原 mixture sampler；iid+native_signs 使用相同 iid 参数更新，A 的每行与 pi 都等于 sampled beta，且禁止进入 Markov MH sweep。完整 runner 对 full/iid_shared/order_permuted/no_sharing 均传 initialization、写入 config；精度四项门及 capacity 未变。

独立 CPU 检查在 `runs/20261213_shared_states/independent_initializer_delta/{check.py,checks.json}`：

- 将当前默认与已提交旧 collapsed_fit 在同一短合成输入、seed、Markov/iid 两模式下运行，全部 retained parameter draws 逐值精确相等。
- 在第一步更新前捕获 sign 初始化，覆盖四符号组合、零、缺 S 和 ragged padding，得到预期 [0,1,2,3,2,0]；缺失 x 仍为 NaN，padding z 仍为 −1。
- iid sign 的实际短合成 fit 中将 MH 函数设为一调用即报错，运行通过；保存 40 个 state 的参数，A/pi 与 beta 精确一致，mh 列表为空。
- 省略 initializer/new initializer ×四 arm 共八条实际 CLI mock 路由，fit 参数及 config 均正确，默认记为 kmeans，precision 字段保持 .005/.02/20。

`launch/sign_cpu.sh` 是独立入口，固定 K40 和 `--initialization native_signs`，第四位置参数仍是 initial/long，未改已有活动 launcher。原拟合代码的缺失处理与正式评测路径未变；所有真实运行继续要求统一两语料 schedule 和指标前数值门。此 PASS 不把符号初始化优先于旧初始化解释为性能选择，也不提供收敛保证。
