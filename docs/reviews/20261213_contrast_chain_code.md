# Contrast-chain 已知强平滑对照：独立 Rule 6 code review

结论：**PASS，仅限已知控制/诊断的代码正确性。** 审查 `model.py`、`score.py`、`check_math.py`，不重开 novelty：此前 proposal STOP 仍有效，这不是候选 5。本次没有改作者代码/论文、运行 GPU、读取真实 GT 或产生真实控制指标。

## 推断与控制

`chain_logodds` 对 unary `u*y` 和相邻不一致惩罚 beta 做双向二状态消息传递，初态等质量。`transfer` 是该对称 pair potential 的 log-odds 消息，正负号与左右递推一致，使用 logaddexp 避免直接指数溢出。独立实现逐路径能量求和，N=1…7 各 9 个随机例，共 63 例，最大误差 1.0658e-14；逐例验证 beta=0 返回 unary、常数 log9 与共享 `fixed_binary_logodds` k1 一致。作者的 72 例是另一个检查，未冒充独立证据。

`edge_penalties` 的尺度仅取该视频双侧观测均存在的边；有效边按指数平方差减弱，触及缺 S 的边保持 log9。无有效边、零方差、单窗口返回基准权重。独立非连续有效边例核对尺度 23/4、缺失边恒定、mean 使用有效 beta 的均值，shifted 仅将有效位置上的 beta 循环移动 floor(M/2)，不动缺失边并保留有效权重多重集。`edges.json` 记录实际改变边数，可辨识无效移位。

OR 使用 `logsumexp(v,s,v+s)`，与独立二状态 posterior 的 OR odds 一致。pre 三种平滑各自作用于 V/S 再 OR；post 三种先 OR 再平滑，nearest 边界和注册窗口参数一致。fixed k1/k2 调用唯一共享函数。独立检查全部 12 个 dispatch 与相应公式逐值一致。

## 输入、输出及评测

默认源为原 8B 缓存；按语料独立建 V/S 秩池，只收入实际非缺失值，缺 S unary 保持 0，不参与 rankpool。视觉必须完整。视频记录要求固定数量和 ID 唯一，输出沿用源 ID/duration/windows；4 fps frame-center、floor 网格，逐帧覆盖必须恰好一次。评分计算路径没有 GT 加载；标签仅由末尾 canonical evaluator 读取。

native key 使用原始 V/S 可用值逐窗 max 的视频均值/语料 std；signed 增加原 global/std；raw posterior 不加 key。前两者加相同的 centered frame rank，key-only 含两种 key 和 global，合计 12×3+3=39/语料。没有新模型 ensemble。

独立用 215 条合成视频运行实际 `score.main()`，含省略 S 字段及 1.125 秒尾窗，将 canonical `main` 临时替换为只检查参数/写虚拟记录的记录器：39 个唯一预测路径各调用一次，语料/GT-dir/out 路由正确，各输出 215 唯一 ID、36 个有限帧分数；12 个 decoder 下 raw/no-global/signed 的视频内秩与 ties 全部一致。没有读取 GT。虚拟 metrics 的 0.5 仅为接口 fixture，绝非真实指标。

真实运行在全部 canonical 评测后，对 fixed_hmm/signed_global 的三个指标与固定 reference 使用 atol=1e-12、rtol=0 比较；失败不能产生 DONE/reproduction 成功记录。`all_exact` 另记录逐值精确相等。因此该门是数值容差核对，不能在 all_exact=false 时宣称 bitwise exact。本次未执行真实六格复现，其通过仍是解释性能前的必要条件。

## 证据与边界

独立脚本及结果：`runs/20261213_contrast_chain/independent_review/{check.py,checks.json}`；合成输出在同目录 `synthetic_scored/`。未发现改变注册观察的阻断 bug。当前检查不证明真实 cohort 数据完整或性能收益，也不替代正式复现门。

若后续没有通过原注册适配必要性与 whole gates，不得因这是已知控制就保留不受支持的复杂权重或声称其必要；本报告不降低这些门，也不将已知平滑晋级为新方法。
