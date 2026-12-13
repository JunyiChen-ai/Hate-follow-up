# Q35 R4 moderation question：独立窄审

结论：**PASS，允许进入独立实际 GPU 见证；尚未证明预训练 GPU 数值正确性或性能。** 本次只审 full_read 的问题选择 delta、launcher 第五参数和 verify_full 兼容性，不读 GT/指标，不运行 GPU，不修改方法。

`read_video` 默认 global_question=scope，显式 choices 仅 scope/moderation；单一 question_text 同时传给完整 global conversation 和 own history 中的 user 问题，history assistant 仍由该次 global margin 符号生成。moderation 文本直接取共享 `src.mllm_judge.VIDEO_QUESTION`，没有新措辞、第二模型或第二 G 混合。scope_history=none 时只移除历史，global 仍采集计费。逐行 extra 记录 global_question_name，主配置同时记录标识与实际文本。

`forward` 的源码与 HEAD 修改前完全相同：完整官方 conversation、每次 reset rope、use_cache=False、返回 cache 必须 None、FP32 head 与完整计费/可选 replay 保留。此次未切换回此前失败的缓存路径。图片/ASR/局部问题/缺 S 分支均未变。

独立 CPU fixture 使用本地真实 Q35 AutoProcessor 官方 nonthinking template，采用合成两窗与一次缺 S，替换模型 forward 为输入记录器。默认调用的全部消息、官方渲染文本、token 数及文件列表与 HEAD 旧 read_video exact。moderation 的 global 和每次 own local 对话，相比 scope 仅替换对应完整问题文本，局部文件/问题/前缀相同；none 模式的 local 不含任一 global question history。实际输出记录了正确问题名，缺 S 仍省略。最初 fixture 将 ASR 写成 dict 而共享 API 要求 tuple，已仅修正审查 fixture 后通过，无作者代码变更。

launcher 将第五参 `${5:-scope}` 传给 --global-question，第四 scope-history 和第三 limit/verify 语义保持。因此省略第五参仍为旧 scope；R4 注册应传 own moderation。使用同一 full_read.py、Slurm 分区及日志路径，无新启动绕行。

verify_full 用 extra/config 两侧 get(...,'scope') 核对身份，旧源无字段兼容 scope。独立 215 条合成完整 fixture：legacy 无字段、显式 scope、显式 moderation 均通过；一条记录 scope 与配置 moderation 不一致被拒绝。该工具核对的是身份字段一致性，不从输出重新证明实际 prompt 文本；真实文本输入与 replay 的验证应由后续 GPU witness 完成，不能用标签字段一致性替代。

独立证据：`runs/20261213_reader_q35/independent_moderation_review/{check.py,checks.json,verify_check.py,verify_checks.json}`。未加载真实模型权重推理或读取图像内容；此 CPU 检查证明本次消息组织/模板 delta，不冒充 GPU 实测。保持 R4 revision3/3、原最终门及非 novelty 定位。
