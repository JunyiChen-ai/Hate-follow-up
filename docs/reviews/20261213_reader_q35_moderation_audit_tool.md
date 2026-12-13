# Q35 moderation 干预报告工具独立窄审

结论：**PASS，仅限完整源已通过 verify_full 后的两轮对应审计。** 审查 compare_moderation.py 与 full_read/config/verify_full schema，独立运行合成 fixture；未等待 HMM2823 完成、读取 GT/指标、运行 GPU 或覆盖已有结果。

old config/record 缺 global_question_name 时兼容 scope；new 必须明确 moderation，配置实际文本必须等于共享 VIDEO_QUESTION。两侧 config 都要求 own history、无 cache、非 thinking、非 verify，dataset 正确；逐记录要求相同 Q35 model、non_thinking、cache_policy，old legacy history 兼容 own，new 显式 own。与实际 full_read 的字段一致，窗口 i/start/end、cost 字段均由当前 producer 提供。

完整 215/118 行数及唯一 ID、两侧 ID 集合、dataset/error、completion 数量、duration、逐窗几何和缺 S 一致检查符合预期。省略 z_speech 与 null 均由 get 处理。G/stance 和局部值允许改变，仅记录 changed 与 stance_transitions；不能沿用 R2 global exact 或119-token阈值。model_calls/images 要求对应相等且 verification_calls=0。输入 token 差和逐视频差/调用数仅为诊断，未要求正数、常量或指定119，符合本次问题变更。

报告中 observed_token_difference_per_call 是**各视频总 token 差÷该视频总调用数的去重集合**，不是从逐 query proof 推出的每次删除量。calls 包含 global；此处 global 和 local history 的问题都改变，使用总调用作该描述性比值合理。geometry_missingness_images_calls_exact 指脚本所比较的几何/缺失/计数，不证明图片内容或实际渲染文本相同。

verify_full 在本工具中只检查 verification.json 存在，并未重执行其 finite/载入/源图计数等核验；旧 scope 的实际问题文本也不在此重新证明。这不替代已注册完整源 verification 和真实 GPU input witness，不能单独对任意目录宣称真实输入有效。输入验证前置完成后，该工具的职责是两轮干预对应及变化报告。

独立 215 条合成 schema fixture：正常和负 token 差均通过，G 改变215条、汇总调用数及诊断比值正确；错误 question 文本、history、ID、窗口边界、缺失、calls、images、重复 ID、completion 不足、无 verification marker 均被拒绝。已有输出在开读源前拒绝且原内容保留。第一次复用旧 verifier fixture 没有 window i，补上实际 producer 已存在的字段后重跑；这是 fixture 修正，不是作者代码问题。记录保存在 `runs/20261213_reader_q35/independent_moderation_audit/{check.py,checks.json}`，失败 fixture 也保留，没有改推断或旧报告。

未发现本次窄范围内改变观察的阻断问题。PASS 不表示完整 R4 数据已到、性能通过或任务完成。
