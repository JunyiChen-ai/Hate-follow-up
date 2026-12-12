# Visual coverage native 时间原点兼容性修复：独立窄确认

2026-12-13。**PASS。** 仅确认 `prepare.py` 此次 origin/--resume 修复；不重审算法，不改冻结报告，未实际解码重采失败视频、未读取 GT 或运行 GPU。

失败记录 `input_preparation/metadata_failure.json` 显示 yt_5yZByxbH8cg 的 current container origin 为−0.007秒，native-cache origin为0，decoded count和entries数量均6090；展示的逐帧差异是相同 absolute PTS/尺寸但相对time偏移+0.007秒。修复目标是维持冻结 native 的坐标系，而不是接受新的偏移坐标。

实现对**所有视频**统一从可信旧 metadata 读取 finite origin，使用 `absolute_pts-native_origin` 重新计算 time。没有针对 ID、语料或标签分支；current container origin 仅记录到新 metadata，不用于选择帧。旧 `if origin is None` 因此前强制转 finite float 不再触发，不改变规则。完整 entries（含 index/PTS/time/absolute/time_base/尺寸）、origin、decoded count 的逐值相等断言保留；native selected indices 子集断言也保留。真实绝对 PTS、帧数、尺寸或其它字段若发生变化仍失败，未放宽精度容差或丢掉失败字段。

新增 metadata 明确记录 `time_origin_rule='trusted native cache origin'` 和 `container_origin_current`。此前完成记录已经通过旧的 origin/entries exact 断言，因此复用它们仍是同一 native 坐标系；HateMM 已核验215条不因本修复被重新定义。修复后的剩余缓存仍需完成规定的逐图片 parse/native像素核验。

--resume 只对存在完整 metadata 的目录尝试跳过：重新检查 dataset/ID/duration/source_fps/GT_read、完整 native metadata 对应关系与所有 selected 图片存在。失败不跳过。对于无 metadata 的非空目录，main 明确抛错要求先保留，既不删除也不覆盖；将部分失败 PNG 归档到 runs 属主 agent 的后续操作，本确认没有执行移动。resume 的图片存在检查不代替正式 pixel verifier。

独立实际执行 acquire/main 的 CPU synthetic witness：模拟 container origin−0.007、旧 origin0和三个已知 PTS，生成 PNG；结果完整 entries 精确等于旧坐标，dense indices为[0,1,2]。随后 --resume 正确 SKIP_VALID；无 metadata 的非空目录被拒绝且保留原文件；故意修改可信旧 entries 后 resume 断言失败。证据 `runs/20261213_visual_coverage/check/origin_fix_independent/result.json`。

未发现修复引入的实质 bug，可在先保留失败目录后恢复原计划采集。本结论不预先保证失败视频真实全帧重试或后续像素验证一定通过。
