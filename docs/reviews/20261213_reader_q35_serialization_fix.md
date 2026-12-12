# Qwen3.5 loading-info set 序列化修复：独立窄确认

2026-12-13。**PASS。** 仅核对此次runtime修复，不重开模型/输入审查；未运行GT、GPU或真实权重推理，未修改冻结报告。

原 `slurm_2814.out` 的异常明确位于 `json.dumps(j.loading_info)`，类型为set不支持JSON；发生在模型加载返回后、window循环之前。它不是已完成的GPU数值witness或新模型结果。

独立用git已提交原文本对照当前文件，确认 engine.py 仅追加 `serialize_set`，read.py 仅导入该函数并在loading_info写出时设置 `default=serialize_set`。原missing/mismatch/error及unexpected mtp限制逐字保留，缓存、推断、BF16设置和0.1阈值无变化；撤回的conversion_errors新guard未残留。

本地实际HF5.15 `LoadStateDictInfo.to_dict()` 返回missing/unexpected/mismatched sets与error_msgs列表。独立构造真实该类，含两个非空mtp成员和空错误字段，经新default序列化再解析：成员完整、排序确定、所有原字段保留、空set变空列表；不支持的object类型仍抛TypeError，没有默认转字符串而吞掉诊断信息。集合转列表仅改变可记录形式，不修改加载对象或放宽其检查。

另读取实际HF实现：to_dict明确不导出conversion_errors；`log_state_dict_report` 对非空conversion_errors产生报告后抛RuntimeError。此次删除无效自加检查不是把转换错误变成成功。现有loader仍负责在返回前拒绝此类错误。

独立证据 `runs/20261213_reader_q35/independent_review/serialization_fix/result.json`。可继续由另一reviewer进行新的真实GPU witness；本PASS只解除序列化阻断，不承接此前失败job的数值正确性。
