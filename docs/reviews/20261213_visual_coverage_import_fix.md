# Visual coverage CLI 导入冲突修复：独立窄确认

2026-12-13。**PASS，命名冲突已修复。** 仅审查 `coverage.py` 改名为 `inventory_frames.py`，未修改冻结的原审查报告，未运行真实评分、GT 或 GPU。

原失败日志 `runs/20261213_visual_coverage/reference_scored/run.log` 确认：真实 CLI 将脚本目录置于 Python 导入搜索路径，`score.py → src.temporal → numba.misc.coverage_support → import coverage` 误加载同目录 inventory 脚本，执行其顶层 mkdir，因既有输出目录触发 FileExistsError。失败发生在 score 的 main 之前，未产生该次评分。此前合成导入测试没有复现真实 CLI 的脚本目录搜索路径，这是原检查的覆盖遗漏。

独立读取已提交原脚本文本并比较，改名后的文件与原文件完全相同，仅自身 code provenance 路径字符串替换为 inventory_frames.py；不存在指标、输入、评分或 inventory 算法变化。旧 coverage.py 已不存在。同目录 __pycache__ 不会在源文件消失后以这种方式继续遮蔽 coverage。

使用真实环境与真实入口执行 `/home/jehc223/miniconda3/envs/HateVideo/bin/python experiments/20261213_visual_coverage/score.py --help`，正常打印 argparse 帮助并以 0 退出，证明此前失败的顶层 shared-kernel/numba 导入路径已经通过。另将该实验目录显式放到 sys.path 首位：`find_spec('coverage')` 返回 None，numba 正常处理这个可选依赖缺省情形，shared fixed_binary_logodds 导入及三点 finite 小例调用通过。未执行 inventory，不重写已有 inventory 输出。

证据：`runs/20261213_visual_coverage/check/import_fix/result.json`。本确认只解除 CLI import blocker，不代替后台 retry 的完整输出与 native 数值复现检查；GPU reader 未走此次 src.temporal/numba 导入链，未发现需要因此重跑已启动输入采集的依据。
