# 2026-12-16 · Results Freeze

主机 sc474397（uoa-lab1），HateVideo 环境。结果和日志根目录为 `runs/20261216_freeze/`。结论与改稿顺序见 [冻结说明](../../research-wiki/20261216_results_freeze.md)。只读原稿，未改变方法、超参数、评测器或论文。

## 核查问题和协议

- 核查旧附录的小参考池与跨语料结论能否沿用。旧方法的结果不能直接转录，改用固定 8 秒、μ=λ=1 的修复版。输入为 `run.load_source` 指向的已有 Reader 输出，具体路径在各目标的 `reference/*/config.json`。不增加 Reader 调用。参考池估计不读 GT。逐帧检查同域全池预测与 `runs/20261213_hatespan_fix/*/results/full/predictions.jsonl` 一致，绝对容差 1e-12。
- 每目标 43 组。1 个同域全池，2 个异域全池，另有 4 个池大小 × 5 个种子 × 2 种纳入规则。ID 排序后用 NumPy default_rng(0…4) 无放回抽取 10、20、50、100 条。pool 固定池，exclude 在查询视频入池时用同一抽样轮预留的一条池外视频替换它，逐条重估。五种子的样本标准差描述参考池变化。每轮共用大部分参考视频，无法据此证明流式部署或统计等效。
- 跨域使用源池的两路经验分布、两路一阶自相关和 G、M 的均值与标准差，核对源池 ID 与源域全池一致，源目标 ID 无交集。目标视频仍使用本片完整上下文。DeHate 源池 1,341 条，实际评测 1,151 条。六个有向迁移等权，三条对角线另算。
- `controls` 复核三个与新机制兼容的消融。shared_chain 合并两路发射势，持续性仅汇总各链内部相邻对。mean_key 对可用模态取平均构造 M。unbounded 按全池逐帧局部偏差的标准差缩放。另保留 Full 作一致性检查。
- 弱监督原存档 `runs/20261209_unified_elegant/cross_corpus_weaksup/*_summary.json` 缺逐帧预测。用原有 `runs/20261008_baselines` 源域 best checkpoint，种子 234、2025、3407，只推理。每个模型 3 源 × 3 目标 × 3 种子。GT 用于评测与帧数对齐。统一评测后对比各原始种子记录，差异按百分点报告。主表另用 oracle-B，不能混用。
- 当前结果均为 development-selected。GT 用于评测、诊断、配对区间和案例展示，不参与 HateSpan 拟合或阈值选择。配对重采样固定预测，按视频抽样 2,000 次，种子 20261213，报告未作多重比较校正的 95% 区间。评测和区间分开保存。

## 复现入口

仓库根目录执行。以下是空输出目录下的命令，已有结果只运行最后一步制表。长 CPU 批次通过 setsid nohup 脱离终端，日志和 PID 落在各运行目录。GPU 部分只通过 Slurm 提交，原作业 2948。

```bash
D=experiments/20261213_hatespan_fix
E=experiments/20261209_unified_elegant
R=runs/20261216_freeze
P=$HOME/miniconda3/envs/HateVideo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
for ds in HateMM HateClipSeg DeHate; do
  for group in reference controls; do
    dest=$R/$group/$ds
    mkdir -p "$dest/ci"
    if [ "$group" = reference ]; then
      script=reference_freeze.py
      arms=()
      for src in HateMM HateClipSeg DeHate; do
        if [ "$src" != "$ds" ]; then arms+=("from_$src"); fi
      done
    else
      script=freeze_controls.py
      arms=(mean_key shared_chain unbounded)
    fi
    "$P" -u "$D/$script" "$ds" > "$dest/run.log" &&
    "$P" -u "$D/evaluate_arms.py" "$dest" >> "$dest/run.log" &&
    "$P" -u "$D/paired_arms.py" "$dest" "$dest/ci" full "${arms[@]}" > "$dest/ci/run.log"
  done
done
mkdir -p "$R"/{multihateloc,clara,sage,cases,tables}
export EXPORT_TRANSFER=1 HF_HOME=$PWD/.cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for model in multihateloc clara; do
  { hostname; "$P" -u "$E/cross_corpus_mhl_clara.py" --method "$model"; } > "$R/$model/run.log" &&
  bash "$D/launch/eval_transfer.sh" "$model" > "$R/$model/eval.log"
done
sbatch "$E/launch/transfer_frozen.sbatch"
# 确认 SAGE 作业退出、输出 DONE 且无报错后执行
bash "$D/launch/eval_transfer.sh" sage > "$R/sage/eval.log"
"$P" -u "$D/freeze_cases.py" > "$R/cases/run.log"
"$P" -u "$D/results_freeze.py" > "$R/tables/run.log"
```

制表依赖 [前一轮补实验](SUPPLEMENT.md) 与本轮原始结果。首次保存 `original_layout.json` 中的旧表行和图表编号，后续改稿后重建仍与该快照比较。正式产物只使用 `tables/`。制表时复读每个 metrics.json，检查评测视频数、混合视频数、总帧数和关键重复配置，核对图表编号，逐单元格回读 Excel。Sources 提供原始文件路径。案例曲线与推理计时分别以 Cases 和 Cost 列出的文件为准。
