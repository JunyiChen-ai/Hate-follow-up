# Visual coverage independent GPU witness

2026-12-13. Independent reviewer: `waveform_gpu_review`, separate from the author. **PASS for the registered two-video GPU smoke, branch isolation replay and native-cache reproduction on those videos.** No full run, scoring, GT inspection, method/code change or frozen-report edit was performed.

## Exact execution

Read the experiment README, `launch/server.sbatch`, `read.py` and frozen `docs/reviews/20261213_visual_coverage_code.md`. Live checks found `local-sc448960` idle, junyi's queue empty, 159 GiB filesystem space available, clean target checkout and no pre-existing smoke output. The four laboratory checkouts agreed; existing shared-home STRAY entries were unrelated pre-existing work and were left alone. Evidence: `runs/20261213_visual_coverage/machines_witness_before.txt` and `machines_witness_after.txt`. Campus hosts were unused.

Executed exactly once, via SSH in `/home/junyi/Hate-follow-up`:

```bash
mkdir -p runs/20261213_visual_coverage
sbatch experiments/20261213_visual_coverage/launch/server.sbatch HateMM runs/20261213_visual_coverage/smoke/HateMM 2 verify
```

Returned **job 2807**. `sacct` reported `COMPLETED`, `0:0`, **00:00:34**. The Slurm log ends DONE with no Traceback or FAILED. GPU model loading and inference occurred inside Slurm only, using the documented existing `/home/junyi/miniconda3/envs/HateVLM/bin/python`. Runtime config confirms torch **2.11.0+cu128**, transformers **5.15.1**, model **Qwen/Qwen3-VL-8B-Instruct**, host **sc448960**, and `--verify-isolation`.

Monitored job exit and error/DONE markers. Remote `rg` was unavailable in the first observer command; used `grep` for marker checks, without changing or rerunning inference. Copied the complete remote experiment directory and Slurm log back using `rsync -a --info=progress2`, without checksums/deletion, before artifact inspection and this report.

## Artifact checks

Evidence is local under `runs/20261213_visual_coverage/`: `slurm_2807.out`, `smoke/HateMM/config.json`, three arm `predictions.jsonl` files, and the reviewer-created `smoke/HateMM/independent_audit.json`.

Manifest order was verified directly: `hate_video_1` and `non_hate_video_4`, respectively **12 and 5 windows**, including their final tails. Each arm has both complete records. All visual and present speech margins are finite. Three-arm video IDs, duration, global margin, every window boundary and speech presence/value match exactly.

Config and per-video coverage both record actual isolation replay. Completion exercised native V re-read after all three V branches and S, with exact equality assertions, plus S re-read for every nonempty speech window. There were **17 native replays and 9 speech replays**, with no assertion failure. Counts agree with executed branches: **56 + 30 = 86 local calls**, including diagnostic replay (51 three-arm visual reads, 9 shared speech reads, 26 replays). Shared-prefix work is separate from these local counts.

For both selected videos, compared native output against the existing `runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl`. Window geometry matches; **G absolute difference, maximum V absolute difference and maximum S absolute difference are all 0.0** for each video. This is exact reproduction on the selected smoke, not a claim about the remaining corpus.

Frame counts confirm the intended controls on full windows: native/shifted have 4 and dense has 8. Tails are not necessarily equal-count: `hate_video_1` tail has native/dense/shifted **4/7/3**; `non_hate_video_4` tail **1/1/0**. The latter exercises the registered empty-image fallback; it must not be described as observed visual evidence in that shifted tail.

## Cost and execution limits

The two videos' complete collection times were **7.224708 s** and **3.014257 s**, including replay. Peak CUDA allocation was **17.000934 GiB** and **17.095876 GiB**. Across both videos, measured components were approximately: shared prefixes **1.255295 s**, native V **1.876327 s**, dense V **2.942325 s**, shifted V **1.762762 s**, shared S **0.309994 s**, and diagnostic replay **2.080515 s**. These are collection components; prefix + one arm + S is not an independently measured deployment benchmark. Slurm elapsed includes startup/model load; collection times do not.

No mismatch between the final documented invocation and its actual flags/environment was found. Library output includes nonfatal Qwen3-VL processor docstring ERROR messages and a positive-cache-crop deprecation warning; these did not prevent actual replay or completion. The HF unauthenticated-request warning means this run is not evidence of network isolation.

One output-convention limitation remains: this collector writes stdout to the repository Slurm log, config and PID, but does not create a per-output `run.log`; hostname and DONE evidence reside in `slurm_2807.out`. This does not invalidate the smoke's specified outputs, but should be addressed or explicitly accounted for when meeting the repository's full-run logging convention. No task metrics are expected from this inference-only smoke.

Full-corpus acquisition, both-corpus quality claims and promotion remain outside this witness. No hashes were computed, recorded or used.
