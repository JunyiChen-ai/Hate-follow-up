# Qwen3.5 R2 independent GPU witness

2026-12-13. Independent reviewer: `waveform_gpu_review`. **PASS for the registered two-video R2 actual BF16 smoke.** Local inputs omit scope question/answer history; global outputs and their complete input proofs exactly reproduce the R1 smoke. This report covers execution and input integrity, not performance. No GT or metric files were read.

Read `docs/reviews/20261213_reader_q35_r2_no_scope_code.md` and the registered delta. Live target checks showed local-sc448960 idle, junyi queue empty, 129 GiB free, clean synchronized checkout and absent output. Executed once:

```bash
ssh -n lab-server 'cd ~/Hate-follow-up && sbatch experiments/20261213_reader_q35/launch/server_full.sbatch HateMM runs/20261213_reader_q35/r2_smoke/HateMM 2 none'
```

**Job 2819 COMPLETED, 0:0, 00:00:35**, sc448960 RTX 5090. Checked job exit and failure/DONE markers. Immediately copied the entire remote experiment directory and Slurm log to the local repository with `rsync -a --info=progress2`, without deletion/checksums. Final machine check: `runs/20261213_reader_q35/machines_R2_witness_after.txt`. Unrelated shared-home files were untouched.

Evidence: local `runs/20261213_reader_q35/slurm_2819.out` and `r2_smoke/HateMM/{config.json,loading_info.json,predictions.jsonl,completion.json,run.log,run.pid}`. Strict loading has empty missing/unexpected/mismatched/error fields. Config confirms Qwen/Qwen3.5-9B BF16, torch 2.11.0+cu128, transformers 5.15.1, verify enabled, cache false, replay tolerance zero and scope_history none. Both output records also declare none. The log begins with hostname and ends DONE, without exception; processor-docstring warnings are nonfatal.

## Complete actual inputs and repeats

Manifest-first hate_video_1 has 12 V windows and 4 available S; non_hate_video_4 has 5 V windows and 5 available S. All windows, including tails, match source geometry; missing S remains absent. All 17 V, 9 S and 2 global margins are finite. **28 formal complete forwards plus 28 repeats** completed. Every call executes `use_cache=False`, resets rope before the forward, passes no prior cache and asserts returned cache None. Exact margin and full-proof repeat assertions passed for every query.

Independently rebuilt all 28 formal proofs on local CPU using the real processor and original source frames, full ASR and aligned words. Exact comparisons passed for full rendered text, expanded input IDs, image grids and ordered file paths after normalizing only repository host root. Every local message sequence is precisely system + original video prefix + local question, with no scope question or intermediate assistant answer. The full prefix retains its policy/full transcript and 20 global images; V adds actual native-window images and S uses the aligned speech question. Recorded margins map to the corresponding G/V/S outputs.

For each video, global margin and the entire global proof equal `runs/20261213_reader_q35/full_forward_smoke/HateMM/predictions.jsonl` **exactly**. This verifies actual R1 global preservation, not an assumption from unchanged code. Local inputs were reconstructed with history=[]; no old stance was supplied during this audit. Evidence: `r2_smoke/HateMM/independent_input_audit.json`.

## Cost accounting

| Quantity | hate_video_1 | non_hate_video_4 |
|---|---:|---:|
| Formal calls / additional repeats | 17 / 17 | 11 / 11 |
| Formal image occurrences | 388 | 237 |
| Formal input tokens | 46,736 | 33,645 |
| Global seconds | 0.693366 | 0.495919 |
| V seconds | 6.427490 | 2.757838 |
| S seconds | 1.704313 | 2.486321 |
| Repeat seconds | 8.540054 | 5.726996 |
| Peak allocated GiB | 18.213353 | 18.300057 |

Formal totals: **625 image occurrences, 80,381 input tokens**; diagnostic repeats add exactly the same again. Summing the saved proofs independently reproduced all formal and verification counters. Global image reprocessing remains 560 occurrences plus 65 local images; deleting scope history does not remove that cost. Formal tokens decrease by 3,094 versus the R1 smoke, exactly 119 tokens for each of 26 local queries; global proofs are unchanged.

Model load **3.723871 s**, process span from load start **32.572603 s**, Slurm elapsed **35 s**. Global inference and verification remain fully charged. Smoke timing differences are not a demonstrated corpus-level speedup; repeated global-image processing and long-context costs remain. No cost is inferred from the failed cached path.

No full main, GT/metric read, scientific-method modification, code/environment/system edit or further submission was performed. All previous reports and failed artifacts remain unchanged. No hashes were computed or used. This smoke supports proceeding under the registered R2 execution protocol; it does not establish scientific acceptance.
