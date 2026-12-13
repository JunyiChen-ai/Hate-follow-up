# Q35 R4 moderation-history independent GPU witness

2026-12-13. Independent reviewer: `waveform_gpu_review`. **PASS for actual BF16 execution, registered moderation-question placement, complete input proofs and exact repeats on the two-video smoke.** No performance conclusion, method research, GT/metric reading or full acquisition was performed.

Read the registered R4 delta and `docs/reviews/20261213_reader_q35_moderation_code.md`. Live target check found local-sc448960 idle, junyi queue empty, 129 GiB free, clean synchronized checkout, and absent output directory. Executed once:

```bash
ssh -n lab-server 'cd ~/Hate-follow-up && sbatch experiments/20261213_reader_q35/launch/server_full.sbatch HateMM runs/20261213_reader_q35/r4_smoke/HateMM/results 2 own moderation'
```

**Job 2822 COMPLETED, ExitCode 0:0, elapsed 00:00:34**, sc448960 RTX 5090. Monitored queue exit and error/DONE markers. Entire remote experiment directory and Slurm log were immediately returned by `rsync -a --info=progress2`, without deletion/checksums, before this review. Final machine check: `runs/20261213_reader_q35/machines_R4_witness_after.txt`. Existing unrelated shared-home files were untouched.

Evidence: local `runs/20261213_reader_q35/slurm_2822.out` and `r4_smoke/HateMM/results/{config.json,loading_info.json,predictions.jsonl,completion.json,run.log,run.pid,independent_input_audit.json}`. Runtime is Qwen/Qwen3.5-9B BF16, torch 2.11.0+cu128, transformers 5.15.1. Strict loading reports empty missing/unexpected/mismatched/error fields. Config contains scope_history own, global_question_name moderation, and exact shared VIDEO_QUESTION text. Both rows record the same identities. Log begins with hostname and ends DONE without exception; processor-docstring messages remain nonfatal.

## Actual input and repeat checks

Manifest-first hate_video_1 provides 12 V windows and 4 available S; non_hate_video_4 provides 5 V windows and 5 available S. All 17 V, 9 S and 2 global margins are finite. Missing S remains absent; complete source window geometry including tails matches. The 28 formal forwards and **28 additional full repeats** all completed with exact margin and complete proof equality.

The executed full-forward helper resets rope every call, uses `use_cache=False`, passes no previous cache and asserts returned cache None. Global uses this same full path. The failed cached path is not invoked.

Independently rebuilt all 28 input proofs on local CPU using the real processor and original frames, full ASR and aligned words. Full rendered text, ordered file paths after repository-root normalization, all expanded input IDs and image grids match exactly. The global conversation asks the shared broad VIDEO_QUESTION. Each local conversation contains that same question and its own current global answer, followed by the unchanged local question; no protected SCOPE_QUESTION occurs. Own answers agree with the sign of the actual broad global margins: hate_video_1 **5.195770263671875 → Yes**, non_hate_video_4 **−1.700784683227539 → No**.

Compared each proof with R1 `full_forward_smoke/HateMM/predictions.jsonl`: all media file ordering and grids are identical, and each complete final local user question/media-label segment is identical. Original source prefix construction, including policy and full transcript, also matches the independently reconstructed inputs. Only the registered global/history question and its own answer determine the intervention; G equality or a fixed token difference was neither required nor imposed. Evidence details are in independent_input_audit.json. These checks establish input correctness, not superiority of the new scores.

## Actual costs

| Quantity | hate_video_1 | non_hate_video_4 |
|---|---:|---:|
| Formal calls / additional repeats | 17 / 17 | 11 / 11 |
| Formal image occurrences | 388 | 237 |
| Formal input tokens | 47,178 | 33,889 |
| Global seconds | 0.682156 | 0.474880 |
| V seconds | 6.436767 | 2.741477 |
| S seconds | 1.704557 | 2.489509 |
| Repeat seconds | 8.569344 | 5.701500 |
| Peak allocated GiB | 18.224273 | 18.302487 |

Formal totals **625 image occurrences / 81,067 input tokens**, with identical additional counts charged to verification: **1,250 images / 162,134 tokens across 56 actual forwards**. Independently summing each proof reproduces all formal and verification counters. Repeated global context accounts for 560 formal global-image occurrences; the other 65 are local images. Global scoring remains charged separately and retained for controls.

Model loading took **3.467703 s**; measured process span from load start **32.277576 s**; Slurm elapsed **34 s**. This includes smoke repetition and is not a production-corpus runtime or evidence that long inputs fit the same memory bound. No prior cached timing was substituted.

No additional submission, full run, evaluator, GT read, code/environment/system modification or paper change was performed. Prior failed and successful reports remain unchanged. No hashes were computed or used. Scientific acceptance and complete-corpus validation remain outside this witness.
