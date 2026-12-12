# Qwen3.5 Reader independent GPU witness — retry 2

2026-12-13. Independent reviewer: `waveform_gpu_review`. **FAIL: actual BF16 cached/full visual margin discrepancy exceeded the registered 0.1 tolerance.** This is a numerical witness failure after successful strict model loading, not either earlier initialization/serialization failure. Both earlier reports remain unchanged.

Read the independent serialization-fix PASS and the README's new invocation. Live lab-server checks showed `local-sc448960` idle, junyi's queue empty, 129 GiB available, clean synchronized target checkout, and absent retry output. Executed exactly once:

```bash
ssh lab-server 'cd /home/junyi/Hate-follow-up && sbatch experiments/20261213_reader_q35/launch/server.sbatch HateMM runs/20261213_reader_q35/smoke_retry2/HateMM 2'
```

Returned **job 2815**. `sacct` reported **FAILED**, **1:0**, **00:00:09**, **sc448960**. Queue exit and Traceback were checked. Immediately copied the entire remote experiment directory and Slurm log to the local repository using `rsync -a --info=progress2`, without deletion or checksums. Final machine check: `runs/20261213_reader_q35/machines_witness_retry2_after.txt`.

Evidence: `runs/20261213_reader_q35/slurm_2815.out` and `smoke_retry2/HateMM/{config.json,loading_info.json,run.log,run.pid,predictions.jsonl}`. CUDA preflight succeeded on RTX 5090 with torch **2.11.0+cu128**. Actual model loading completed. Persisted strict loading information is:

```json
{"missing_keys": [], "unexpected_keys": [], "mismatched_keys": [], "error_msgs": []}
```

Thus the serialization fix successfully preserves readable strict-loading evidence. It did not remove the numerical assertion: execution failed at `read.py` line 26 with:

```text
AssertionError: ('cached/full discrepancy', 'visual', 1, 0.1375751495361328)
```

This is visual window index **1** (second window, **8–16 seconds**) of the first manifest video, **hate_video_1**. The absolute discrepancy **0.1375751495361328** exceeds the predeclared **0.1** limit. No tolerance adjustment was made. The available log reports the discrepancy, not the separate cached and full margins, so their individual values cannot be reconstructed from saved artifacts.

Control flow shows that the first video's prefix/history compilation and global-reference assertion completed; window 0's local checks and base-state comparison completed; window 1's visual cached replay assertion also completed before its full-reference comparison failed. These are partial execution observations, not a complete 17-window isolation/history/image-binding PASS. The failed window's local image-grid/token-count assertions were reached successfully before the discrepancy. It is not possible from this evidence alone to attribute the discrepancy to BF16 accumulation, an implementation error or another cause.

The prediction file exists but is **0 bytes**, because records are written only after a complete video returns. No complete V/S record, per-query verification list, completion.json, model-load timing or per-video peak-memory/cost record was emitted. The nine-second allocation is a failed-witness cost, not a deployment benchmark. No full corpus or quality metric is justified by this attempt.

Return to the author for implementation/numerical investigation under the original registration. No code, threshold, weights, environment or system settings were changed; no additional retry, full run, scoring, GT read or paper change was performed. No hashes were computed or used.
