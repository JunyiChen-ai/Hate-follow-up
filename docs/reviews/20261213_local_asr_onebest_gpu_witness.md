# Ordinary local-ASR onebest independent GPU witness

2026-12-13. Independent reviewer: `waveform_gpu_review`. **FAIL: a required native-source configuration file was absent on the execution host.** No Reader model load, new speech reading or native replay was completed. No threshold or exact-match requirement was changed.

Read the experiment README, read.py, launch/server.sbatch and independent reader/input reviews. Live preflight found local-sc448960 idle, junyi queue empty, 124 GiB free, clean target checkout and absent smoke output. Executed the authorized command once:

```bash
cd /home/junyi/Hate-follow-up
sbatch experiments/20261213_local_asr_onebest/launch/server.sbatch HateMM runs/20261213_local_asr_onebest/smoke/HateMM/results 2
```

Submission used SSH; GPU work remained in Slurm. **Job 2825 FAILED, ExitCode 1:0, elapsed 00:00:03.** Checked job exit and Traceback. Immediately returned the entire remote `runs/20261213_local_asr_onebest/` directory, including the Slurm/per-run logs, via `rsync -a --info=progress2`, without deletion/checksums. Final machine report: `runs/20261213_local_asr_onebest/machines_witness_after.txt`.

Authoritative failure evidence is local `runs/20261213_local_asr_onebest/slurm_2825.out`, also preserved at `smoke/HateMM/results/run.log`; run.pid was written. The Slurm CUDA preflight succeeded on RTX 5090 with torch 2.11.0+cu128. The Reader then failed in main before constructing Judge:

```text
FileNotFoundError: /home/junyi/Hate-follow-up/runs/20261209_unified_elegant/iter1a_unified_verdict/main/config.json
```

That native config supplies the frozen model/window/frame/GT-read declarations and original scope question. The projected onebest manifest does not replace it. This is an incomplete input staging failure, not evidence that individual-beam selection, cached isolation or numerical reproduction failed.

No actual G/stance/prefix/V/S comparison, candidate exact-repeat check, pixel/token/path proof, or 46-forward cost witness occurred. There are no completed predictions, model-load timing, peak inference-memory or completion artifacts. Only the failed allocation's three-second elapsed cost is known. The static input review remains separate evidence and must not be presented as this missing actual GPU witness.

Return to the author to stage the frozen native config and verify all remaining runtime dependencies, including native predictions, before any separately authorized fresh-output retry. No source files, model, code, system setting or threshold were changed by this reviewer; no resubmission, full acquisition, Q35 baseline GPU run, scoring, GT read or method research was performed. Existing foreign/shared files were untouched. No hashes were calculated or used.
