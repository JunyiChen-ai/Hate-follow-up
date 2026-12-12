# Qwen3.5 Reader independent GPU execution witness

2026-12-13. Independent reviewer: `waveform_gpu_review`, separate from the author. **FAIL: the documented smoke stopped during CUDA initialization, before Reader/model loading.** No statement of Qwen3.5 GPU readiness is supported by this attempt. The earlier Qwen3-VL and waveform witnesses do not substitute for this failed new execution.

Read the experiment README, engine.py, read.py, launch/server.sbatch and frozen `docs/reviews/20261213_reader_q35_code.md`. Live preflight found lab-server's `local-sc448960` partition idle, junyi's queue empty, 129 GiB available, clean target checkout and absent `smoke/HateMM` output. The four laboratory checkouts agreed; evidence is `runs/20261213_reader_q35/machines_witness_before.txt`. Existing shared-home STRAY files were left untouched. No campus host was used.

Executed the README's exact command once:

```bash
ssh lab-server 'cd /home/junyi/Hate-follow-up && sbatch experiments/20261213_reader_q35/launch/server.sbatch HateMM runs/20261213_reader_q35/smoke/HateMM 2'
```

Returned **job 2812**. `sacct` reported **FAILED**, **ExitCode 1:0**, **elapsed 00:00:01**, node **sc448960**. Job exit and Traceback were checked. Full remote experiment outputs, including the Slurm log, were immediately copied to the local repository with `rsync -a --info=progress2`, without checksums or deletion. Final machine check is `runs/20261213_reader_q35/machines_witness_after.txt`.

The authoritative failure evidence is `runs/20261213_reader_q35/slurm_2812.out`. Its first line is sc448960. Within the allocated job, nvidia-smi succeeded and showed RTX 5090, driver 575.57.08, 32607 MiB total with 34 MiB occupied, and no running GPU processes. The subsequent documented HateVLM Python command failed in `torch.cuda.get_device_name(0)` / `_cuda_init`:

```text
RuntimeError: CUDA driver initialization failed, you might not have a CUDA gpu.
```

This establishes a CUDA runtime initialization failure in that allocation; nvidia-smi success does not establish usable CUDA kernels. It does not establish the cause or justify diagnosing defective hardware. The Python check failed before printing its version/device tuple or memory-info result.

Because the launch script uses `set -e`, `read.py` never started. Consequently there is no strict pretrained `loading_info.json`, no runtime Reader config, no model VRAM peak, no scope/history/image-binding execution, no 17-window V/S output, and no cached/full or replay/base-state result. The registered margin tolerance was neither exercised nor altered. No model cost estimate can be drawn from this one-second failure. The output directory was not created, so the EXIT trap could not copy a per-output run.log; the parent Slurm log preserves the complete failure.

No retry, GPU terminal invocation, code/weight/environment/system change, full run, scoring, GT read or paper change was performed. Return to the author for environment investigation and a separately authorized new witness; preserve this failed attempt. No hashes were computed or used.
