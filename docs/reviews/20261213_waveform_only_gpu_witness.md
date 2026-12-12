# Waveform-only independent GPU execution witness

Date: 2026-12-13. Reviewer: separate `waveform_gpu_review` agent. Scope: execute the documented server smoke once and inspect its artifacts; no method, paper, environment or inference-code edits. The run-experiment skill's fresh documented-invocation check was applied with repository Slurm and no-hash rules taking precedence.

**PASS for the documented lab-server smoke.** Slurm job **2803** on `sc448960`, partition `local-sc448960`, completed with `ExitCode=0:0`, elapsed **8 seconds**. This witnesses this environment's seeded CUDA kernel and eight real model calls. It does not establish complete-corpus coverage, quality, or method promotion.

## Invocation and prerequisites

Read AGENTS.md, CLAUDE.md, experiment README, `env_server_spec.json`, `launch/server_smoke.sbatch`, `read_audio.py`, and `docs/reviews/20261213_waveform_only_code.md`. The author supplied completed setup and actual five-shard parsing evidence in `runs/_setup_lab-server_waveform/run.log` and `runs/20261213_waveform_only/preflight/remote_sources.json`. Prior static review permitted the smoke.

Live target checks showed an idle partition, empty junyi queue, clean checkout and absent `smoke/results`. Initial machine checks found other laboratory checkouts stale; the author synchronized them before authorizing submission. The final consistency report is `runs/20261213_waveform_only/smoke/machines_after.txt`: all four laboratory checkouts agree, remote checkouts are clean. Local unrelated changes were identified by the author as outside the GPU reader and its dependencies. Existing home-directory STRAY listings belong to other/shared work and were neither moved nor deleted. Campus hosts were unused.

Executed the README's final command verbatim through SSH, exactly once:

```bash
cd /home/junyi/Hate-follow-up
mkdir -p runs/20261213_waveform_only/smoke
sbatch experiments/20261213_waveform_only/launch/server_smoke.sbatch
```

Recorded the returned ID in `smoke/job.txt`. Checked `squeue`, log failure markers and DONE, then `sacct` confirmed successful exit. No remote code edit, inference retry or GPU process outside Slurm was performed. All remote experiment artifacts were returned using `rsync -a --info=progress2` without deletion or checksums before this report was written.

## Runtime evidence

All paths below are local under `runs/20261213_waveform_only/smoke/`:

- `slurm_2803.out`: allocated RTX 5090, 32607 MiB physical memory; all 876 model tensors loaded; no Traceback or FAILED; four VIDEO_DONE lines and DONE.
- `results/run.log`: first line `sc448960`; `CUDA_WITNESS NVIDIA GeForce RTX 5090 (8, 8)` from seed-0 matrix execution; final line DONE.
- `results/config.json`: torch `2.7.1+cu128`, transformers `5.15.1`, accelerate `1.14.0`, BF16, SDPA, seed 0, actual job 2803 and host. These match the server specification.
- `results/predictions.jsonl` and four `results/records/*.json`: exactly the first two sorted IDs from each corpus, first two manifest windows per ID, eight finite margins, matching record copies. All eight clips have 128000 audio samples and 381 input tokens; no padding was required. Bounds match the projected manifest.
- `results/time.json`: 4 videos, 8 calls, 0 padded samples, **0.962079 seconds** loop wall time and **15.764601 GiB** peak CUDA allocation. First synchronized call took 0.398444 seconds; subsequent calls approximately 0.0693 seconds. Peak allocation is PyTorch allocated memory, not total device residency.

The local artifact audit used Python 3 and succeeded. An initial local `python` invocation was unavailable; this did not invoke or rerun inference.

## Input boundary and documentation differences

The inspected reader constructs one fresh fixed system/policy prompt with one waveform per forward, passes `use_cache=False`, and forbids image/pixel processor keys. The persisted rendered prompt contains one audio placeholder and the fixed moderation rules, with no video identifier, source ASR, previous prediction, global stance or GT. IDs are used for waveform lookup and output association. Manifest schema assertions exclude score/text/global fields. Runtime completion therefore exercised these assertions and the actual audio processor/model path. This was source-plus-artifact inspection, not a system-call trace of all library file access.

The README's opening environment paragraph still describes the earlier lab1/HateVLM plan; its final selected-host section explicitly overrides that plan with lab-server and `.cache/envs/waveform`. The actual invocation matched the latter exactly. The previous static review's package evidence likewise described the earlier host; this witness supplies the server runtime evidence.

`time.json` starts after model loading and prompt/config creation, so its total excludes startup and loading. Slurm's 8-second elapsed time includes those costs. Eight short clips do not establish full-corpus runtime; the earlier 0.2–1.0 seconds/window estimate can be updated with these measured smoke timings while retaining this limitation.

The log includes a successful HTTP GET to Hugging Face `/api/agent-harnesses` despite `local_files_only=True` model loading. Thus local model-file loading was exercised, but the run must not be described as network-isolated. No evidence in the observed request indicates waveform or prompt transfer.

No GT/evaluator was invoked and no task metrics were produced, as required by the smoke contract. Full acquisition remains a separate author action.
