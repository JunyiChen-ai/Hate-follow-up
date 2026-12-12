# Qwen3.5 complete-forward independent GPU witness

2026-12-13. Independent reviewer: `waveform_gpu_review`. **PASS for the new full-forward, two-video BF16 smoke.** This validates execution and input/repeat checks on the selected videos, not hateful-video performance or complete-corpus readiness for all possible input lengths. The three earlier failed witnesses remain unchanged; the cached implementation remains unvalidated.

## Execution and strict loading

Read README, `full_read.py`, `launch/server_full.sbatch`, and `docs/reviews/20261213_reader_q35_full_forward_delta.md`. Live checks found `local-sc448960` idle, junyi queue empty, 129 GiB available, clean synchronized target checkout and absent smoke output. Existing unrelated shared-home files were untouched. Executed exactly once:

```bash
ssh lab-server 'cd /home/junyi/Hate-follow-up && sbatch experiments/20261213_reader_q35/launch/server_full.sbatch HateMM runs/20261213_reader_q35/full_forward_smoke/HateMM 2'
```

**Job 2816 COMPLETED, ExitCode 0:0, elapsed 00:00:36.** CUDA and nvidia-smi ran inside Slurm. Actual runtime is torch **2.11.0+cu128**, transformers **5.15.1**, RTX 5090, BF16 Qwen/Qwen3.5-9B. The strict loading artifact reports empty missing, unexpected, mismatched and error fields. Monitored queue exit, Traceback/FAILED and DONE. Complete remote experiment outputs and Slurm log were immediately copied back with `rsync -a --info=progress2`, without deletion/checksums. Post-check: `runs/20261213_reader_q35/machines_full_witness_after.txt`.

Local evidence is `runs/20261213_reader_q35/slurm_2816.out` and `full_forward_smoke/HateMM/` containing config, loading_info, predictions, completion, PID and run.log. Log begins with sc448960, ends DONE, and has no exception. Nonfatal library processor-docstring messages remain.

## Actual full-forward and input witness

The two manifest-first videos are **hate_video_1** (12 windows, 4 available S) and **non_hate_video_4** (5 windows, 5 available S). All **17 V**, **9 S**, and **2 global** margins are finite. Missing S remains absent; every window including tails is present. There are **28 formal complete forwards and 28 diagnostic repeats**. Each repeat asserted exact margin and complete proof equality; all passed.

The executed `forward` resets rope, passes `use_cache=False`, passes no past_key_values, and asserts returned past_key_values is None on every formal and repeat call. The global query uses this same full path. Thus no cached global decision or cached local state is retained. No cache-equivalence tolerance was relaxed; that optimization is absent from this path.

Beyond reading the successful assertions, independently reconstructed every one of the 28 formal input proofs on local CPU with the real processor and source images/ASR/word alignment. Rebuilt manifest order, scope question, own margin-sign stance, window questions and actual local frame selection. Compared full rendered text, global-then-local file ordering (normalizing only repository host root), all expanded input token IDs and image grids **exactly**. Every comparison passed. The proof margins match the reported G/V/S records. Reviewer evidence: `full_forward_smoke/HateMM/independent_input_audit.json`.

This checks the actual full prefix, 20 native global frames, full transcript, scope/own stance history, native local images and aligned speech content; source word missingness agrees. The official template renders historical Yes/No without an artificial retained reasoning block, and the current answer prefix has the declared empty non-thinking block. Per-forward image count/grid count, expanded image-token count and pixel-cap assertions executed successfully. CPU re-encoding of the original pixels reproduced the stored expanded IDs/grids. No GT, old margin or extra model was used in this audit.

## Measured costs

| Quantity | hate_video_1 | non_hate_video_4 |
|---|---:|---:|
| Formal forwards | 17 | 11 |
| Diagnostic repeats | 17 | 11 |
| Formal image occurrences | 388 | 237 |
| Formal input tokens | 48,640 | 34,835 |
| Global seconds | 0.688483 | 0.495130 |
| V seconds | 6.573060 | 2.856035 |
| S seconds | 1.750986 | 2.546119 |
| Repeat seconds | 8.673378 | 5.860122 |
| Peak allocated GiB | 18.238858 | 18.325892 |

Formal totals are **625 image occurrences and 83,475 input tokens**; repeats add exactly the same again, for **1,250 occurrences and 166,950 tokens** across 56 actual forwards. The formal 625 images include **560 repeated global-image occurrences** (20 × 28) plus 65 local images. Independently summed all proofs and checked equality with both formal and verification accounting fields.

Model loading took **3.856492 s**; measured process span from load start through completion was **33.310142 s**, and Slurm elapsed was 36 s. Formal G/V/S measured components total approximately **14.909812 s**, repeats **14.533500 s**. These component times include full-context image encoding and forwards; they are not cached-throughput timings or a standalone deployment wall-time benchmark.

A direct smoke-rate projection, rather than the earlier cached forecast, gives approximately **0.555 s per V**, **0.477 s per available S**, and **0.592 s per global**. Applying those rates to 7,359 windows and 333 videos gives roughly **1.2–2.2 GPU hours** excluding diagnostic repeats, with the lower/upper endpoints corresponding to no/all windows having S. This is only a planning extrapolation from two short contexts: transcript length, resolution mix and full-prefix token cost vary, so corpus runtime and longest-input memory remain unverified. Full acquisition must account for repeatedly processing all 20 global images; diagnostic doubling is specific to smoke.

No full main run, scoring, GT read, method/code/environment/system modification or paper change was performed. No hashes were computed or used. Input isolation and deterministic repeated full forwards passed on this smoke; scientific and both-corpus gates remain separate.
