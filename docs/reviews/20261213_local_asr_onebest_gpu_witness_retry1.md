# Ordinary local-ASR onebest independent GPU witness — retry 1

2026-12-13. Independent reviewer: `waveform_gpu_review`. **PASS for the registered actual two-video GPU witness.** Native readouts reproduce exactly, candidate speech repeats exactly, and independently reconstructed inputs match the ordinary highest-individual-beam source. Original job 2825 failure/report remains unchanged. No full acquisition, GT/metric read or Q35 baseline GPU run was performed.

## Execution and inputs

Reviewed the returned dependency-preflight-v2 evidence: 333 records, 35,553 actual image parses, native/config/cohort and speech-missingness checks, no model load/GT. This is staging evidence, separate from the actual witness. Live checks found local-sc448960 idle, junyi queue empty, 124 GiB free, clean target checkout and absent fresh output. Submitted once:

```bash
cd /home/junyi/Hate-follow-up
sbatch experiments/20261213_local_asr_onebest/launch/server.sbatch HateMM runs/20261213_local_asr_onebest/smoke_retry1/HateMM/results 2
```

**Job 2826 COMPLETED, ExitCode 0:0, elapsed 00:00:17**, sc448960 RTX 5090. The same launch/inference code was used after staging missing native dependencies. CUDA check and inference ran only inside Slurm. Monitored exit and error/DONE markers. Immediately returned the complete remote experiment directory with `rsync -a --info=progress2`, without deletion/checksums, before final audit. Final machine check: `runs/20261213_local_asr_onebest/machines_retry1_witness_after.txt`; intervening author changes were reported as documentation-only.

Local evidence: `runs/20261213_local_asr_onebest/slurm_2826.out` and `smoke_retry1/HateMM/results/{config.json,predictions.jsonl,completion.json,run.log,run.pid,independent_audit.json}`. Runtime is original Qwen/Qwen3-VL-8B-Instruct, torch 2.11.0+cu128, transformers 5.15.1. Log begins with hostname, ends DONE and contains no execution exception. Nonfatal processor-docstring/HF-request warnings do not establish network isolation.

## Exact native reproduction and source-proof audit

Manifest-first hate_video_1 has 12 V / 4 native S / 6 candidate S; non_hate_video_4 has 5 V / 5 native S / 1 candidate S. All **17 V and 9 native S** were actually replayed after the candidate branches and matched the original native values exactly. Fresh G, stance and prefix token count assertions passed on both videos. Independently compared stored G/stance/prefix and stance-cache token counts, V values, full window geometry and durations with native records: exact.

All **7 candidate S** were read twice and matched exactly. Candidate output values are finite and equal both saved verification margins. Unavailable-source windows preserve the original S or absence; six nonempty fallback S are retained across these two videos. New text is not treated as absence or a zero score.

Independently loaded the real processor on CPU, rebuilt both original prefix messages from 20 actual native global images and full ASR, and compared expanded prefix IDs, image grids and ordered paths (normalizing only repository host root). Reconstructed frozen scope-query IDs, own-answer IDs, each ordinary speech question, branch suffix IDs and complete rendered text. All seven new-query proofs matched exactly. No lattice syntax, attention mask/beam weighting or second prediction was introduced.

For every candidate window, independently reopened its historical source record and selected the highest individual beam weight using ascending original index to break ties. Located its unique graph path and checked exact text and selected_beam against the projection and GPU proof. All seven passed. No merged-path-mass selection or text cleanup was substituted. This selected-video check supplements the prior full-projection review; it does not redo ASR extraction or assert transcription accuracy.

The original crop/rope-restoration helpers remain in use for this original 8B model. Successful candidate repeat, subsequent native V/S exact replay and final stance-cache-length assertion provide the registered behavioral evidence against branch contamination. This witness does not claim an additional bytewise snapshot of every cache tensor; that was not implemented or required by this Reader contract.

## Measured costs

| Quantity | hate_video_1 | non_hate_video_4 |
|---|---:|---:|
| Prefix/global/answer calls | 3 | 3 |
| New S calls | 6 | 1 |
| Verification calls | 22 | 11 |
| Actual collection calls | 31 | 15 |
| Prefix seconds | 0.635015 | 0.402277 |
| New S seconds | 0.300947 | 0.029641 |
| Verification seconds | 1.705829 | 0.721251 |
| Peak allocated GiB | 17.000934 | 17.095876 |

Total **46 actual forwards** = 6 prefix/global/answer + 7 candidate + 7 candidate repeats + 17 V replay + 9 native S replay. Independently recomputed counts from source availability and native speech presence. Recorded hypothetical complete production-method calls are 23+13=36, including V and actual final S, versus 13 incremental acquisition calls without smoke verification. These counts must not be conflated or used to call reused native V/S free on new videos.

Model loading **9.885211 s**, process span from load start **13.685994 s**, Slurm elapsed **17 s**. Component totals: prefix **1.037291 s**, new S **0.330588 s**, verification **2.427080 s**. The seven candidate lengths are not representative of every source transcript; no corpus throughput guarantee follows. Current reuse performs zero new ASR decodes, while registered historical ASR acquisition and original visual/native-ASR/alignment costs remain deployment costs, outside these measured Reader components.

No exact-match tolerance was relaxed and no model/code/environment/system change or additional submission was made. No hashes were computed or used. This is a technical acquisition witness only, not evidence of performance gain or scientific acceptance.
