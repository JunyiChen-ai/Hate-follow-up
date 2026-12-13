# Q35 matched-baseline smoke: independent preflight

2026-12-13, sc474397. Reviewer: `waveform_gpu_review`. **Input projection and smoke routing PASS; diagnostic cost accounting needs a narrow correction before actual witness acceptance.** No GPU job submitted, pretrained inference run, GT/metric read, raster execution or author-code modification. This review does not authorize the conditional baseline acquisition; main-joint-viability and completed staging remain separate prerequisites.

Reviewed q35_prepare.py, q35_gpu_check.py, launch/q35_smoke_server.sbatch, Q35_ADAPTATION.md, run_q35.py's metadata delta, q35_runtime.py, the relevant shared loader and original infer/readout paths, and the prior runtime code review.

## Projection and source checks

Independently parsed `runs/20261213_q35_baselines/inputs/` and confirmed exactly **215 HateMM / 118 HateClipSeg** unique IDs, matching the native Reader's declared cohort and duration metadata. Each projected row contains only dataset, video_id, duration and video_path. All **333** copy-plan sources currently exist and their byte sizes match the plan; destinations remain under repository `data/q35_baseline_media/`. First HMM ID is **hate_video_1**. No source score, stance, transcript, label or GT is retained in the projection. Parsing the source prediction file for ID/duration comparison does not route predictions into baseline inputs.

The projected paths use the local jehc223 root, but existing `L.local_path()` maps this to the active home, including junyi; `L.manifest()` invokes that resolver. This is not a remote-path defect. Because resolve_video also allows existing raw-video fallback, staging validation must inspect the resolved actual source path if claiming the repository-staged copy was used. Projection alone does not stage or decode videos; `staged_remote=false` is accurate. CLIP availability remains unverified and is an explicit prerequisite.

ALT_COHORT_DIR points to these same fixed IDs, not a new selected cohort. Wrapper metadata records the directory and automatic-evaluation-disabled flag. The executed smoke stages are only infer/readout; no raster or canonical evaluation is requested. Separate later canonical evaluation cannot be inferred from absent metrics. Shell syntax check passed.

## Original baseline routing and own responses

The launcher first executes the independent generation contract, then CoReVAD/AnyAnomaly/MARS infer followed by their readout, and naive vlm/vlm_text infer. Each infer uses limit 1 against the fixed ordered HMM cohort; readout consumes only records generated in its fresh run root. Fresh contract/results guards prevent resuming an older generation. The unwrapped baseline code remains the source of prompts, media geometry, stages and parsing; normal token caps are not reduced by the smoke.

- CoReVAD generates its own decision/description, then reads the original decision position using a fresh prompt ending in FENCE. Its own generated decision/description enters its CLIP text features. It is inaccurate to claim its numeric label reread inserts the generated answer: the original readout does not do that. No old Qwen answer is substituted.
- AnyAnomaly retains key/WA/TC media and generated numeric answers. Readout uses each new answer's numeric prefix, or its original no-number fallback. Context JPEGs and answer files come from this run. The CLIP model is the original ViT-B/32.
- MARS retains four own-generated stages and uses the resulting t4_prompt/t4_prefix in its original label readout. Missing final prefix remains an explicit skipped/None case requiring witness inspection.
- Naive vlm/vlm_text use the original window input and direct margin path; they do not have a generated-answer chain. The text-only arm uses the same Q35 checkpoint without images.

CoReVAD's CLIP ViT-B/16 and AnyAnomaly's ViT-B/32 must both be locally available because the launcher enforces offline loading. Actual media proofs saved by Q35_BASELINE_PROOF, source units and readout results must be inspected after execution for the expected first video, coverage, own-response correspondence, finite outputs and parse failures. DONE alone cannot establish these.

## Generation witness validity and limits

q35_gpu_check constructs an image request A and text request B, runs A then B then A, and asserts A token IDs and decoded text exactly repeat. Engine.generate freshly encodes each request, resets rope via model_inputs and supplies no incoming cache. Its use_cache=True is restricted to autoregression inside a request.

For A and B it appends the actual generated token prefix to the original encoded input and computes an uncached complete forward for each of the first **up to eight** tokens. Attention masks append ones; modality/token-type markers append zeros for generated text; original pixels/grid remain present. model_inputs resets rope each time. The greedy argmax must equal the actual generated token. This is a meaningful pretrained early-decoding check, and a mismatch fails before the baseline loops. It does not prove equivalence for all later tokens of the unchanged 96/50/2048-token baseline caps or all original baseline image layouts/prefills. The report must preserve that boundary; the contract's two generic prompts are not the baseline-input proof themselves.

The contract stores rendered text, IDs, grid, generated tokens/text, finish reason and reference choices. It uses native first-video frames and readable source paths; the later baseline proofs additionally save actual PIL images. These support subsequent source/processor reconstruction. No GPU outcome is asserted by this preflight.

## Required diagnostic cost correction

In q35_gpu_check each A/B reference loop calls `j.encode` once, then executes multiple complete forwards with growing `n+k` token inputs. q35_runtime increments input_tokens and image_occurrences at encode time, so the exported `costs()` counts the one encoding but **does not count all repeated full-reference input tokens/image occurrences**. forward_calls and elapsed_seconds do include that work, which prevents loss of total runtime but does not make the input-work counters complete. Reference time is not separately reported either.

Before accepting the actual smoke's cost witness, add explicit diagnostic reference counters: number of complete reference forwards, sum of each actual `whole['input_ids'].numel()`, image occurrences for each reference, and synchronized reference elapsed time. Distinguish these from the three generated requests (including repeated A), and avoid counting the setup encoding as an additional inference. This can be a recording-only fix; no prompt, baseline algorithm, token cap, tolerance or model setting needs to change. Present forward_calls/whole elapsed alongside the separate counters, not generation_seconds as total cost.

Baseline wrapper metadata already captures whole-stage elapsed, model load/generation and process CUDA peak. It does not separately isolate decode/CLIP/readout substage GPU time; original logs plus whole-stage duration must remain visible, and peak values must not be summed across processes. The unchanged baseline algorithms need not be instrumented to establish basic feasibility, but unmeasured substage times must not be claimed as measured.

No automatic wait or submission was installed. Actual GPU authorization still requires a new explicit instruction after the main result and staging, followed by live resource/code checks. No hashes were computed or used, and previous reports were not changed.

## Same-review cost-fix confirmation

Before this report was committed, the author corrected q35_gpu_check.py's diagnostic accounting. **PASS: the cost-recording prerequisite above is resolved.** This does not authorize GPU submission or establish runtime success.

The A/B generation totals are snapshotted before repeated A; repeat_generation_cost records the subsequent difference for forward calls, generation requests/time, input/generated tokens and images. Each full-reference iteration now synchronizes CUDA before and after execution, records its elapsed time, and accumulates one call, actual n+k input tokens and the supplied image count. The formal first-up-to-eight comparison, request text, model settings and exact A/B/A assertion are unchanged.

After each query, the code adds sum(reference token lengths)−n to the input counter already charged n by encode, and (K−1)×images to the image counter already charged one image set. For K≥1, guaranteed by the nonempty-generated-token assertion, the resulting totals are exactly the sum of actual reference inputs and K complete image occurrences. Independent CPU arithmetic checks covered 48 combinations of prefix length, K=1…8 and zero/two images; all matched K×n+K(K−1)/2 tokens and K×images. No model or GPU was invoked.

The repeat and full-reference fields are diagnostic **subsets** of cumulative costs and must not be added to those totals again. forward_calls already counts reference executions through the registered hook, so it is correctly not incremented a second time. reference seconds cover the synchronized forward/argmax/check interval and exclude its one-time processor encoding; elapsed_seconds still covers setup, encoding and all diagnostic work. generation_seconds remains generation-only. These distinctions are now sufficient for the intended smoke cost witness, subject to actual execution and artifact inspection.
