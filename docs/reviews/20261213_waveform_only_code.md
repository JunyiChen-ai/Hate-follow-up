# Waveform-only acquisition — independent input/code review

Date: 2026-12-13. Independent reviewer: `candidate1_proposal`, separate from the author. Reviewed `experiments/20261213_waveform_only/{README.md,read_audio.py,stage.py,env_spec.json,launch/main.sbatch,launch/smoke.sbatch}`, the imported policy constants, installed Qwen2Audio processor/model code and audio provenance. Executed only CPU static/small-example checks with GPU visibility disabled. No GPU model load, forward, Slurm submission or complete acquisition was performed.

**PASS for input compliance and proceeding to the documented Slurm GPU smoke.** No observation-changing static bug found. This is not a declaration of GPU/model readiness or approval to skip the registered smoke and fresh command witness.

Evidence: `runs/20261213_waveform_only/check/independent_static_review.json`.

## Rule-3 actual inputs

Unlike the old Omni path, this reader creates a fresh conversation containing only the fixed system/policy instruction and one waveform. It does not create a video prefix, load frames, insert ASR text, append a previous model's judgment, or supply the video ID as model text. It makes no global-video prediction and does not carry a previous window's cache into the next call (`use_cache=False`, newly processed input).

The CPU stage reads the source Reader file solely to project dataset, video ID, duration and window boundaries. The projected metadata file contains exactly those fields: 215 HateMM / 118 HateClipSeg records and 3,768 / 3,591 windows, with unique dataset/ID pairs and valid bounds. The GPU reader asserts that schema, then uses IDs only for loading the waveform and labeling outputs. No source score, transcript, global margin or stance is retained by the projection.

The only import from `src.mllm_judge` used to build the conversation is the fixed system/rules text; the script does not instantiate that module's Reader or query its caches. Reusing a task policy is not a second prediction model. The resulting acoustic observation is a waveform-plus-fixed-instruction output, rather than an Omni judgment conditioned on imagery/ASR. Therefore it fits rule 3's separate audio-model allocation when combined later with the current visual/text Reader. Statistical independence or guaranteed use of every acoustic cue is not implied. Later scoring must preserve this actual input boundary.

## Processor, prompt and selected-token readout

The [official model card](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct) describes an audio-analysis mode using audio with text instructions. The [Transformers model documentation](https://huggingface.co/docs/transformers/model_doc/qwen2_audio) was consulted; the installed 5.15.1 implementation was checked directly because argument names can differ between library versions and examples.

In the installed processor, the callable parameter is **`audio`**, so `processor(..., audio=[x], sampling_rate=16000, ...)` is correct. It verifies correspondence between waveform count and audio placeholders, extracts features and returns a feature mask used to expand the audio tokens.

The reviewer successfully loaded only the processor/tokenizer on CPU from the local cache and rendered the exact declared conversation. The dummy string `local-waveform` was not inserted into model text, and the prompt ended at the first assistant-answer position. No external media was fetched by this rendering call. Processing 400-sample and 128,000-sample zero-wave examples produced only `input_ids`, `attention_mask`, `input_features` and `feature_attention_mask`; no image/pixel input appeared. The input feature shape was `[1,128,3000]` in each case due to the feature extractor's own fixed padding, while token sequence lengths were 182 and 381 respectively. That internal feature padding does not add another clip or external context.

The retained single-token sets were Yes `[7414,9454,9834,14004]` and No `[902,2308,2753,8996]`, nonempty and disjoint. Non-single-token spellings are excluded exactly as registered.

The installed conditional-generation forward obtains the final hidden states and calls its LM head. The registered pre-hook therefore receives the hidden state on which the next-token logits are based; batch size is one and the rendered input ends at the assistant generation boundary. The script selects the last hidden row, casts it and the selected native output-head rows to FP32, includes bias if present, and computes log-sum-exp(Yes) minus log-sum-exp(No). A CPU BF16-to-FP32 toy calculation matched selecting the corresponding logits from a full FP32 head projection exactly. This validates the selected-row algebra, not execution of the real GPU head hook, which remains part of the smoke.

The score is odds between the declared token sets, not a calibrated probability that hate is present. No generation, sampling, temperature fit or label-derived selection is used.

## Waveform boundaries and padding

`data/audio16k/PROVENANCE.md` documents the ffmpeg 16 kHz mono PCM16 source. The reader asserts rate, dimensionality and dtype, then converts PCM16 by division by 32768. It rounds start/end sample indices from manifest seconds and slices only that interval.

Four CPU cases checked ordinary slicing, audio shorter than the requested interval, a window entirely beyond the available audio and a zero-length interval. Returned lengths and padding counts matched `max(400, requested_samples)`, with zeros only after available samples. A short/missing tail is retained and recorded rather than silently dropping the window. No amplitude threshold, VAD, ASR availability or GT gate changes which registered windows are scored.

This uses every registered source window, including residual windows. `padded_samples` is stored per window and totaled, so missing-audio extent can be audited separately from model output. It should not be mistaken for measured waveform content.

## Isolation, environment and launch

No GT array, evaluator or ASR source is opened by `stage.py` or `read_audio.py`. The staging script does not run GPU inference. Public model files are staged under the project cache; the inference loader uses that cache with `local_files_only=True`.

CPU package inspection confirmed torch `2.11.0+cu128`, transformers `5.15.1`, and accelerate `1.14.0`, matching the environment specification. This verifies package identity, not CUDA kernel/model execution, free VRAM or successful BF16 inference. The final reviewed script records these package versions at runtime as well.

Both sbatch files passed shell syntax checking and explicitly request `local-sc474397`, one GPU, 4 CPUs and 32G memory. They use the project checkout/cache and project output paths. The reader also requires `SLURM_JOB_ID`. Smoke uses the first two sorted IDs per corpus and at most two windows per ID, calls no evaluator, and writes separately from full dataset output. Output directory creation rejects existing results. The main launch accepts one declared dataset, so each complete corpus remains one job on one host.

Before submission, the main agent must complete the already-required Git inclusion, log-directory creation and live-machine checks. Inside Slurm, the seeded CUDA matrix check, actual processor/model call, finite margin, expected smoke coverage, runtime prompt/config and memory evidence still need to succeed. The separately requested fresh documented-command witness has not been performed by this review. No full-acquisition readiness is inferred from the CPU processor checks alone.

Before closing this review, the author added dual stdout/file logging and the exact smoke commands to the README. The narrow delta was checked: the scorer configures `results/run.log`, writes hostname before CUDA/model messages, and logs CUDA_WITNESS, VIDEO_DONE and DONE through the same handlers. It does not change scoring or input construction. The documented command is `sbatch experiments/20261213_waveform_only/launch/smoke.sbatch` after the stated prerequisites, with four videos/eight calls and separate smoke output. Review PASS remains unchanged; execution witness remains pending.
