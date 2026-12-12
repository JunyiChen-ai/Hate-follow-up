# Waveform-only CPU scoring — independent narrow review

Date: 2026-12-13. Reviewer: independent `candidate1_proposal`, separate from the author. Scope: `experiments/20261213_waveform_only/{scoring_plan.md,score.py,launch/score.sh}`. Reviewed source fields, input boundaries, four observation structures, shared inference, missingness, readouts and canonical evaluation. No complete scoring run was executed because acquisition was not yet complete. No implementation or paper edits.

**PASS for the registered scoring screen once both complete reader outputs have returned and been verified.** No observation-changing code bug found. This is input/simplification screening, not a new novelty or promotion judgment.

Small-example evidence: `runs/20261213_waveform_only/check/scoring_independent_review.json`.

## Actual sources and completeness

The only scalar sources are the current Qwen visual/text/global cache and `runs/20261213_waveform_only/<DS>/results/predictions.jsonl`. The code does not load an Omni cache, prior mixed-family posterior or prior metric to construct scores.

Each acoustic row must declare `extra.model == 'Qwen/Qwen2-Audio-7B-Instruct'`; the consumed field is the new **`extra.windows[*].z_audio`**, not the older Omni `z_speech`. Every acoustic value must be finite. Both source readers reject duplicate IDs, their successful ID sets must match exactly, and per-video duration and ordered window boundaries must match. These assertions reject a partial ID set or truncated smoke windows. Actual complete new-audio coverage remains for the main agent to verify after acquisition; this review does not claim those files already exist in complete form.

The separate acquisition review establishes waveform-only plus fixed-policy input for the new audio Reader. Keeping the current Qwen imagery/ASR branch alongside that waveform-only Reader therefore avoids the previously disallowed overlap caused by the old Omni prefix. The current Qwen Reader's own pre-existing contextual stance remains inside its V/S observations, as the scoring plan explicitly states.

## Observation and probability checks

The reviewer independently checked four-window examples with present/missing text, audio and visual values. Product/mixture/separate/no_audio were tested with k1 and k2. The shared log-domain outputs and final OR probabilities matched independently constructed Gaussian/LLR emissions evaluated with canonical shared `src.temporal.fb`, with maximum discrepancy `1.1102230246251565e-16`.

- Product adds available S/A LLRs; V stays in its separate chain.
- Mixture takes the ratio of sums of available equal-variance Gaussian potentials. The common averaging constant cancels. Missing channels are excluded and both absent gives zero LLR.
- Separate uses three chains with the exact recursive OR-odds identity. Neutral missing observations leave their state prior present; they do not delete a chain.
- No_audio uses only V/S and is numerically invariant to arbitrary changes in the acoustic column; verified on the synthetic input.
- Empirical normal-score references are fitted separately per observed channel within the requested corpus using average ties. Audio does not enter the V/S rank references or native keys.
- The new waveform source is required complete and finite, even though the observation helper defines neutral missing behavior for general inputs. Missing S/V is neutral zero LLR after transformation.

The shared fixed decoder remains k1 stay .9 or k2 substate stay .8, uniform stationary initial mass and mean ten-window dwell. No duration grid, fitting or model-route change is introduced.

## No-audio reproduction relation

The required reproduction is specifically **`no_audio_k1/native_signed` versus stored `hmm_fixed`**. k2 is a different registered simple control and should not be described as the k1 reproduction.

For k1, source IDs, V/S normal scores, missing evidence, fixed transitions, OR inference, floor-grid mapping, centered within-rank, native window-max scale and native global scale are algebraically the same as the earlier `evidence_geometry/rank_k1/key_rank` reconstruction. Its saved `runs/20261213_evidence_geometry/r1/reproduction.json`, inspected in this review, records zero difference for all six primary metrics against `hmm_fixed`; maximum frame differences there were only `4.44e-16` / `8.88e-16`.

The current no_audio path is insulated from newly acquired audio except that the complete-input assertion must pass before any arm runs. Thus it is expected to reproduce the same metrics. The main agent must record this check again from the actual new screen before interpreting audio changes. No newly completed full-cohort reproduction is claimed by this review.

## Keys, grid and outputs

All four key definitions match registration: raw-three mean window max of V/S/A, native-window mean max of V/S, positive-native mean max of 0/V/S, and signed native-window plus global/std. Each base aggregate uses its own unlabeled cross-video standard deviation; no GT-derived constant, cutoff or corpus branch is fitted. The raw-three key intentionally remains audio-dependent even under no_audio temporal decoding. The plan correctly distinguishes `no_audio/raw_three` as a timing deletion from `no_audio/native_window` as an entire-output audio deletion.

Four structures × two k values × five readouts produce 40 files per corpus. Four key-only constant readouts are emitted once each, giving **44 per corpus / 88 total**. The evaluator file glob covers both temporal and key-only directories. Keys are fixed across temporal structures/k and the corresponding constant controls match them.

Frame mapping uses 4 fps midpoints, floor lengths and exactly-once coverage/finiteness assertions. A fractional-duration synthetic mapping check passed. Key-only curves use the same floor length. All scoring paths use only cached observations and metadata. GT enters only after prediction files close, through the unchanged `src.eval.evaluate_four_datasets.main` with explicit corpus and default test split; no metric logic is copied.

`launch/score.sh` passed `bash -n`, invokes both complete main corpora sequentially in the CPU environment, and writes to the separate `scored_r1` tree. Output directory and prediction file creation reject overwrite. The main agent must honor the registered wait for both completed acquisitions and use the repository's detached CPU-task/logging convention. No fix is requested, and no result may be promoted solely because this review passes.
