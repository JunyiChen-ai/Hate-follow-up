# Contrast-sensitive temporal coupling: known smoothing control

2026-12-13, development-selected. **Independent proposal review STOP as a new candidate (rule4: pure smoothing).** See `docs/reviews/20261213_contrast_chain_proposal.md`. Continue only as a known strong smoothing control under the user-authorized decoder simplification study; do not count this as formal candidate5 or claim novelty/promotion for the Potts transfer.

Separate from the ongoing Q35 R2 input study; that run and its controls remain unchanged. This control reuses the original Qwen3-VL-8B Reader in `runs/20261209_unified_elegant/iter1a_unified_verdict/main/predictions.jsonl`, one complete HateMM215/HateClipSeg118 corpus each. No Q35/Omni/audio mixture. No paper changes.

## Problem, source and falsifiable mechanism

Fixed80 HMM and explicit-duration/BMA have not shown a stable advantage over matched simple alternatives. Fixed smoothing can also spread evidence across sharp changes. Test whether the *location* of temporal coupling matters beyond its average strength. Retain ordinary two binary modality chains and exact OR fusion, but lower a pair's disagreement penalty when that modality's observed evidence changes sharply.

Source is contrast-sensitive Potts regularization in [Boykov–Jolly, ICCV2001](https://my.eng.utah.edu/~cs7640/readings/boykov_iccv01.pdf), with the unsupervised contrast scale in [GrabCut, SIGGRAPH2004](https://pub.ista.ac.at/~vnk/papers/grabcut_siggraph04.pdf). The source methods use interactive labels/appearance estimation, and GrabCut's global smoothness constant was tuned with GT. We transfer only the contrast-dependent pair penalty; no scribbles, GT fitting, learned appearance model, training-set-selected constant or graph-cut novelty claim. Exact chain marginals replace hard graph-cut segmentation.

For each modality, retain `u_i = 2 * normal_quantile(empirical_rank_i)` over actual observed values in the complete unlabeled corpus. Missing S has neutral unary0 exactly as the baseline. For adjacent windows where both observations exist, let d_i=u_(i+1)-u_i, s²=mean(d_i²) **within that video's valid edges**, and w_i=exp(-d_i²/(2s²)). When no valid edge or s²=0, w=1. Edges touching missing S retain w=1; missingness is not mistaken for observed contrast. No labels enter this computation.

Conditional path density is proportional to exp(sum_i u_i*y_i - sum_i beta_i*[y_i != y_(i+1)]), beta_i=log(9)*w_i. Equal initial state mass. This is an observation-dependent conditional model, not a new generative duration likelihood. beta=log(9) exactly matches the fixed80-second HMM switch probability.1 on the8s grid. beta=0 gives independent windows. Compute exact forward/backward log-odds, independently for V/S, then OR log-odds logsumexp(v,s,v+s). No duration mixture, minimum segment length, threshold or new source model.

## Prior failures read; difference

Read `research-wiki/DIRECTIONS.md` (BND boundary queries, shifted-grid TIL and shared-boundary M3), the archived joint_states and vocal_clock READMEs, the current concern audit, and R1/R2 Q35 complete-HMM diagnostics. None establishes that this contrast placement is useful. BND asks another MLLM boundary question; shared M3 forces modality boundaries to agree; vocal_clock slows transitions based on physical audio activity and failed with availability masking. Here each modality has its own edge contrast from already observed semantic scores, no activity gate/new inputs, and transitions relax at large changes. Search of local code/docs for anisotropic/contrast-sensitive/Potts/edge-aware/adaptive-transition found no previous implementation; independent novelty review still required. A generic CRF or ordinary smoother is not itself a novelty claim.

The observed test failures motivate this design but labels are read only by later evaluation/error analysis. At registration no control curve or metric had been computed; completed results follow below.

## Constants, primary and controls frozen before evaluation

Main: contrast coupling, original native no-numeric-global key plus centered within-video frame rank, amplitude1. Native key=mean over windows of max(actual V,S), divided by its corpus standard deviation. Same rules for both corpora, no per-corpus/per-label routing. Other readouts are original signed-global key and raw posterior; key-only for the two keys and global-only are included. All curves use original4fps frame-center/step/floor protocol and the sole canonical evaluator.

Twelve decoder arms, each with these three readouts (36), plus3 key/global-only controls: **39 outputs/corpus,78 total**.

- contrast (main).
- mean coupling: replace valid-edge beta by its within-video valid-edge mean, retain missing-edge beta=log9. This matches average coupling and missingness while removing placement.
- shifted coupling: circularly shift the weights over valid-edge positions by max(1,floor(number_valid_edges/2)), retain missing-edge values. Preserve the entire weight multiset. If fewer than2 valid edges or all weights equal, report ineffective intervention, do not pretend it is informative.
- fixed80 HMM k1; fixed80 HSMM k2; independent.
- moving3, Gaussian sigma1/radius3 and median3, nearest boundaries, each applied either separately before OR or to fused independent OR after fusion (six arms). This prevents choosing a weak smoothing placement.

No continuous hyperparameter grid. The sole new scale is the source-defined unlabeled per-video mean square difference, not selected on GT. Full vs mean/shifted/fixed/simple controls are the component tests. Full vs key/raw/signed test fusion and W preservation. FixedHMM signed must reproduce the six canonical cells of `runs/20261213_concerns/final/<DS>/results/hmm_fixed/metrics.json` exactly before performance interpretation.

## Cost, validation and gates

Reuse all Reader caches:0 new model calls/0 new GPU preprocessing. Per new video still pay the original8B Reader cost; this does not make inference free. Additional two-state forward/backward and edge scales are O(N), expected seconds onCPU for333 videos; measure separately from evaluation. Use HateVideo, detached CPU launch and logs/PID/config under `runs/20261213_contrast_chain/r1/<DS>/`.

Proposal review completed with STOP for novelty; independent code review subsequently passed for the permitted control (docs/reviews/20261213_contrast_chain_code.md). Author enumeration of all2^N paths on short sequences; exact fixed/zero-coupling identities; missingness and shifted-multiset tests; finite degenerate/one-window curves. No evaluator copy or cross-experiment imports. Canonical metrics only after full source generation.

Original user stop gates unchanged: lockedFull baseline, ROC/AP losses<=.5pp/W<=1pp and a common primary metric+>=1pp onboth. Claim adaptive coupling necessary only if W+>=1pp onboth versus strongest matched simple *and* mean-coupling, with paired video-bootstrap95% lower>0; aligned placement must also beat shifted control. Otherwise remove/downgrade unsupported adaptation and still meet the whole gate; no renamed complexity. Fusion AP/ROC within.5pp of raw/no-global alternatives, preserve W, Full-Key AP CIpositive both for a local AP claim. All original independent review/latest-baseline/external-validation restrictions apply. No DeHate before main viability. Control study max3 revisions, branch by rule9, archive if no qualifying gain. This is not a formal method candidate or an innovation claim. Four executed method candidates remain archived; this separate rejected proposal is recorded honestly. A useful simple decoder may support system simplification only under all original user gates and independent review of the final system.

已按独立STOP降为已知对照后实现。`model.py` 使用稳定的二值 log-odds 消息递推，避免从大路径配分函数相减；并未改变条件能量。72个短链全路径枚举最大误差2.23e-15，零耦合严格等于原unary，固定耦合对应原fixed80 HMM，缺S边/shifted多重集/极端有限性检查通过。证据runs/20261213_contrast_chain/math/checks.json。`score.py`只调用统一评测器；所有39曲线先生成再评测，并强制固定HMM/signed复现原权威指标。当前尚未运行实际控制指标，等待独立代码审查。


## Complete first control round

Host sc474397, 2026-12-13. Independent code review PASS, including exact enumeration and mocked canonical routing without real GT. Commands:

```bash
python experiments/20261213_contrast_chain/score.py HateMM runs/20261213_contrast_chain/r1/HateMM/results
python experiments/20261213_contrast_chain/score.py HateClipSeg runs/20261213_contrast_chain/r1/HateClipSeg/results
python experiments/20261213_contrast_chain/report.py
```

Both complete, 39 canonical outputs each. Fixed HMM/signed three metrics on both corpora reproduce the locked fixed control **exactly**, recorded in each reproduction.json. Primary contrast/no_global ROC/AP/W: HateMM89.029650/69.412103/75.141452; HCS75.406644/71.462107/69.586670. All39 common configurations fail the whole gate; summary/table are transcriptions of `runs/20261213_contrast_chain/r1/<DS>/results/original/<mode>/<readout>/metrics.json`.

Contrast W minus fixedHMM: -1.941426/+1.801603pp; minus matched mean-coupling: -0.5525/+0.6697pp approximately. Both-corpus adaptation necessity is already false at the point estimates. Shifted control is lower, but boundary placement beating a deliberately misaligned control alone does not establish utility over fixed or average coupling. Paired W analysis runs with `experiments/20261213_span_audit/paired_w.py <DS> runs/20261213_contrast_chain/paired_inputs/<DS> mean shifted fixed_hmm fixed_hsmm independent moving_pre gaussian_pre median_pre moving_post gaussian_post median_post locked_full --tag contrast_control`; 2000 paired mixed-video samples, seed20261213. No claim of adaptation necessity or new novelty; no tuning of source scale following these labels. Reader input remains original8B and all output is development-selected. Full cost and intervals retained under runs.


Paired W completed at `runs/20261213_span_audit/contrast_control/<DS>/intervals.json`: contrast−fixedHMM HMM−1.941[-3.911,.019], HCS+1.802[.428,3.248]; contrast−mean HMM−.553[-2.262,1.179], HCS+.669[-.361,1.802]; contrast−shifted HMM+1.026[-1.389,3.532], HCS+1.239[-.429,2.945]. Thus edge placement fails independent necessity on both corpora, even though HCS beats fixedHMM. HCS Gaussian pre/post differences also have intervals crossing0. No scale tuning or follow-up adaptive version is justified from this study; retain the suite as known references, reject the proposed adaptive replacement. This is one rejected novelty proposal/known-control study, separate from the four executed novel-method archives.

Actual CPU all39 generation wall2.516s/2.283s, including JSON emission; contrast decoding only.0344s/.0289s, shared transform.0362s/.0362s and edge construction.00683s/.00399s. Evaluation/bootstrapping excluded, zero new GPU/model calls; base Reader cost unchanged. All-three-metric paired comparisons against key_only/locked_full/fixed_hmm/mean/shifted are also being retained under `runs/20261213_contrast_chain/paired/<DS>/<comparison>/intervals.json`, using the existing canonical CLI `experiments/20261213_audio_local/paired.py`,2000 resamples of215/118 whole videos, seed20261213. Its W intervals can differ from mixed-only84/99 resampling above; no method fitting uses GT.

All10 all-metric paired comparisons completed. Full-Key AP HMM+1.072[-1.101,3.430], HCS+2.309[.790,3.977]pp: local AP contribution is not established on both corpora. Against lockedFull, ROC HMM−1.197[-2.247,−.307], HCS+3.221[.432,5.839]; AP−1.287[-3.104,.346]/+2.866[.137,5.081]; W−1.756[-3.677,.051]/+.800[-.652,2.282]. Complete all-metric intervals against fixed/mean/shifted retained at the paths above. Whole-video and mixed-only W resampling give slightly different intervals; neither changes the failed necessity and whole-gate decision. Independent result audit PASS `docs/reviews/20261213_contrast_chain_result_audit.md`: all234metric cells/39table rows, six reference cells and24W contrasts checked; point gates are explicitly not final promotion gates.
