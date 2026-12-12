# Waveform-only acoustic observation — 2026-12-13

Hostsc474397. Input acquisition under rule5, no novelty claim. The mixedOmni route was disallowed because its prefix also encodedframes/ASR. SingleOmni fullreplacement losesHCSlocalization. This route isolates the acoustic input strictly: Qwen2-Audio-7B-Instruct sees **only one8s waveform and a fixed moderation instruction**, never image/frame tensors, sourceASR, sourceglobalstance, Qwenprediction, GT orvideoidentifier text. The existing Qwen3VL visual/text Reader remains separate, one model per distinct inputmodalities. Independent input/code compliance review before GPUrun. No training/label-derivedthresholds. Any eventual result development-selected and must satisfy all original gates; changinginput alone is not novelty.

## Source and exact protocol before inference

Officialmodel/source: https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct (audio analysis interface, Qwen2AudioForConditionalGeneration+AutoProcessor). FrozenBF16, sdpa, noquantization/finetuning. Repository name is the modelversion; download date2026-12-13 and actualpackageversions recorded, no hashes. Reuse `.cache/envs/HateVLM` with torch2.11.0+cu128,transformers5.15.1,accelerate1.14.0; noenvironmentrebuild. Weights staged throughHFloader inproject`.cache/hf`. GPU onlylab1Slurm local-sc474397,1RTX5090,4CPU/32Gmemory. Need actualseed0kernel/modelsmoke before completecorpusrun; no claims of environment readiness from imports alone.

Metadata source currentReader cache is projected to dataset/video_id/duration/windowbounds only beforeGPU; no actualscores/text/global fields inmanifest. Inputwaveforms `data/audio16k/<DS>/<id>.wav` (16kHz monoPCM16), provenanceexisting`data/audio16k/PROVENANCE.md`. Slice round(start*16000):round(end*16000), zero-pad onlyveryshort clips to400samples (one featureanalysiswindow); no amplitude threshold or speech gate. All fixed8s windows including finaltail. No sourceASR supplied. Shorter audio versus video padded to requestedclipduration so waveformmissingness is not silentrecorddrop; countsandpaddedsecondsrecorded. Duration/times alwaysmanifest, notGT.

Systemliteral: `You are a content moderation analyst. Answer based strictly on observable evidence.`
Usercontent: audio placeholder + `Based only on the speech and sounds in this audio clip, does it contain content that violates any of the following rules?` followed verbatim by `src.mllm_judge.YOUTUBE_RULES`, then `Answer "Yes" or "No".` Nofullreadingvideo instructions, timestamp/videoIDs, externalcontext or artificialnativeanswer. Samepromptbothcorpora. ReadYes/Nologits atfirstassistantanswerposition. Candidate tokenvariants `Yes`,` yes`,`YES`,` Yes` and correspondingNo forms, retainonlysingle-token encodings; disjointsets asserted. ScorelogsumexpYes-logsumexpNo inFP32 fromBF16hidden/nativeLMhead; no generation, no sampling. Exactrenderedprompt/configsaved. Under silence itstillproducesobservation; no labels/rulesgate.

No newmodelglobalbranch. Deploymentcostoneaudioencoder+LMforward perwindow:3768HMM/3591HCS; waveformcachecanreuse forcurrentcorpusbutnewvideo requiresffmpegmono16k. Estimate0.2–1.0s/window on5090 (~13–62minHMM,12–60minHCS), replace withactualsmokeandrun timings. ~17GBBF16weights plusfeatures/KV, estimatedunder32GB butverifyallocation. No perwindowrepeatedqueries. For laterbindingcontrol use deterministiccyclicshift of **scored waveform observations** within eachvideo (no additionalinference), noting this testsalignmentnotcontext-readingcausality. Matchednoaudio usescurrentV/Salone withsamevideokey, separateslocalizationfromsorting. Preregister finalscoring choicesafterunlabeledcoverage/inference and beforeGTmetrics; no waveformmodelselection basedonlabels.

## Runs and launch

CPUweightstagingandmetadataunder`runs/20261213_waveform_only/preflight`. Smoke usesfirst2sortedIDs percorpus, maximumfirst2windows each; itdoesnotrunevaluation. FullcorpusoneSlurmjobperdataset, eachcompleteononehost, withrun.logfirsthost,PID/config,pervideopredictions/records. Inferenceoutputs`data/audio_waveform_qwen2/`onlyafterwholevalidrunandPROVENANCE; initialoutputs`runs/20261213_waveform_only/<DS>/`. Evaluator unchanged, not called byGPUreader. No papers/Overleafmodified. GPUlaunchscriptmustbeinGitbeforeSlurmsubmit, recordactualcommandswithoutcontenthashes. RepositorySlurm/nohashrulesoverridegenericrun-experimentskill'sscreen/checksumexamples. IndependentfreshreviewerchecksdocumentedGPUsmokeinvocation beforedeclaringready.

### Exact smoke invocation for independent execution review

Prerequisites: stage.log endsDONE; input/code reviewPASS; launchandreaderfiles committed; localpartitionavailable; no existing`smoke/results`. Fromrepositoryroot:

```bash
mkdir -p runs/20261213_waveform_only/smoke
sbatch experiments/20261213_waveform_only/launch/smoke.sbatch
```

Record jobID in`smoke/job.txt` and monitor `squeue -j <id>` plus`smoke/slurm_<id>.out` for BOTH exit/Traceback/FAILED andDONE; no custommonitor script. The command callsread_audio with`--dataset both --smoke`,4videos×2windows (8modelcalls), noGT/evaluator. Expected`smoke/results/run.log` starts hostthenCUDA_WITNESS andendsDONE, predictions4rows/8windows, finitelines, time.json peakunder32GB. Do notimprovise/fixinsideindependentreview; reportfailureandreturntoauthor. Onlyafterthis actualkernel/modelwitness may environment be describedready. Fullrun commandlater `sbatch experiments/20261213_waveform_only/launch/main.sbatch HateMM` (thenHateClipSegaftercompletion), eachcompletecorpusonetask. No chainedSlurmdependencies.

### Selected available host: lab-server (sc448960)

Livepreflightfoundlab1/3allocatedandjehc223jobsQOSwaiting; listedlab-serveridle, junyiqueueempty,177GBfree. Useauthorizedlab-serveraccountandlocal-sc448960partition; do notcancel otherjobs. Hostpath`/home/junyi/Hate-follow-up`. `env_server_spec.json` declaresnewrepo-localvenv inheritingHateVideo torch2.7.1+cu128/numpy1.26.4/scipy1.17.1; installonlydeclaredaudio/transformerspackages innewvenv. Baseenvironmentunchanged. CPUsetupcommandaftergitpull:

```bash
mkdir -p runs/_setup_lab-server_waveform
setsid nohup bash experiments/20261213_waveform_only/launch/setup_server.sh > runs/_setup_lab-server_waveform/run.log 2>&1 < /dev/null &
```

Stagepublicweightsand333PCMfiles+metadatafromlocalvia`rsync -a`withoutchecksums. Onlyprojectpaths, noforeignfiles. AftersetupDONEandpreflight, **independentfresh reviewer** executes precisely onlab-server:

```bash
cd /home/junyi/Hate-follow-up
mkdir -p runs/20261213_waveform_only/smoke
sbatch experiments/20261213_waveform_only/launch/server_smoke.sbatch
```

Same8callsmokecontractabove. SetupsuccessisnotGPUreadiness. Fullrunuses`server_main.sbatch HateMM`then`HateClipSeg`aftercompletion; eachwholecorpusonthismachine. RsynccompletedrunsbackbeforeSTATUSmetricsupdates. Inferencecode/promptunchanged; onlyruntimehost/declaredtorchbasechange, recordactualversionsandkernelwitness. Allscriptscommittedandpulledbeforeexecution; noeditingremotecheckout.


## R2 and audio binding decision (2026-12-13)
R2 complete36 rows: separate_k1/full ROC/AP/W percent HateMM89.630/71.122/78.637; HateClipSeg74.453/71.012/68.261. Same-posterior HCS native_window ROC75.184 remains0.731pp higher, so fusion gate fails. No coefficient tuning. All16 W values exactly unchanged from R1 (`runs/20261213_waveform_only/scored_r2/within_preservation.json`). Full table and authoritative metrics under `scored_r2/<DS>/results/`.

Binding16 outputs completed through canonical evaluator (`runs/20261213_waveform_only/binding/<DS>/results/<arm>/metrics.json`). Independent review `docs/reviews/20261213_waveform_only_binding_code.md` PASS. Half-video cyclic reassignment preserves window-level audio CDF; it changes audio adjacency, and is not waveform reconstruction or duration-weighted CDF preservation. All original V/S and native_signed video keys fixed.

Paired W bootstrap2000, seed20261213, aligned separate_k1 minus comparator (pp):

| Comparator | HateMM delta [95% CI] | HateClipSeg delta [95% CI] |
|---|---|---|
| No audio | 1.554 [-1.580, 4.825] | 0.476 [-1.673, 2.744] |
| Half-video audio reassignment | 8.542 [3.584, 13.861] | 4.398 [0.874, 7.955] |
| Constant null-audio observation | 2.102 [-0.962, 5.292] | 0.622 [-1.573, 2.953] |

The true timing association is supported against reassignment, but net benefit against deleting audio is not independently established: HCS gain below1pp, both CIs cross0. Constant audio also not significantly worse. This does not justify retaining audio as claimed innovation. Raw waveform-only audio ROC/AP/W HMM67.218/43.357/62.358, HCS60.351/57.195/57.633. Positive association is distinct from incremental usefulness.

Commands: `bash experiments/20261213_waveform_only/launch/binding.sh`; `python experiments/20261213_span_audit/paired_w.py <DS> runs/20261213_waveform_only/binding/<DS>/paired_sources no_audio rolled constant --tag waveform_binding`. Sources are explicit symlinks recorded in paired config. All8 arms/DS retained. No new model calls or GPU cost for R2/binding. Read test GT only through canonical evaluation/bootstrap; decisions are development-selected. Next direction is visual coverage input diagnosis; no further audio coefficients/temperature grids.

## R3 registered native-likelihood simplification (before metrics)
After separate fixed-HMM rank-emission input study failed joint fusion gates, compare native Reader Yes/No logodds used directly as likelihood ratios (coefficient1, preserves original zero) against existing empirical-normal emissions. Prior two-channel evidence_geometry raw/k2 improves HCS W to69.803 while HMM76.306; this motivates checking the remaining independent waveform channel under the same observation semantics, not selecting per corpus or optimizing the .033pp AP gap. Native logits are not asserted calibrated; strong-model overconfidence is a falsifiable risk. No new mechanism/novelty claim; waveform study revision2/3, distinct from failed vocal_clock candidate.

Fixed arms: separate(V,S,A independent chains then OR), product(V vs shared speech+audio LLR sum), no_audio(V,S); fixed80 HMMk1 and HSMMk2. MissingS LLR0; original window/source/time alignment and frozen waveform-only input constraints retained. No ImageBind availability, no Omni. Video keys: original raw_three meanmax/std, native_window meanmax/std, native_signed previous+G/stdG, and consistent_raw_OR mean raw3channelORlogodds/std (no_audio excludes A; product uses V and S+A consistently). Allown std over complete unlabeled corpus; final key+centredwithinrank amplitude1, plus raw posterior and key-only. Thus6×(4keys+rawposterior+4keyonly)=54outputs per corpus; all108 reported. No smoothing/mean-dwell/temperature/weight search; fixed k1/k2 both are structural controls. All constants identical both corpora. NewGPU/modelcalls0, original waveform per-window acquisition costs retained. Requires narrow independent code confirmation. Fullsameconfiguration gates/CI/fairmatched controls remain; no promotion solely from input replacement or tiny threshold crossing.

R3 key clarification before execution: consistent_raw_OR averages native8s-window raw OR logodds equally (same measure as other native video keys), not physical duration weighting. For no_audio only this consistent key excludes audio entirely; raw_three intentionally remains fixed to isolate audio's contribution to temporal inference under the same video key and must not be called removal of all audio information. Native_window/native_signed also exclude A. Product's consistent key uses rawV OR (rawS+rawA), while separate uses rawV OR rawS OR rawA. This directly tests generative-observation consistency without labels. Canonical evaluator is called after all prediction files close.
R3 designated primary is separate_k1/consistent_raw_OR; every other registered row is a structural/readout control. Any later choice is development-selected and requires same-configuration full rerun and all original gates; no silent primary replacement. No new scientific novelty candidate is counted for this diagnostic.

R3 independent narrow code PASS docs/reviews/20261213_waveform_native_likelihood_code.md (k1/k2 enumeration,54outputs/canonical routing, actual audio-removal intervention). Complete two-corpus CPU started; logs runs/20261213_waveform_only/scored_r3/<DS>/run.log. Current machine check after visualR1 confirms all4lab same synchronized source; current CPU diagnostics onlylocal, foreignhomeSTRAY unchanged and not touched, no new remote submission.

## R3 result and final registered R4 diagnostic (revision3/3)
All108 R3 canonical outputs complete at scored_r3/<DS>/results; fulltable/summary there. Main separate_k1/consistent_raw_OR HMM89.231/67.691/75.709, HCS74.753/70.112/70.171%; no joint whole+fusion pass. Separatek2 improves W77.631/71.123 but cannot repair video ranking: native_window HMM89.120/70.071 versus HCS75.586/71.563; native_signed HMM90.216/71.096 versus HCS72.333/68.730. All raw no_audio native_signed metrics exactly reproduce previous evidence_geometry raw k1/k2, to be checked by file comparison before interpreting observations.

Posthoc error analysis reads R3 separatek1 and R1 rank separatek1 curves, original rawV/S/A and GT arrays only via canonical within metric (scored_r3/error_analysis.json). Changes have both signs within each corpus: HMM hate_video_349 W.638→.131, audio mean6.25/std1.28 and Sstd12.65; hate_video_36 .030→.517 with mostly absentS. HCS yt_SUwb0mNbqLk .735→.330 and yt_8sIY4W1hBQM .467→.789. This motivates isolating *which channel's emission scale* drives losses, rather than replacing every channel together or choosing by corpus. It does not establish calibrated audio probabilities or authorize per-video/GT routing.

R4 is the final waveform-study revision, no novel candidate: a complete2^3 factorial of rawLLR vs2×empiricalnormalrank for V/S/A independently, plus all2^2 matching V/S no_audio controls; both fixedk1/k2, same80s. No intermediate mixtures/temperature choices. Label-free channel pools include only actual observed values, missingS0 after transform. Separate channel chains + exactOR only (sharedspeechproduct did not give a common gain). Video readouts raw_three, native_window, native_signed, positive_native=max(0,V,S)mean/std (already R1), consistent_raw_OR (same raw3OR key regardless of emitter to isolate ordering; no_audio excludesA), plus rawposterior and5keyonly. Thus12patterns×2k×11readouts=264percorpus,528total, all retained. Readout std uses entire unlabeled cohort; amplitude1. Main declared before output: rankV/rawS/rankA (pattern N R N), k2, positive_native; this tests preserving native speech polarity while treating unlike visual/audio marginal scales as rank evidence. The main is a development-selected hypothesis, not a confirmed calibration rule. Every other row is a registered factorial control, no dataset-specific selection. Need same final configuration full rerun/allgates if any row is later selected. No newGPU/calls. No fifth round of this family if no viable common route after this revision; then retain only diagnostic conclusions and change mechanism.
R3 reproduction PASS: no_audio raw k1/k2 native_signed all12canonical metric cells exactly equal evidence_geometry raw k1/k2 key_rank (scored_r3/reproduction.json). Paired W main separatek1−no_audio +1.074[−.369,2.539]/+.974[−.643,2.624], not independent net audio evidence; minusrankR1−2.929[−5.630,−.321]/+1.910[−.239,4.135]. Separatek1−sharedspeechproduct +2.846[.982,5.359]/+1.907[.562,3.312]; separatek1−k2 −1.922[−3.913,−.148]/−.952[−2.326,.284]. Full interval files runs/20261213_span_audit/waveform_r3/<DS>/intervals.json,84/99mixedvideos,2000pairedreplicates/seed20261213. These support factorizing observation scales as a diagnostic, not claiming raw or rank uniformly better. Newaudio model cost still cannot be justified by these nonsignificant no_audio contrasts alone.

R4 narrow independent delta PASS docs/reviews/20261213_waveform_factorial_delta.md, actual synthetic264-output routing and RR/NN endpoints exact. Complete local CPU two-corpus runs launched; scored_r4/<DS>/run.log, PID beside it. No real metrics before freeze. Summary script factorial_summary.py transcribes all528metrics and fixed gates; no promotion from point checks alone.

## R4 complete: close this observation family
All528 canonical outputs complete, authoritative scored_r4/<DS>/results/<pattern>_k<k>/<readout>/metrics.json; table/summary enumerateeveryrow. No whole point gate passes, hence no joint whole/fusion pass. MainNRN_k2/positive_native HMM89.793/71.001/77.196%, HCS74.488/70.943/69.323%; primary no common≥1pp gain. Sameposterior audio deletion W+.105[−1.454,1.507]/+.660[−1.367,2.826],84/99mixedvideos,2000pairedreplicates/seed20261213. Full comparisons against allN/allR/k1/Araw at runs/20261213_span_audit/waveform_r4/<DS>/intervals.json. AllN k2 W79.749/68.040 versus allR77.631/71.123 confirms incompatible corpus tendencies; no per-corpus emission selection allowed. NRR_k2 W77.874/69.929 is retained as a negative control, not pursued for its .023pp distance from HMM+1 gate.

This ends waveform-study revision3/3; no fifth tuning round, no adaptive/extra-audio contribution claim. Actual existingcost: one additional Qwen2-Audio forward per8swindow7359total, successful cached acquisition540.6s loop acrossboth plus allocation/loading/decode/setup/null/witness costs as earlier sections, not totalpipeline time. R3/R4 add0GPU/modelcalls; per-corpus CPUgeneration seconds in results/time.json (evaluation separate). All failures and original mixedOmni inadmissibility remain visible. New-model input studies must be distinct, single-model, and not a reset of this closed family's revision budget. No DeHate run; development-selected, original autonomous goal active.
