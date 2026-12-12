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
