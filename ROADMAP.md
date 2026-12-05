# Development roadmap

## Sports video research programme

**5 December 2026 · Game 8 diagnosis.** The development-only diagnosis of the frozen jersey reader is complete. With no threshold, five frames ranked the labeled number first on 120 of 321 known tracklets. About two thirds of the historical rule's errors were wrong number candidates, a fifth were correct candidates suppressed by the 0.35/0.60 band, and scores built from confidence and image measurements separated unreadable tracks weakly (ROC-AUC at most 0.67). No decision rule fitted on game 8 met the earlier coverage floors. The match-held-out refits of the historical recipe are now complete: five-frame top-1 on the held-out match was 16.0% (152 of 950) against 94.7% on same-match tracklets, and 0 of 266 where the number was absent from fitting or seen only under another kit. The digit-compositional head, tested first, gave 172 of 950 held-out tracklets against 152 (+2.1 points, below the registered 5-point criterion), none of the 181 absent numbers, and 51 of 475 where the kit was absent. [Digit head](experiments/jersey-digit-001/results.md) A fresh evaluation needs newly authorized matches. [Match-held-out refits](experiments/jersey-lomo-001/results.md) [Diagnostic report](experiments/jersey-game8-diagnosis-001/results.md)

**5 December 2026 · Independent study.** The first independent jersey study is complete. Five frames substantially reduced CPU service time. The sampled matches did not establish the two-point accuracy margin, and decision coverage fell below the registered floor. The confidence stop missed its latency target. Game 8 was reserved for development and subsequently used for diagnosis. The next evaluation needs additional held-out matches after the operating point is frozen. [Paired results and limitations](experiments/jersey-independent-001/results.md)

| Stage | Status on 5 December 2026 | Evidence or completion condition |
|---|---|---|
| Recover existing experiments | Completed for detection validation, given-box motion tracking, known-number jersey voting and cached foul decisions | [Detection](docs/detection-audit.md) · [Tracking](experiments/motion-control-002.md) · [Jersey](docs/jersey-audit.md) · [Foul recognition](experiments/validation-replay-001.md) |
| Establish provenance of historical appearance results | Partial | Box identity, split overlap and one run's metric arithmetic are verified. Per-run image, detection and feature provenance remains incomplete. [Tracking and ReID audit](docs/tracking-reid-audit.md) |
| Evaluate temporal jersey budgets independently | Completed. Criteria not met | Five frames cut median service time from 3,354 ms to 48.7 ms and failed the accuracy-margin and coverage gates on games 7 and 11. [Independent study](experiments/jersey-independent-001/results.md) |
| Diagnose jersey failures on the development match | Completed. Exploratory, one match | Number evidence is the main limit, the abstention band a secondary one, and unreadable detection needs its own signal. A diagnostic challenger rule is frozen as a comparator. [Diagnostic report](experiments/jersey-game8-diagnosis-001/results.md) |
| Measure match shift in the jersey fitting recipe | Completed. Development evidence, not independent | Three refits held out games 4, 6 and 9. Held-out top-1 was 16.0%, same-match 94.7%, adequacy gate passed. [Results](experiments/jersey-lomo-001/results.md) |
| Test a digit-compositional jersey output | Completed. Primary and mechanism criteria not met | 172 of 950 against 152 held out, 0 of 181 absent numbers, kit dependence remains (10.7% kit-absent). [Results](experiments/jersey-digit-001/results.md) |
| Test stronger colour augmentation under the same folds | Completed. Unseen-kit and unseen-number criteria missed. Overall guard passed. | 66/475 unseen-kit readings against 51/475 with the digit head, below the registered 75. All models scored 0/181 on unseen numbers. [Comparative report and figure](experiments/jersey-colour-001/results.md) |
| Evaluate a frozen jersey challenger on new matches | Blocked on newly authorized match-disjoint material | Games 4, 6 and 9 are exposed, game 8 is development, and games 7 and 11 stay sealed against tuning. Freeze model and rule before inference. |
| Compare motion, HSV and learned association | Planned | Require identical boxes and pixels, verified loading, match-disjoint cohorts and a separate end-to-end detector condition. [Baselines and ablations](docs/tracking-reid-audit.md) |
| Compare VARS and V7c | Blocked on authorized validation video and annotations | Require a complete one-to-one join on all 411 reference incidents. [Paired protocol](docs/vars-protocol.md) |

The remaining phases below describe the established multi-view action-recognition stream.

## Phase 2 · Recover a defensible baseline

**Status on 4 December 2026.** The cached V7c validation replay is sealed and its post-replay analyses are complete. The paired VARS comparison is pending authorized validation inputs. The comparison protocol now requires both models to score all 411 reference IDs with matching labels. Missing scores must appear in the coverage record and block the headline comparison.

1. **Preserve provenance.** Use the recovery inventory to fingerprint private copies. Search backups for epoch 31 and retain embedded config, checkpoint hash, dataset revision and producing log together. Record reimplementations or replacement runs under new IDs. Resolve transfer rights before importing legacy code.
2. **Build the incident manifest.** Store release, split, source match, source incident/time, view, clip checksum, label, ambiguity, inclusion decision and exclusion reason. Compare every recovered cache key with authorized annotations. Split-local action numbers recur and cannot establish global identity. Group related views and replay segments, check shared matches, clip hashes, near duplicates and overlapping time windows across partitions. Quarantine unresolved overlap and report counts. Preserve both the legacy binary and VARS eligibility policies as named versions.
3. **Recover validation predictions.** The four-head cache replay and dtype checks are complete. Reconcile the original annotations, raw videos and view IDs with the accepted manifest. Preserve any change in cohort, preprocessing or weights under a separate run ID. Check coverage and binary labels before computing paired differences.
4. **Rebuild raw-video parity.** Retrieve the exact encoder initializer, pin decoder and transforms, compare features recomputed from representative clips and regenerate missing test features after the protocol is frozen. Log tolerance, platform and any mismatch. Establish a CPU smoke run and a pinned GPU environment. Record replay, retraining and reconstruction as different activities.
5. **Freeze evaluation.** Choose thresholds, augmentation, architecture and stopping rules on training/validation only. Historical seed scripts already examined the original test set. Document that exposure and obtain a fresh held-out match/competition cohort for strong generalization claims. Record balanced accuracy, macro F1, per-class precision/recall/F1 and support, confusion matrix, ROC-AUC and PR metrics with the positive label explicit. Define average precision versus trapezoidal PR-AUC. Report minority-positive PR alongside foul-positive PR. Report undefined metrics explicitly.

### Proposed software boundaries

Add Python modules only as their Phase 2 contracts become testable. A data module owns stable incident IDs, grouping, masks and eligibility. Preprocessing owns frame sampling, normalization and content-addressed feature caches. A PyTorch model module owns the encoder, fusion and head with independent parameter counts. A training entry point consumes a versioned config and writes an immutable run. Evaluation consumes incident-keyed scores to compare models without decoding video again. An inference entry point uses the same preprocessing contract as extraction. Keep candidate detection separate so evaluation on trimmed clips has a clear denominator.

Plan config-driven commands for extracting features, training a head, predicting and evaluating saved scores. Add package metadata, dependency locks and tests with the first executable baseline. Synthetic fixtures should detect incident leakage, cache/config mismatches, invalid masks, threshold leakage and faulty confusion-matrix orientation without requiring SoccerNet access.

### Run record

Allocate a new run ID and fail on collision. Save resolved machine-readable configuration, code revision, research question, hypothesis, dataset release and partition hashes, cohort and exclusion policy, model/weight hashes, hyperparameters, seeds, loss, optimizer, software and hardware, start/end and training duration, threshold choice, keyed predictions, metric definitions and resource measurements. Append observations, limitations and conclusion to a human-readable experiment log, including failed and negative results. Link reruns to their parent. Keep restricted payloads in private storage.

## Phase 3 · Controlled experiments

Compare one V7c head with the four-head ensemble on the same encoder features to isolate the gain and incremental cost of ensembling. Vary one of BCE/standard cross-entropy, weighted loss, focal loss, class-balanced loss, sampling, feature augmentation or fusion at a time. Test whether gains in no-foul recall survive at comparable foul precision. Begin with frozen features where compute is limited. Profile the encoder before selecting a lightweight 3D CNN, temporal shift or temporal aggregation alternative. Document hardware budget and literature justification before expanding the model set.

Measure total/trainable parameters, deployment bytes, MACs with counting convention, memory peak, training time, throughput and median/tail latency. Fix device, precision, resolution, clip duration, views, batch size and preprocessing; record warmup, repetitions and GPU synchronization. Time the cached head, the classifier including its encoder, and end-to-end video processing separately.

## Phase 4 · Validate robustness

Repeat critical comparisons across declared seeds. Present paired changes and uncertainty, bootstrapping by match where IDs and sample counts support it. Distinguish seed variation from sampling uncertainty. Stratify by view, ambiguity, occlusion and held-out competition. Apply controlled blur, compression, lighting and resolution changes to held-out clips. Record severity, counts, PR/ROC curves and categorized errors. Small no-foul strata need their denominators alongside scores.

## Phase 5 · Scientific output

After reproduction, build a literature review and gap analysis, a two-page research summary, architecture figure and manuscript around the evidence, including unsuccessful experiments. The provisional aspirations of 75–80% balanced accuracy, 80%+ ROC-AUC, 75%+ no-foul recall and 0.50+ no-foul F1 are planning targets. Revisit them after a common-cohort baseline and literature review.
