# Research Lab limitations

Quantitative verification uses synthetic ground truth. Real footage was run locally for diagnosis only (see [FOOTAGE.md](FOOTAGE.md)); nothing here is accuracy on football footage.

- **Camera model.** Each frame is registered to the first frame of its shot by a chained homography, so pan, tilt and zoom are followed. Planar scene points are modelled; players and on-screen graphics are masked or rejected as outliers, but nothing guarantees the rest of the background is planar. The original Foulpraisal application instead applies a per-frame translation that never reports failure, so it always shows numbers, but they are only valid while the camera does not zoom or tilt. The Lab withholds a measurement when the camera position is not known.
- **Fast pans and blur.** Motion blur widens every tracked point, so the per-point tolerances scale with the noise measured on each pair of frames, up to 2.5 times their base value. The fit precision limits do not change. When a frame cannot be registered against the keyframe, it is first matched against the last verified frame before a new shot is declared. Heavy blur, strong zoom, replays and cuts can still split a shot. None of this has been checked against ground truth on real footage.
- **Drift.** Offsets are chained, so error accumulates. The reported uncertainty combines the measured error of each registration, and frames beyond 3 px of accumulated uncertainty are unusable. Systematic bias is not modelled.
- **Segments.** After a cut or an unrecoverable loss the new shot has no calibration and is excluded. Re-registration to the reference view of an earlier shot is not attempted.
- **Calibration coverage.** Positions are trusted only inside the region spanned by the marked landmarks, with a 5% margin. A calibration that marks one penalty area covers about 5% of the pitch, so most players fall outside it and show N/A. This is deliberate: outside that region the projection is an extrapolation. The interface warns when a consistent fit covers less than 15% of the pitch. Mark landmarks spread over the visible pitch to measure more players.
- **Calibration pairing.** Geometry exposes some wrongly paired points (orientation conflicts, redundancy residuals) but not all. A mutually consistent mislabelling fits perfectly.
- **Calibration before analysis.** The calibration is marked on one frame and applies to the shot that frame turns out to belong to. Other shots are calibrated after the analysis, which recomputes the statistics from the saved tracks.
- **Ground contact.** Feet and ball are projected as ground points. An airborne ball is displaced.
- **Configuration.** Smoothing window, step, noise floor, sprint thresholds and control radius are unvalidated choices.
- **Noise model.** Synthetic noise is Gaussian and independent. Real jitter is correlated and box dependent.
- **Ball control.** An estimate from trusted foot-to-ball distance. Unseen players are not considered. The unknown share is reported with reasons.
- **Timing.** Timestamps are taken as supplied. `video_timeline` was tested on a synthetic container only. Some sources repeat frames after a frame-rate conversion, which the camera step tolerates but which makes frame-to-frame motion uneven.
- **Footage.** Permission to process or publish the candidate clips is not established. No footage, frame or output derived from it is published.

## Jersey integration and headless pipeline

- **Generalisation.** The research readers are development evidence only. Five-frame accuracy was markedly lower when the kit or number was absent from fitting, and no independent validation on newly authorised matches exists. Every prediction is advisory and carries this notice.
- **Crops.** The pipeline crops the full tracked person box. The research crops are SoccerNet person crops. Predictions on pipeline crops are not validated.
- **Decision rule.** The registered historical thresholds (0.35, 0.60) are applied unchanged. Nothing was tuned for the demonstration.
- **Offline versus causal.** The pipeline is offline: registered sampling needs the complete tracklet. `read_online` gives a causal estimate that is explicitly labelled and has no published results.
- **Precision.** Parity was verified in float32 on the CPU. The published refits scored with bfloat16 autocast on CUDA; the reader offers that option but it is not parity-tested.
- **Appearance diagnostics.** The cosine between a detection feature and its track's smoothed feature is recorded after the tracker update, so it is a consistency indicator, not the association cost.
- **Teams.** Two colour clusters over outfield torso colours. Team numbers are arbitrary, goalkeepers and referees are team 0, and colour clustering can fail when kits are similar.
- **Memory.** Frames are never retained, but per-track box arrays and per-frame camera scalars are, so memory grows with tracked boxes. Raw records are written as JSON lines, which is larger than a binary format.
- **Timestamps.** Taken from container presentation times in a decoding pass before analysis. Variable-frame-rate sources are flagged, not repaired.
- **Camera drift.** On MJPG-compressed synthetic video the pan estimate drifted by up to 1.5 px over 90 frames.
- **Annotated video.** Encoded with the ffmpeg bundled in `imageio-ffmpeg` at the container's nominal frame rate.

## Foul recognition

- **Incident review.** A reviewer can select a play directly or open a window from a full-match scan. The reviewer aligns the camera windows. Identical files are rejected by checksum. Different encodings of the same view, unrelated clips and out-of-domain footage can still produce misleading scores. The model cannot identify an offender or recommend a sanction.
- **Automatic spotting.** The [scan](README.md#full-match-scan) applies a classifier trained on selected incidents to one continuous recording. The score and local peak rules are engineering defaults. Replays, cuts and stoppages can trigger alerts. Weak peaks, sustained high scores, short spans without context and closely spaced incidents can produce misses. A repeated broadcast replay can produce a second alert. The window centre is an approximate location in the file. Match clock, event onset and referee decisions remain unknown.
- **Coverage.** Only 16 frames per window enter the model. The scanner records gaps over 0.5 seconds and skipped frames. Missing or inconsistent timestamps and frame counts can prevent completion. Review the exported coverage before interpreting a quiet stretch.
- **Validation still needed.** The [full-match evaluator](EVALUATION.md) is implemented. No eligible independent cohort was available. The Lab checks the supplied prior identifiers, file hashes and local job history. It cannot detect an unreported re-encoding, prove a match was unseen from clip identifiers or audit the annotators' independence. Historical match IDs are missing. External provenance and an independent annotation audit are essential.
- **Scope of event metrics.** The reference is a referee-awarded infringement. Disagreement with a referee can reflect judgement, camera visibility or timestamp ambiguity. Replays can create false alerts. Both regulation halves must have complete window coverage. Missing footage invalidates a run. The bootstrap resamples whole matches and can be unstable for small or correlated cohorts.
- **Evidence.** The [accepted replay](../experiments/validation-analysis-001.md) used cached features from 411 incidents with two to four views. Only 34 were no-foul cases. Single-view accuracy is unknown. Head agreement is not calibrated confidence. The Lab decodes raw clips and runs the frozen backbone in float32, so scores can differ from those produced using archived mixed-precision features. Generated-clip checks do not establish accuracy on matches.
- **Frame selection.** Camera windows use decoded frame indices. Video seeking can be approximate and four seconds at nominal FPS can differ from elapsed time. Inspect the sample grids before interpreting a score. The 16–900 frame range is an engineering limit, not an empirically optimised duration.

## Local service and interface

- **Local only.** The service binds to 127.0.0.1, has no accounts or authentication, and stores uploads, jobs and outputs under the git-ignored `lab/data`. It is not hardened for exposure beyond the local machine.
- **One job at a time.** A single worker serialises match analysis, annotation, experiment, scan, evaluation and incident jobs. Cancellation is cooperative. An in-progress file check, weight load or model call may finish before the worker stops. Deleting a cohort recording removes its entire local evaluation.
- **Annotated video.** Overlays are burned in, including each player's speed and distance so far (N/A where unavailable). After a recalibration the old video is served with an explicit stale label until it is re-rendered on demand.
- **Playback proxy.** Browser playback of the original uses an H.264 proxy made with the bundled ffmpeg. Analysis always reads the original upload.
- **Raw inspector.** Per-job indexes are held in memory for pagination, so very long matches need more RAM than the pipeline itself.
- **Frame extraction.** Frames are fetched by seeking; for some codecs seeking is approximate, so the calibration frame may differ from the decoded frame by a few frames.
- **Experiment laboratory.** Compares readers on the saved tracklets of one analysis. It reports agreement, never accuracy, because no ground-truth labels exist for uploaded footage.
- **Browser support.** Built and exercised in a Chromium-based browser only. The layout is designed for desktop widths.
