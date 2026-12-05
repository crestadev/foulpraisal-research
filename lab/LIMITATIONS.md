# Remaining limitations (camera, movement and calibration)

All verification so far uses synthetic ground truth. Nothing here is accuracy on football footage.

- **Camera model.** Translation only. Perspective-dependent image motion from a real pan-tilt-zoom camera is not corrected; a per-frame misfit test and a cumulative scale and rotation budget suspend measurement instead.
- **Drift.** Offsets are chained, so error accumulates. The reported uncertainty assumes independent step errors plus a 0.02 px per-step floor. Systematic bias is not modelled.
- **Segments.** After a cut, zoom or unrecoverable loss the new segment has no calibration and is excluded. Re-registration to the reference view is not attempted.
- **Calibration pairing.** Geometry exposes some wrongly paired points (orientation conflicts, redundancy residuals) but not all. A mutually consistent mislabelling fits perfectly.
- **Ground contact.** Feet and ball are projected as ground points. An airborne ball is displaced.
- **Configuration.** Smoothing window, step, noise floor, sprint thresholds and control radius are unvalidated choices.
- **Noise model.** Synthetic noise is Gaussian and independent. Real jitter is correlated and box dependent.
- **Ball control.** An estimate from trusted foot-to-ball distance. Unseen players are not considered. The unknown share is reported with reasons.
- **Timing.** Timestamps are taken as supplied. `video_timeline` was tested on a synthetic container only.
- **Footage.** No footage has been processed. Authorisation for both candidate clips is still not established.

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

## Local service and interface

- **Local only.** The service binds to 127.0.0.1, has no accounts or authentication, and stores uploads, jobs and outputs under the git-ignored `lab/data`. It is not hardened for exposure beyond the local machine.
- **One job at a time.** A single worker serialises analysis, annotation and experiment jobs. Cancellation is checked once per frame, so it takes effect at the next frame.
- **Annotated video.** Overlays are burned in. After a recalibration the old video is served with an explicit stale label until it is re-rendered on demand.
- **Playback proxy.** Browser playback of the original uses an H.264 proxy made with the bundled ffmpeg. Analysis always reads the original upload.
- **Raw inspector.** Per-job indexes are held in memory for pagination, so very long matches need more RAM than the pipeline itself.
- **Frame extraction.** Frames are fetched by seeking; for some codecs seeking is approximate, so the calibration frame may differ from the decoded frame by a few frames.
- **Experiment laboratory.** Compares readers on the saved tracklets of one analysis. It reports agreement, never accuracy, because no ground-truth labels exist for uploaded footage.
- **Browser support.** Built and exercised in a Chromium-based browser only. The layout is designed for desktop widths.
