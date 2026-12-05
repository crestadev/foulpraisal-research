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
