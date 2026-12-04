# ByteTrack motion-only control on supplied SoccerNet boxes

**Completed on 4 December 2026.** Upstream ByteTrack scored 72.667% HOTA, 62.245% AssA and 78.905% IDF1 on 57 training sequences. The tracker received only anonymous boxes with unit confidence. Geometry matched the ground truth on all 733,002 inputs. This run establishes an association baseline for the recovered cohort. It uses neither pixels nor a learned detector. [Aggregate and software record](../results/motion-control-002/summary.json) · [Per-sequence metrics](../results/motion-control-002/per-sequence.csv) · [Input audit](../docs/tracking-reid-audit.md)

| Combined TrackEval measure | Result |
|---|---:|
| Sequences / frames | 57 / 42,750 |
| Input boxes / emitted boxes | 733,002 / 730,768 |
| HOTA / DetA / AssA | 72.667% / 84.964% / 62.245% |
| IDF1 / MOTA / MOTP | 78.905% / 95.781% / 88.995% |
| CLEAR precision / recall | 98.180% / 97.881% |
| HOTA detection precision / recall | 89.718% / 89.445% |
| Identity switches / fragmentations | 2,100 / 4,475 |
| Mostly tracked / partially tracked / mostly lost | 1,393 / 33 / 1 |
| CLEAR true positives / false positives / false negatives | 717,471 / 13,297 / 15,531 |

The source detection and GT digests match the audit for every sequence. Identity columns never enter the tracker. The control visits all declared frames, resets track IDs between sequences and does no class filtering or postprocessing. One supplied zero-width, positive-height box in SNMOT-065 was retained. The first private attempt stopped at that box. Only the complete second run was evaluated. The recovered TrackEval adapter uses the `pedestrian` label for all nonzero-marked targets in this protocol. HOTA components average over localization thresholds. The published combined metrics come from TrackEval's sequence aggregation.

### Runtime and implementation

The 42,750 tracker updates took 36.30 s on the recorded CPU with one BLAS thread, or 0.849 ms/frame and 1,178 frames/s. Input handling, writing predictions and tracker initialization bring generation time to 40.48 s. These timings exclude video decoding, detection, feature extraction and metric evaluation. The historical fine-tuned CUDA run timed a different pipeline.

The driver uses ByteTrack revision `d1bf0191adff59bc8fcfeaa0b33d3d1642552a99`, LAPJV from `lap==0.5.12`, the upstream Kalman filter, the legacy NumPy float alias and a NumPy implementation of the pixel-inclusive overlap convention. The overlap implementation was checked on boundary cases. Binary equivalence with a particular historical Cython build is unverified. The tracker uses threshold 0.05, match cutoff 1.0 and a 180-frame nominal buffer scaled by frame rate. The evaluator's Python source digests and dependency versions are in the aggregate. [Upstream ByteTrack](https://github.com/FoundationVision/ByteTrack/tree/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99) · [Research driver](../scripts/replay_motion_tracking.py)

### Reproduction

Use the 57-sequence annotated training directory specified in the input audit, the archived `ai/TrackEval` and a clean checkout of the pinned upstream tracker. In the CPU replay environment install `lap==0.5.12`, `scipy==1.18.1` and `threadpoolctl==3.8.0`. Supply new output paths. Scoring can be repeated on the privately saved predictions without running association again.

```sh
python scripts/replay_motion_tracking.py track /private/tracking/train runs/motion-repeat /private/ByteTrack
python scripts/replay_motion_tracking.py evaluate /private/tracking/train runs/motion-repeat /private/ai/TrackEval results/motion-repeat
python -m unittest discover -s tests -p test_motion_control.py
```

Comparing this score with a historical appearance summary cannot establish the effect of appearance. The next tracking comparison needs identical hashed pixels and boxes for all arms, verified backbone loading, a local motion-only ablation and independent evaluation matches.
