# What the recovered football tracking experiments measured

All 733,002 supplied detections in the 57 training sequences match the annotated frame, left, top, width and height exactly, counting coincident boxes separately. Every detection has identity −1 and confidence 1. The available data therefore support a controlled association experiment. SoccerNet also defines a separate task in which the tracker must find objects in raw video. [Geometry and split audit](../results/tracking-audit-001/audit.json) · [Per-sequence fingerprints](../results/tracking-audit-001/sequence-audit.csv) · [Official tracking protocol](https://www.soccer-net.org/tasks/tracking)

## Source and recovered assets

The original development files are the implementation evidence. The upstream links identify the archived revision. The two licensed upstream tracking and evaluation libraries remain separate dependencies. [Application snapshot](https://github.com/crestadev/Foulpraisal/tree/add04ea2852cb462e064c3cb51e3edb79fde5ca7/ai) · [ByteTrack](https://github.com/FoundationVision/ByteTrack) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)

| Asset | What it establishes |
|---|---|
| `scripts/run_bytetrack_hsv.py`, `run_bytetrack_deepreid.py` and `soccernet_utils.py` | The runners default to `det/det.txt` under the training split. Environment overrides and a separate YOLO exporter can change that file. They read images for appearance and output MOT-format tracks. Missing images can yield motion-only updates. Empty inputs can skip a sequence. |
| `ByteTrack/yolox/tracker` | The main changes relative to the pinned upstream tracker are in `byte_tracker.py`, with accompanying changes in `matching.py` and removal of shared defaults in `basetrack.py`. The Kalman implementation matches that upstream copy. The local code adds per-track appearance, confidence-scaled fusion and gating, and changes the track birth cutoff from `track_thresh + 0.1` to `track_thresh`. |
| `scripts/extract_reid_crops.py`, `finetune_osnet.py`, `deep_reid_extractor.py` | These describe crop generation, metric learning, loading and inference. The recovered `osnet_x0_25_soccernet.pth` has SHA-256 `9a5a69b76f6164ed1b5fb87553b6899e88f617b3c6d4c1a3c7a3e9c2e9b1ec09`, epoch 30, a 1,103 × 512 classifier and stored rank-1 of 0.8707483. The rank-1 value is checkpoint metadata. |
| `outputs/soccernet_results` and `outputs/w55_45_ft_log.txt` | The production JSON and Markdown contain aggregate sweeps. One detailed JSON has additive counts for fine-tuned 50:50. One log explicitly records `det/det.txt`, a loaded fine-tuned OSNet x0.25 on CUDA, 57/57 sequences and elapsed time for 55:45. The separate application log contains detector inference. It cannot establish detector use for the tracking sweep. |
| Official training release, revision `3777f456d908570e10b19e7354744640e77c351e` | Recovered annotations, anonymous detections and sequence/game metadata support the geometry audit and fresh motion control. Historical frame predictions, per-run detection hashes, image roster, embedding cache, generic initializer bytes and complete training logs were unavailable. The local tracking data comprise metadata and boxes. [Dataset](https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023) |

### Association and postprocessing

The first stage predicts active and lost tracks with a Kalman filter and uses linear assignment. With score fusion enabled, the spatial cost is `1 − IoU × score`. Where both sides have usable features, the appearance cost is cosine distance divided by two and clipped to [0, 1]. The effective appearance weight is `w_app × clip((score − 0.3) / 0.4, 0, 1)`. Its complement weights the spatial cost. The supplied `w_iou` is stored but this expression determines the contribution. A pair above the appearance gate gets cost 1.5. A pair with missing features keeps its spatial cost. The feature history uses a normalized exponential moving average with coefficient 0.90. [Local tracker](https://github.com/crestadev/Foulpraisal/blob/add04ea2852cb462e064c3cb51e3edb79fde5ca7/ai/ByteTrack/yolox/tracker/byte_tracker.py)

The shared settings use detection threshold 0.05, first-stage match cutoff 1.0 and buffer 180, giving 150 lost frames at 25 fps. DeepReID uses appearance gate 0.50. Stage two uses IoU with cutoff 0.5 and unconfirmed tracks use cutoff 0.7. Under these settings the low-score interval above 0.1 and below 0.05 is empty. Unit input confidence also puts every detection at its full nominal appearance weight. Detector-confidence adaptation cannot be evaluated on these boxes.

The HSV baseline extracts a 32-bin hue histogram and specifies nominal appearance weight 1.0 and gate 0.50. A separate HSV gate sweep uses 70:30 spatial-to-appearance weights. The learned extractor resizes RGB crops to 256 × 128, applies ImageNet normalization and emits L2-normalized 512-dimensional features. It can automatically discover the fine-tuned weights when no path is supplied, drops classifier keys, loads non-strictly and can fall back to an untrained CNN if construction fails. A tracker name alone cannot identify the backbone that actually ran. [HSV runner](https://github.com/crestadev/Foulpraisal/blob/add04ea2852cb462e064c3cb51e3edb79fde5ca7/ai/scripts/run_bytetrack_hsv.py) · [Extractor](https://github.com/crestadev/Foulpraisal/blob/add04ea2852cb462e064c3cb51e3edb79fde5ca7/ai/scripts/deep_reid_extractor.py)

Postprocessing first links nearby tracklets using extrapolated box overlap and velocity compatibility, then interpolates short gaps. Batch defaults allow five-frame interpolation, a 15-frame merge gap and merge IoU 0.50. Standalone defaults are 10, 20 and 0.45. The summaries do not identify every run's invocation. These operations can change both identities and predicted box counts. [Postprocessor](https://github.com/crestadev/Foulpraisal/blob/add04ea2852cb462e064c3cb51e3edb79fde5ca7/ai/scripts/postprocess_tracks.py)

### Re-identification and leakage

The crop extractor takes marked ground-truth boxes, samples up to 30 positions per sequence-scoped identity before height filtering, and requires height ≥50 pixels and at least two usable crops. Its seed-42 defaults split sorted sequences into 47 fit and ten validation sequences. For each validation identity, it shuffles crops into query and gallery subsets of the same track. The loader adds 1,000 to gallery camera labels. That convention permits same-sequence retrieval and provides no evidence of cross-camera identification.

The fitting script specifies ImageNet-initialized OSNet x0.25, identity-balanced batches of 32 with four samples per identity, random flip and crop, equal-weight triplet and label-smoothed classification losses, and triplet margin 0.3. Defaults use Adam, classifier learning rate 0.0003, backbone multiplier 0.1, weight decay 0.0005, a tenfold drop at epoch 15, and 30 epochs. Source defaults and the recovered epoch support reconstruction of the recipe. They cannot certify all historical hyperparameters. [Fitting script](https://github.com/crestadev/Foulpraisal/blob/add04ea2852cb462e064c3cb51e3edb79fde5ca7/ai/scripts/finetune_osnet.py)

All three game IDs (4, 6 and 9) occur on both sides of the default ReID split. A 57-sequence tracking score includes all 47 default fitting sequences. The sweep also compares weights on this same training release. The recovered evidence does not establish independent matches, physical players or a development-only selection of weights. The crop construction, integration, postprocessing and audit are engineering contributions. OSNet, triplet learning, Kalman prediction and ByteTrack association originate in prior work. [Split membership](../results/tracking-audit-001/sequence-audit.csv) · [Literature review](literature-matrix.md)

## Historical results and comparability

| Recovered configuration | HOTA (%) | IDF1 (%) | MOTA (%) | ID switches |
|---|---:|---:|---:|---:|
| HSV baseline | 21.242 | 22.118 | 0.13356 | 52,701 |
| Pretrained, 60:40 | 73.990 | 81.132 | 95.408 | 1,840 |
| Fine-tuned, 60:40 | 75.989 | 83.649 | 95.492 | 1,627 |
| Fine-tuned, 50:50 | 76.382 | 84.133 | 95.498 | 1,555 |
| Fine-tuned, 50:50, postprocessed | 76.352 | 84.112 | 95.430 | 1,526 |

TrackEval's summary formatter displays percentage metrics on a 0–100 scale. The recorded HSV MOTA is 0.13356%, equivalent to 0.0013356 as a fraction. Its false-positive and false-negative counts are missing. For raw fine-tuned 50:50, the counts yield MOTA 95.497829% and IDF1 84.133347% with 733,002 ground-truth boxes. Matching this denominator establishes consistency with the current training release. It cannot establish historical per-frame input identity. [Arithmetic check and source digests](../results/tracking-audit-001/audit.json)

At 60:40, the fine-tuned entry records 213 fewer switches and 2.517 percentage points higher IDF1 than the pretrained entry. Postprocessing the 50:50 entry removes 29 switches while HOTA, IDF1 and MOTA all decrease. There are five pretrained and seven fine-tuned weight pairs with raw and postprocessed summaries. Only the fine-tuned 55:45 point has an attributable 57-sequence runtime (31 min 58.48 s). A computational cost curve and an independent optimal weight remain open. [Full sweep](../results/tracking-audit-001/historical-sweep.csv) · [Sweep and timing figure](../results/tracking-audit-001/historical-sweep.png)

Original runners iterate between the first and last detection frame. The evaluation wrapper can infer a shorter sequence map from the predictions present, and can read an existing summary after a subprocess failure. The available evaluator uses the MOT adapter, one class label, `DO_PREPROC=False` and combined-sequence aggregation. The complete historical input digests, frame coverage, class policy, evaluator version and predictions for each condition are missing. We cannot attribute the HSV-to-DeepReID difference to learned appearance, or pool the totals with a new run.

## Controlled studies

1. **Association.** Freeze the sequence, image, detection and annotation digests and expected frame counts. Start with upstream ByteTrack and a motion-only run of the local tracker to separate tracker changes from appearance. Compare HSV, explicitly initialized pretrained OSNet, fine-tuned OSNet and fine-tuned plus postprocessing. Cache embeddings per box, assert complete feature coverage, and fail if loading falls back. At matched weights vary appearance, gate, score scaling and postprocessing one factor at a time. Select on development games and evaluate once on disjoint games.
2. **Retrieval.** Split by match before extracting crops, preserve identity linkage where supported, and report query/gallery physical-camera and temporal separation. Compare pretrained and frozen fine-tuned embeddings with rank-1/rank-5 and retrieval mAP, identity counts and coverage. Analyze within-track retrieval separately. Match-level generalization requires a cohort outside the recovered checkpoint's training exposure.
3. **End-to-end tracking.** Generate independent detections with an explicit model, class map, confidence cutoff, frames and preprocessing. Keep the same detections across association methods. Report HOTA, DetA, AssA, IDF1, MOTA/MOTP, switches, fragmentation, mostly tracked/lost, precision and recall per sequence and combined. Time decoding, detection, embedding extraction, association and postprocessing separately on the same hardware. Use matched sequences and match-level uncertainty when sufficient independent games exist.
4. **Error review.** Start from timestamped switches and fragments. Assign occlusion, similar kit, overlap, camera motion, entry/exit, reappearance or small-target categories only after footage or visibility annotations support the label. Track class and team where available. Existing metrics alone cannot establish a visual cause.

### Reproduce the evidence audit

Use the read-only development archive and the private extracted training annotations from the pinned release. Use a new output directory. The separately measured motion-only control has its own [experiment record](../experiments/motion-control-002.md).

```sh
python scripts/audit_tracking.py /private/ai /private/tracking/train runs/tracking-audit-repeat
python -m unittest discover -s tests -p test_tracking_audit.py
```
