# Object detection · local implementation audit and validation

**Completed, 4 December 2026.** The deployment file `using_models/yolo_detection/best.pt` and `YOLO26/model/weights/best.pt` have identical bytes. The embedded model configuration is `yolo26s.yaml`, scale s, with four output classes in the order ball, goalkeeper, player, referee. The fused model summary on CPU reports 9,466,728 parameters. This identifies the recovered football detector. The older platform description of YOLOv8 cannot identify the model behind an arbitrary historical MOT result.

## Recoverable assets and training

| Archive-relative artifact | Evidence and use |
|---|---|
| `YOLO26/training/football_train.ipynb` | Saved CLI invocation, hardware and epoch output. Initialized from `yolo26s.pt`, 100 epochs, 640-pixel inputs. Notebook reports Ultralytics 8.4.12, torch 2.7.0+cu128 and RTX 5070 Ti Laptop GPU. |
| `YOLO26/training/yolo26s.pt`, `YOLO26/model/yolo26s.pt`, `using_models/yolo_detection/yolo26s.pt` | Identical pretrained files, SHA-256 `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b`. Embedded version 8.3.222, 80 classes, class 0 person. The separate nano weight in training has no established role in this run. |
| Football `best.pt` and `last.pt` | Best hash `31754d7dcf84bdf3ad2717e9756bb2d4545df48daaa2592f18db3737b8c61879`; last hash `68241809a05daba4eac4671d06f7d954dccb5cc2a02bb2b4effb918b5273e569`. The stripped best file records epoch −1 and retains 100 epochs of metrics. Peak logged mAP50–95 is 0.59669 at epoch 68. Optimizer state for an exact training resume is unavailable. |
| `YOLO26/training/football-players-detection-1/` | Local export of Roboflow football-players-detection v1 with images and normalized YOLO boxes. Outer README declares CC BY 4.0 and offline horizontal flips and brightness adjustments (±20%), three variants per training source. Dataset and weights remain private. [Dataset attribution](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) |

Checkpoint settings specify batch 16, seed 0, horizontal flip probability 0.5, HSV gains 0.015/0.7/0.4, translation 0.1, scale 0.5, mosaic probability 1.0 closing for the last ten epochs, and zero mixup. The notebook logs AdamW selected by the automatic optimizer, initial learning rate 0.00125 and momentum 0.9. Its final best-weight GPU validation reports overall mAP50 0.858 and mAP50–95 0.598. The library and checkpoint carry Ultralytics licensing terms. This repository publishes an evaluation driver and aggregate measurements. It does not vendor the model implementation. [Ultralytics license](https://www.ultralytics.com/license)

## Validation experiment

Can the recovered weight reproduce the class-level pattern on the archived validation partition? The replay evaluated all 38 images, containing 905 boxes. A second run reproduced all dataset fingerprints, per-class and overall metrics, and size-recall counts exactly. Historical GPU rounding and the current CPU results differ slightly. Historical training was not repeated. [Machine-readable experiment record](../results/detection-validation-001/aggregate.json)

| Class | Boxes | Precision | Recall | AP50 | AP50–95 |
|---|---:|---:|---:|---:|---:|
| Ball | 35 | .971 | .457 | .496 | .238 |
| Goalkeeper | 27 | .926 | .929 | .975 | .704 |
| Player | 754 | .972 | .972 | .990 | .796 |
| Referee | 89 | .915 | .888 | .964 | .658 |
| Mean across classes | 905 total | .946 | .811 | .856 | .599 |

Precision and recall above use Ultralytics' validation summary operating point. In a separate confidence-0.25 pass with same-class, one-to-one IoU ≥0.50 matching, 16/35 small balls and 254/264 small players matched; all validation balls were below 1,024 original-image square pixels. This size definition concerns box area only. Occlusion and visibility require annotations or video review. The first CPU validation reported 51.14 ms/image model inference, batch 32, separate from decode, tracking and recognition. End-to-end latency remains unmeasured.

### Split integrity

There are 612 train, 38 validation and 13 test images. Training has 204 distinct pre-export stems. Neither identical image hashes nor identical pre-export stems cross a split. All 12 validation filename prefixes also occur in training; all seven test prefixes occur in both other splits. A prefix may identify related imagery, but match identifiers have not been verified. Retain this validation set for recovery, obtain source-video and match groups for a generalization experiment, and split before augmentation. Test labels were inventoried; test performance was not evaluated.

### Detection-to-tracking interface

`YOLO26/config.py` selects the four-class best checkpoint. The application tracker predicts at confidence 0.1, applies downstream player/referee/ball cutoffs (defaults 0.40/0.40/0.12), merges goalkeepers with players and handles the ball separately. Conversely, `scripts/generate_yolo26_soccernet_dets.py` defaults to the **80-class** model, confidence 0.25, size 960, class 0 person. Substituting the football weights without changing that class filter would retain balls. The generator writes MOT boxes and confidences with no class identity. Neither a model filename nor a generation script establishes the origin of an existing `det.txt`.

Freeze the checkpoint, class map, frame IDs and detection digest for each tracker comparison. Measure detection recall and output-track recall on the same sequences, then inspect missed detections, identity switches and crop quality by incident. A given-box association run cannot supply an end-to-end detector score.

### Reproduction

In the reference Python 3.12 CPU environment, install Ultralytics 8.4.12 alongside torch 2.7.0 and torchvision 0.22.0. Run from the research repository with a fresh output directory. The driver hashes both pixels-as-files and annotation bytes per split and copies the validation input into private temporary storage for Ultralytics' label caches. Use trusted checkpoint files matching the pinned digest.

```sh
python scripts/replay_detection.py /private/ai runs/detection-validation-repeat
python -m unittest discover -s tests -p test_detection_replay.py
```
