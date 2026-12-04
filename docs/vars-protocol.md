# Paired VARS validation protocol

**Status on 4 December 2026.** The official architecture and checkpoint passed a CPU smoke test from two generated MP4 files through the official decoder, transform, multi-view fusion and probability calculation. The authorized validation videos and annotations were unavailable locally. The host returned HTTP 401 for the validation archive. Real-incident VARS scores, paired coverage and comparative findings are pending.

## Provenance

Use SoccerNet revision `502fb44a76c254e332394f095d54abc830131a44`. The implementation imports the upstream model and video loader from a separate checkout. The recovered `14_model.pth.tar` (424,703,526 bytes) matched the SHA-256 of the complete file streamed from the authors' linked Google Drive on the audit date. Both digests were `deee5d350d899897545e229aeeadbc893a441bf4b5fc91420d2be69a20e09b32`. Strict checkpoint loading succeeded. The entry point skips the redundant backbone initializer download because the checkpoint supplies the full state. Record the GPL-3.0 upstream license and retain the authors' notices in the checkout. [SoccerNet implementation and pretrained-weight instructions](https://github.com/SoccerNet/sn-mvfoul/tree/502fb44a76c254e332394f095d54abc830131a44) · [Author checkpoint](https://drive.google.com/file/d/19UnRAtGYFVWhwBfuX6GtWi2HWIpK6Ce1/view)

## Frozen evaluation choices

- Read exactly the 411 incident IDs, view counts and binary labels in the accepted replay CSV. Verify its byte digest and exact ID-set equality against the validation annotations. Recheck the manifest policy against raw `Offence` values, with `No offence` mapped to 0 and `Offence` or `Between` mapped to 1. Flag other values or any disagreement as errors.
- Use all 2–4 real views in clip-number order with batch size one. Load the official MViT-v2-S attention model in evaluation mode. Use its validation frame window [63, 87), 17 fps sampling rule at a 25 fps source, and Torchvision's Kinetics-400 V1 transform. The selected source-frame indices for a full clip are 63, 65, 66, 68, 69, 71, 72, 74, 75, 77, 78, 80, 81, 83, 84 and 86. The official decoder's unlabeled return branch lets us supply the accepted binary incident list while preserving video processing. This binary protocol extends eligibility beyond the original four-class benchmark's ambiguity filters.
- Sum the softmax probabilities of the three offence/severity classes (no card, yellow, red). Their complement is the no-offence class. Fix the foul threshold at 0.5 for both models, with equality classified as foul.
- Preserve one output row per incident, including decode failures and reasons. Verify all 411 scores exist, labels agree, probabilities are finite and in range, and decisions match the fixed threshold. Join on incident ID. Refuse a full-cohort comparison on incomplete or duplicated coverage. The historical VARS probability arrays lack these keys.
- On success, report each model's confusion matrix, balanced accuracy, macro F1, ROC-AUC, per-class metrics, positive average precision for each class, V7c-minus-VARS differences and counts uniquely correct for each model. These describe paired **validation** performance with the available labels.

## Run

Use a private Python 3.12 environment. The smoke test used CPU torch 2.7.0, torchvision 0.22.0, PyAV 16.0.1, NumPy 2.3.5, imageio 2.37.0 and matplotlib 3.10.8. The latter two are imported by the upstream module. Clone the upstream checkout outside the research repository.

```sh
git clone https://github.com/SoccerNet/sn-mvfoul.git /path/to/sn-mvfoul
git -C /path/to/sn-mvfoul checkout 502fb44a76c254e332394f095d54abc830131a44
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install av==16.0.1 numpy==2.3.5 imageio==2.37.0 matplotlib==3.10.8
python scripts/evaluate_vars.py --upstream /path/to/sn-mvfoul --weights /private/14_model.pth.tar --smoke
python -m unittest discover -s tests -p test_vars_pairing.py
```

Once authorized footage is available, point `--valid` to the directory containing `annotations.json` and `action_N/clip_V.mp4`. Supply the actual release identifier and a new private output directory. The program records raw video and annotation hashes, reference hashes, package versions, hardware context and scoring errors. The paired CSV and comparison JSON are written after the complete incident-level join succeeds. [SoccerNet access instructions](https://www.soccer-net.org/data)

```sh
python scripts/evaluate_vars.py --upstream /path/to/sn-mvfoul --weights /private/14_model.pth.tar --valid /private/mvfouls/valid --release RELEASE_ID --reference runs/validation-replay-001/incidents.csv --output runs/vars-paired-001
```
