# Resume the jersey investigation on this workstation

**Completed, 5 December 2026.** Capture finished with all 396 tracks and 164,363 crops. The diagnostic analysis, visual summary, label-exposure readback and figures are published. The aggregate outputs now exist, so the analysis commands below will refuse to overwrite them. Start further work from the report and its recommended methodology. [Diagnostic report](results.md) · [Aggregate results](../../results/jersey-game8-diagnosis-001/diagnostics.json)

The recovery checkpoint is `e3882ba`. The completed independent study, its registered criteria and its results are preserved at `9e2a982` and the remote branch `checkpoint/jersey-independent-001`. It found a large five-frame speedup but failed the accuracy non-inferiority and coverage gates. The new study uses only reserved game 8. Games 7 and 11 remain sealed. [Independent results](../jersey-independent-001/results.md) · [Development design](design.md)

**Handoff checkpoint, 5 December 2026.** The game 8 source roster is verified. It contains 19 sequences, 396 player/goalkeeper tracks (321 known and 75 unreadable) and 164,363 crops. A blinded reviewer inspected 100 sampled crops from 20 tracks and saved the observations before matching them to labels or model predictions. Full 100-class inference was running at handoff. Count completed SQLite transactions to determine its current progress. The number, calibration, threshold and quality analyses can run from the completed cache. Later results, if published, take precedence over this checkpoint status.

On the same Windows machine, open `E:\development\ai\foulpraisal-research`. Check `git status -sb` and `git log -5 --oneline --decorate` before changing branches. The source-and-analysis branch is `research/jersey-game8-diagnosis`. Public commits contain code and aggregates. The existing model, authorized archive, source index, complete probability evidence, reviewed pixels and individual observations live on this workstation. Changing accounts on the same machine can preserve this workspace. A GitHub clone alone cannot restore those inputs.

Inspect `runs/jersey-game8-diagnosis-001/scores.sqlite` read-only with `SELECT COUNT(*), SUM(n) FROM scores`. When capture is still active, let that process finish. If interrupted, rerun the same command below in the existing project Python environment. Each completed track is a transaction. The capture verifies the roster, checkpoint and cache configuration and skips finished tracks. Preserve the existing `visual/observations.json` and the private study directories.

```powershell
python scripts/capture_jersey_game8.py runs/jersey-investigation-data/test.zip ../using_models/jersey/jersey_efficientnet_b0.pth runs/jersey-investigation-data/tracking/test runs/jersey-investigation-data/test-index.sqlite runs/jersey-independent-cohort-001/metadata-hashes.json runs/jersey-game8-diagnosis-001
python scripts/analyze_jersey_game8.py runs/jersey-game8-diagnosis-001 results/jersey-game8-diagnosis-001
python scripts/review_jersey_game8.py summarize runs/jersey-game8-diagnosis-001/roster.json runs/jersey-game8-diagnosis-001/visual runs/jersey-game8-diagnosis-001/track-diagnostics.json results/jersey-game8-diagnosis-001/visual-review.json
python -m unittest discover -s tests -p test_jersey_game8.py -v
```

Use the project environment with the pinned packages. On the original workstation the package directories are `.venv/replay`, `.venv/analysis`, `.venv/vars`, `.venv/vars-runtime`, `.venv/detection` and `.venv/motion`. The diagnostic scorer refuses incomplete coverage and creates new result files. If aggregate outputs already exist, inspect them before invoking any command that creates them. Use the five blocked clip folds for development estimates. The milestone after diagnosis is to freeze a challenger and test it on newly authorized match-disjoint material. [Research roadmap](../../ROADMAP.md)
