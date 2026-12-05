# Footage provenance and permissions

This record is for the local research demonstration. It is separate from technical testing, which uses synthetic input only. No footage, frame, annotated video or per-frame output derived from footage is committed or published. The ignore rules and `tests/test_repository_safety.py` enforce that.

A clip is processed only after its row below states a source and a permission. An empty field means not established.

| Clip | SHA-256 | Resolution, duration | Source | Permission to process locally | Permission to publish |
|---|---|---|---|---|---|
| `08fd33_4.mp4` | `077985a55b61fe2ca413221c082711655b7ba736a3bbd8ff97b4dfc0e5b03c57` | 1920×1080, 30 s | not established | not established | no |
| `100_1.mp4` | `51f0c7a1d088ec76072e7cf640c3e7918439f522df3da0d09c2f26e4d5e18aea` | 1280×720, 74.2 s | not established | not established | no |

Both files sit in the original application's media folder, which is read only for this project. The 30-second clip is the intended first uncalibrated baseline once its row is completed.

The original application's media folder also holds a survey export with names and email addresses. It is not used and must never be copied into this repository.

## Real-footage smoke test: blocked

Status on 5 December 2026: **not run**. Neither clip has an established source or permission to process, and no authorisation was supplied for this verification, so no real footage was processed and no result was substituted.

When a row above is completed, the smoke test is: upload the clip with the authorisation confirmation, run YOLO26, ByteTrack and the fine-tuned OSNet, calibrate each camera segment manually, then check annotated playback, trajectories, heatmaps, movement coverage and the ball-control estimate, and compare the jersey readers on the same tracklets. Record processing time, peak memory, measurement coverage and every observed failure. It is a demonstration smoke test and not an accuracy benchmark.
