# Footage provenance and permissions

This record is for the local research demonstration. It is separate from technical testing, which uses synthetic input only. No footage, frame, annotated video or per-frame output derived from footage is committed or published. The ignore rules and `tests/test_repository_safety.py` enforce that.

A clip is processed only after its row below states a source and a permission. An empty field means not established.

| Clip | SHA-256 | Resolution, duration | Source | Permission to process locally | Permission to publish |
|---|---|---|---|---|---|
| `08fd33_4.mp4` | `077985a55b61fe2ca413221c082711655b7ba736a3bbd8ff97b4dfc0e5b03c57` | 1920×1080, 30 s | not established | not established | no |
| `100_1.mp4` | `51f0c7a1d088ec76072e7cf640c3e7918439f522df3da0d09c2f26e4d5e18aea` | 1280×720, 74.2 s | not established | not established | no |

Both files sit in the original application's media folder, which is read only for this project. The 30-second clip is the intended first uncalibrated baseline once its row is completed.

The original application's media folder also holds a survey export with names and email addresses. It is not used and must never be copied into this repository.

## Real-footage use: diagnostic only, permission not established

Status on 6 December 2026. Two clips were run locally by the repository owner to diagnose the camera and calibration code: a 74 s clip at 1280×720 and a short clip at 1920×1080. Neither has an established source or permission to process, so the rows above are unchanged and nothing derived from the clips is published. The runs found problems (camera tracking lost during a fast pan, calibration covering a small part of the pitch) that are described in [LIMITATIONS.md](LIMITATIONS.md). They are not an accuracy evaluation, and no figure from them appears in this repository.

Before any footage result is published, a row above must state the source and the permission. The smoke test then is: upload the clip with the authorisation confirmation, run YOLO26, ByteTrack and the fine-tuned OSNet, calibrate each camera shot, then check annotated playback, trajectories, heatmaps, movement coverage and the ball-control estimate, and compare the jersey readers on the same tracklets. Record processing time, peak memory, measurement coverage and every observed failure.
