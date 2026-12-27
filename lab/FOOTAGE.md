# Footage provenance and permissions

This record is for the local research demonstration. It is separate from technical testing, which uses synthetic input only. No footage, frame, annotated video or per-frame output derived from footage is committed or published. The ignore rules and `tests/test_repository_safety.py` enforce that.

A clip is processed only after its row below states a source and a permission. An empty field means not established.

| Clip | SHA-256 | Resolution, duration | Source | Permission to process locally | Permission to publish |
|---|---|---|---|---|---|
| [Amateurfußball Torschuss von oben](https://commons.wikimedia.org/wiki/File:Amateurfu%C3%9Fball_Torschuss_von_oben.webm) | `42e9d2a0468a7fc08622eccabea2bd640324f9550d1909f99ead0e49a1bfeac0` | 3840×2160, about 32 s | Maximilian Schönherr, 5 February 2022, Wikimedia Commons | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | No media published here. Attribution and share-alike terms apply to adaptations. |
| [Utrecht v Ajax Dec 2018](https://commons.wikimedia.org/wiki/File:Utrecht_v_Ajax_Dec_2018.webm) | `e0f2e7af9add326f07b28c6bb880de44c1c89e2c24d0b8d8e06aa4857219bd35` | 426×240 preview, 300 s | FCUFAN, 23 December 2018 | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | No media published |
| [Ajax v Utrecht Dec 2024](https://commons.wikimedia.org/wiki/File:Ajax_v_Utrecht_Dec_2024_edited.webm) | `b3171272f30cab1bfe3f08b800e77cfd14fbdfe4f06aed5c004008a47ddecede` | 1024×432 crop, 14 s | FCUFAN, 4 December 2024, via Wikimedia Commons | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | Only aggregate checks reported here |
| [Inter v Ajax, U19](https://commons.wikimedia.org/wiki/File:Next_Generation._U19._Inter_vs_Ajax._Ajax_goal..webm) | `e446b7d911638e6d8a2c69ad4a6a64c154fe291ba1d8fb3053d5fa00aac4a58b` | 1280×720, about 16 s | [zilupe](https://www.flickr.com/photos/zilupe/), Wikimedia Commons via Flickr | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | No media published |
| `08fd33_4.mp4` | `077985a55b61fe2ca413221c082711655b7ba736a3bbd8ff97b4dfc0e5b03c57` | 1920×1080, 30 s | not established | not established | no |
| `100_1.mp4` | `51f0c7a1d088ec76072e7cf640c3e7918439f522df3da0d09c2f26e4d5e18aea` | 1280×720, 74.2 s | not established | not established | no |

The two original MP4 files sit in the original application's media folder, which is read only for this project. The four Wikimedia Commons sources were screened for visible pitch markings and uninterrupted play. Only Ajax v Utrecht in December 2024 went through the Lab.

The original application's media folder also holds a survey export with names and email addresses. It is not used and must never be copied into this repository.

## Ajax v Utrecht movement check

This diagnostic used the unchanged pipeline at `6ec84ac`. The input was a continuous wide view through a net from FCUFAN's recording. Selection preceded inference. A provisional 20-second window was discarded because it included edits.

To reproduce the input, use the Commons 1080p VP9 transcode. Take 420 consecutive frames at 30 fps starting at 746.500 s (12:26.500 to 12:40.500, end excluded). Crop to 1024×432 with top left at (432, 132), omit audio and encode as H.264 using libx264, CRF 15, veryfast, yuv420p. The table identifies the local encode. Encoder changes can change its hash.

Run YOLO26 with OSNet and ByteTrack, the default confidence settings and both jersey options off. Assume a 105 m by 68 m pitch, with the visible goal at x = 105 and the near touchline at y = 68. Mark ten points on zero-based frame 190. Use the halfway line at the near touchline and at both centre circle intersections, both front corners of each box, both near box intersections with the goal line and the near penalty arc intersection. Refine pitch and feet, correct camera drift, then refine the far touchline. The three copies reused identical raw tracking data. Manual landmark placement can change the measurements.

| Check | Observed in this clip |
|---|---|
| Tracking | 37 player-labelled tracks, 23 with enough measured time. Six ID changes on 8,458 isolated consecutive links. Five crossed the player and official categories. The other involved overlapping players who retained their IDs after separating. |
| Camera | 420 usable frames. Ten calibration inliers covered 29.6% of the pitch. Median leave-one-out discrepancy was 0.14 m. Drift correction applied to 354 frames. No far-touchline adjustment had enough support. |
| Movement | Speed on 7,016 of 9,109 observations and distance on 7,931. No boot edges were accepted. The Lab used box bottoms. |
| Interpretation | A track labelled as a player followed the official. Its 4.02 m are included in the raw 266.38 m over 263.15 measured player-seconds. The pooled speed was 3.64 km/h and the peak was 22.45 km/h. |

Small player boxes (median height 25.5 px), intermittent detections and changes in role labels limit the interpretation. Counts are based on the saved assignments. There are no independent identity or movement labels. The next check should follow officials through role changes and players through overlaps, keeping all original flags visible. No match-level accuracy claim follows from this short view.

### Referee follow-up on the same segment

The retained run above provided the development case for `lab-2.11`. Both runs used the same source, full-frame detections, camera registration, calibration and movement settings with jersey recognition off. The comparison below uses saved outputs without altering the earlier run.

| Diagnostic | Retained | Updated |
|---|---:|---:|
| People observed across all frames, including officials | 9,349 | 9,377 |
| Gaps followed by the same ID returning | 62 | 43 |
| ID changes on the 8,458 adjacent links available in both runs | 6 | 1 |
| Of those, changes between player and official roles | 5 | 0 |
| Player-labelled tracks with sufficient measured time | 23 of 37 | 22 of 31 |
| Player observations with speed | 7,016 of 9,109 | 6,993 of 8,798 |
| Player observations with distance | 7,931 of 9,109 | 7,835 of 8,798 |
| Measured player-seconds | 263.15 | 260.05 |
| Observed distance | 266.38 m | 262.41 m |
| Pooled speed / peak speed | 3.64 / 22.45 km/h | 3.63 / 22.45 km/h |

The central referee retained one ID over 408 observed frames. The five earlier role changes kept matched observations on both sides. The remaining flag involves two overlapping players. Their earlier IDs reappear after separation. For the assistant referee, the additional role check corrected two fragments while retaining five distinct IDs across gaps. Comparing the runs immediately before and after that check showed identical raw tracking rows.

The updated player table excludes the official previously credited with 4.02 m. Other tracking changes also affect the total. The smaller denominator increases coverage percentages even though fewer observations have player measurements. This is a development check on footage used to diagnose the problem. Validation needs other matches with labelled officials, players and occlusions.

## Historical diagnostics of the two MP4 files

Status on 6 December 2026. Two clips were run locally by the repository owner to diagnose the camera and calibration code: a 74 s clip at 1280×720 and a short clip at 1920×1080. Neither has an established source or permission to process, so the rows above are unchanged and nothing derived from the clips is published. The runs found problems (camera tracking lost during a fast pan, calibration covering a small part of the pitch) that are described in [LIMITATIONS.md](LIMITATIONS.md). They are not an accuracy evaluation, and no figure from them appears in this repository.

Before any footage result is published, a row above must state the source and the permission. The smoke test then is: upload the clip with the authorisation confirmation, run YOLO26, ByteTrack and the fine-tuned OSNet, calibrate each camera shot, then check annotated playback, trajectories, heatmaps, movement coverage and the ball-control estimate, and compare the jersey readers on the same tracklets. Record processing time, peak memory, measurement coverage and every observed failure.
