# Independent full-match foul spotting

**Implementation complete. Independent results pending.** No authorised set of continuous, held-out matches with complete blinded labels was available for this release. The [411-incident replay](../experiments/validation-analysis-001.md) starts with selected plays. It cannot quantify missed incidents or false alerts per hour of a broadcast.

The [full-match-001 protocol](protocols/full-match-001.json) asks how often the frozen single-view [Phase 4 scanner](https://github.com/crestadev/foulpraisal-research/commit/e0e50799868d3e2efd7e92282d8200195f751956) spots a referee-awarded foul and how much extra footage a reviewer must inspect. The unit of independence is a match. The unit of scoring is an event. The outputs support research on spotting, without deciding whether the referee was correct.

## Before looking at predictions

1. **Define the cohort.** Record competitions, dates, inclusion rules, sampling frame, intended match count and stopping rule in a separate dated study record. Select complete matches without regard to foul count or expected difficulty. Include fully reviewed zero-foul games. For a scientific estimate, plan for a useful interval width using external pilot information about variation between matches. A single match is a workflow check. No sample size or success criterion was inferred from the generated tests.
2. **Check independence.** Assign a stable fixture ID across cameras and encodings. Reconcile it with all training, validation, testing, calibration, development and previously inspected matches. Keep earlier match IDs and source hashes in the private exclusion lists. The recovered V7c manifests have action and clip identifiers without reliable match IDs. A custodian must establish separation, for example by documenting that the fixtures took place after the scanner was frozen. If overlap is unresolved, leave the confirmation false and stop. Empty lists alone cannot establish independence.
3. **Document rights.** Retain the source and local processing permission for each recording. Keep the evidence and any identifying information outside Git. Use opaque record codes in the manifest. Permission to process footage does not establish permission to publish footage, labels or predictions. Follow the [footage record](FOOTAGE.md).
4. **Annotate without model access.** Two independent reviewers watch both entire halves, including negative passages, with no scores, suggestions or candidate lists. Reconcile disagreements in event identity and timing against the recording and available official match records. A third reviewer adjudicates unresolved events. Keep the original versions, disputes and final decision log. Do not mark a match complete if its event timeline cannot be reconciled.
5. **Freeze the inputs.** Preserve the signed split audit, full inclusion and exclusion log, final event file and protocol digest outside the Lab. Upload the original recording directly in **Independent evaluation**. Running interactive foul scoring first disqualifies that recording. The worker creates a separate local job and records a canonical cohort digest before scanning.

## Annotation conventions

- Use one continuous recording per match with two regulation halves, each at least 2,700 seconds including stoppage time. Mark each half from kick-off inclusive to the end whistle exclusive. Use elapsed seconds from the first decoded video frame. A stadium clock can reset or omit stoppages.
- Mark the first live infringement in each referee-awarded foul, penalty or explicitly signalled advantage. Count one event for the same offence even if the referee awards a card, consults VAR or changes the sanction. Use the final decision. Exclude rescinded offences, offside alone, technical stoppages, dissent alone, extra time and shootouts.
- Never label an additional replay of the same infringement. Unmatched alerts during in-half replays, cuts, celebrations and stoppages count as false positives. Alerts centred before, between or after regulation halves are counted separately and excluded from the primary denominators.
- The entire file is scanned before selecting in-half alerts. Peaks just outside play can affect nearby peak suppression. No alert or reference can match across a half boundary. No intervals within a half can be removed after scoring.

## Run in the Lab

Start the [Lab](README.md#start) with the [verified V7c files](README.md#foul-recognition). Choose **Foul recognition → Independent evaluation**. Upload each authorised recording here or select unused library entries. Choose **Download private template**. It supplies video IDs and hashes, leaves annotations unset and sets confirmations to false.

Complete the JSON locally and retain it under an ignored path such as `lab/data/private/`. Use short codes starting with a letter or digit and containing only letters, digits, dots, hyphens or underscores. The maximum length is 80 characters. Do not put names, tokens or paths in the file.

| Field | Meaning |
|---|---|
| `protocol`, `cohort_id` | Keep `full-match-001` and assign a unique cohort code |
| `split_audit_ref` | Private evidence record for selection, exclusion checks and independence |
| `prior_match_ids`, `prior_video_sha256` | Arrays of known previous fixture codes and lowercase SHA-256 hashes |
| `authorised`, `match_disjoint_verified`, `blinded_complete_annotations` | Boolean confirmations for the entire cohort. Each requires evidence |
| `matches[].match_id`, `video_id`, `sha256` | Canonical fixture code, Lab library ID and exact uploaded file digest |
| `source_ref`, `permission_ref`, `annotation_ref` | Per-match codes for provenance, processing rights and reconciled reference labels |
| `halves` | Two ordered objects with numeric `start_s` and `end_s` in recording seconds |
| `events` | Array of positive events with distinct `event_id` and numeric `time_s`. Use `[]` only after complete review found no fouls. Missing or null labels are rejected |

Load **Completed cohort JSON**, check the match and event counts, then choose **Lock cohort and evaluate**. Save the displayed SHA-256 separately. Each match is scanned from its uploaded bytes. The scanner receives no reference times. It uses the [same windows, four heads and peak rule](README.md#how-moments-are-selected) as interactive scanning. Thresholds, model settings and candidate lists cannot be supplied in the manifest.

The worker rejects changed bytes, unexpected weights or rules, incomplete scans, timestamp gaps over 0.5 seconds within play, or any portion of a half outside scored windows. Coverage describes the union of windows. Only 16 sampled frames per window reach the network. A cancelled or failed cohort has no downloadable result. Retry starts a new job with the same registered inputs. A failed match cannot silently disappear from the denominator.

## Scoring and uncertainty

The primary tolerance is **±3 seconds**. It is a prespecified engineering choice allowing one scanner window length around the reference. The separate ±1 and ±5 second checks show sensitivity to timing. Never choose the best tolerance after seeing results.

Within each half, pair an alert centre with at most one reference and each reference with at most one alert. [The matcher](service/evaluation.py) maximises the number of feasible pairs, then minimises total absolute timing error. Exact ties favour the earliest feasible pair. Unmatched references are misses (FN). All unmatched in-half alerts, including duplicates, are false positives (FP). Matched pairs are true positives (TP).

| Report item | Calculation |
|---|---|
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2 TP / (2 TP + FP + FN) |
| False alerts per hour | 3,600 × FP / total seconds in both halves across matches |
| False alerts per match | FP / match count |
| Timing | Mean absolute error over matched events only. Signed delay in the event ledger is alert time minus reference time |

Pooled metrics use sums of counts and durations. A zero denominator produces JSON null and a dash in the UI. No true-negative window count enters these measures.

For two or more matches, draw 10,000 same-size bootstrap samples of whole matches with replacement using seed 20261219. Recompute pooled metrics and report marginal 2.5th and 97.5th percentiles. Each interval includes its number of defined draws. Undefined ratios are excluded from that interval. A small number of matches or defined draws can make intervals misleading. Correlation between fixtures, label disagreements, training variability and systematic shifts remain outside this uncertainty estimate.

## Audit a completed run

Use **Evaluation history** to inspect individual matches and filter false alerts or misses. Save the full JSON, match CSV and event CSV privately. The default job directory is `lab/data/jobs/<id>/`. Keep the original checkout, job directory, environment and external evidence together. Deleting any source removes the whole local cohort job including its label snapshot, saved scores and exports. Other source videos remain in the library.

From the repository root, replace both placeholders with the job ID and separately retained cohort digest.

```sh
python -B lab/verify_evaluation.py "lab/data/jobs/<id>" --cohort-sha256 "<digest>"
```

The read-only verifier checks the registration and recorded scan digests, reapplies peak selection and recomputes event assignments, summaries, bootstrap intervals and both CSVs. It does not run inference. The Lab stores hashes for consistency checks. Local files and confirmations alone cannot authenticate annotation independence, prove permissions, or reveal deleted history. Treat any later tuning on this cohort as development and use new matches for a subsequent independent study.

### Local API

| Request | Purpose |
|---|---|
| `GET /api/evaluations/protocol` | Read the frozen settings |
| `PUT /api/videos/match` | [Upload authorised recordings](README.md#local-scan-api) without requesting an interactive scan |
| `POST /api/evaluations` | Send the complete cohort JSON. Keep the returned job ID and registration digests |
| `GET /api/jobs/{id}` | Inspect progress. The standard cancel and retry routes apply |
| `GET /api/evaluations/{id}` | Read a successful report or add `?download=true` |
| `GET /api/evaluations/{id}/export/{table}` | Choose `matches` or `events` for a private CSV |

## Engineering checks

The tests compare matching with exhaustive assignments on small schedules and cover half boundaries, empty reference sets, undefined metrics, duplicate sources, prior exposure, changed labels, partial failures, cancellation, replay verification and exports. A generated 95-minute MJPEG file exercises the actual timestamp reader, 3,799-window plan and peak selection with scripted scores. A temporary two-match fixture checked the report and combined browser filters. Native file selection was not exercised. These checks supply no real-match accuracy or throughput estimates.
