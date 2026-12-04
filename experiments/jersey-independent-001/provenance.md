# Match provenance and cohort lock

The cohort was constructed without classifier outputs. Each of the 1,427 official training folders and 1,211 public test folders has exactly one matching annotated track among all 106 source sequences. The key is the entire temporal sequence of (frame ID, JPEG width, JPEG height), checked against raw or image-clipped MOT dimensions. Where both conventions coincide they refer to the same track. All source tracks were matched bijectively. One training annotation had zero width and produced no crop. This audit linked 733,001 training JPEGs and 564,547 public test JPEGs. The official test archive itself contains `test/test_gt.json`. The hidden challenge split was outside the study. [Jersey release](https://huggingface.co/datasets/SoccerNet/SN-Jersey-2023/tree/c33a74e58d41d9fc931810cd40aecd4adea822d6) · [Tracking release](https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/tree/3777f456d908570e10b19e7354744640e77c351e)

The two jersey ZIPs matched the SHA-256 values from the official revision. All 171 training and 147 test tracking metadata members matched the official ZIP directory checksums and lengths. SHA-256 fingerprints of those local files are locked as a set. The recovered fitting script (SHA-256 `88431e462342b8ae72feA7f7cdaf92e570bd24256dfe026a87c79d9b63fdc6ee`, case-insensitive) selects weights on a tracklet split within the official training release. All three source games from that release are treated as exposed, including previous validation. Public test matches have different source IDs. Global player identities and unrelated backbone pretraining examples are not certified. [Recovered implementation audit](../../docs/jersey-audit.md)

| Partition | Source games | Eligible known / unreadable | Enrolled |
|---|---|---:|---:|
| Exposed training and historical validation | 4, 6, 9 | Entire release treated as exposed | 0 |
| Independent development | 8 | 321 / 75 | 0 |
| Evaluation | 7 | 242 / 107 | 40 / 24 |
| Evaluation | 11 | 229 / 64 | 40 / 24 |

Every JPEG byte digest was compared across exposed, development and evaluation partitions, including tracks outside the study population. There were zero shared exact digests. Source-match grouping also protects against adjacent frames from the same event crossing the split. Pixel re-encodings from unrelated archives were outside the scope of this check. Eligibility removed 173 referee, ball and other-role tracks across the public test release. The evaluation sampling frame has 642 eligible tracks in two games. The 128 selected tracklets include 48 labeled unreadable. The 24-track timing panel was selected before predictions. Population weighting is necessary because the design deliberately samples unreadable tracklets. [Aggregate cohort lock and digests](cohort.json)

To reproduce the roster, obtain the two pinned jersey ZIPs and use the original read-only training tracking metadata. The optional download command retrieves only public tracking test annotations and metadata. Indices, crop bytes, identities, labels and predictions belong in private storage.

```sh
python scripts/fetch_jersey_source_metadata.py runs/jersey-investigation-data/tracking
python scripts/index_jersey_archive.py train /private/jersey/train.zip /private/train-index.sqlite
python scripts/index_jersey_archive.py test /private/jersey/test.zip /private/test-index.sqlite
python scripts/build_jersey_cohort.py /private/train-index.sqlite /private/test-index.sqlite /private/tracking/train /private/tracking/test runs/jersey-independent-cohort-repeat
```
