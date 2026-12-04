# Why the four-view batch failed

The cache stores 512-dimensional clip features in half precision. Historical comparison code stacked them and called a head whose projection has float32 weights. A two-view incident received two zero padding vectors and a three-view incident received one. The padding was created in float32, so stacking the real and padded vectors promoted the batch to float32. A four-view incident needed no padding. Its batch stayed in float16, and the first linear projection raised a dtype mismatch. The failure depended on the number of views, so silently dropping failures changed which camera configurations appeared in the historical results.

The replay builds the same view mask, records a diagnostic call with the original dtype and explicitly converts the batch to float32 before evaluating the four heads. This makes the projection input dtype independent of padding. Casting cached features to float32 preserves the values already stored at half precision.

The 411-incident reconstruction found 29 failures in the original-dtype diagnostic, all on four-view incidents. The corrected path scored 411/411. The original comparison used a smaller eligibility cohort and logged only three failed IDs. The evidence establishes the cause for those three and does not identify all 25 historical failures.

`python -m unittest discover -s tests -p test_replay_dtype.py` exercises the same scoring function called by the replay command with half-precision two-, three- and four-view fixtures, float32 projections, distinct per-head weights and explicit mask and probability checks. PyTorch 2.7.0 CPU is the reference runtime.

On 4 December 2026 a separate CPU run, `dtype-regression-check-001`, produced an incident CSV byte-identical to the accepted reference (SHA-256 `c7775f97cbdc3001b171361f1316036bf40d61c6aa0e511de61a8a99cecdaf2f`).
