# Raw foul clip scoring

The optional original application lives outside this repository. Its batch scorer counted
padded features as real camera views after a clip failed to decode. This patch counts
successful feature extractions before padding. A partial incident keeps its error and a
fully failed incident has no decision. Exclude incomplete incidents from paired research
until all required views and heads are available. The frozen replay is unchanged.

For an unpatched copy, run these commands in the original application's `foul` directory.
Replace the patch path with the location of this checkout.

```sh
git apply --check --ignore-space-change /path/to/foulpraisal-research/patches/foul-view-mask.patch
git apply --ignore-space-change /path/to/foulpraisal-research/patches/foul-view-mask.patch
```

With the Lab environment active and `FOULPRAISAL_ORIGINAL_AI` pointing to the original
`ai` directory, run `python -B lab/tests/test_foul_view_mask.py` from the research
repository. The test uses simulated clips and heads. It skips if the scorer is absent.
