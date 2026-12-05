# Compatibility adaptation: cython_bbox

The original application imports `bbox_ious` from `cython_bbox` in `ByteTrack/yolox/tracker/matching.py`. `cython_bbox` 0.1.5 is distributed only as source and needs a C compiler, which this machine does not have. [`cython_bbox.py`](cython_bbox.py) is a pure NumPy substitute placed first on `PYTHONPATH` for demo runs. The original project files are not modified.

This is an adaptation, not the unchanged dependency.

| | Upstream `cython_bbox.bbox_overlaps` | This substitute |
|---|---|---|
| Definition | Fast R-CNN IoU with pixel-inclusive sizes, `x2 - x1 + 1`. Zero when the width or height overlap is not positive. | The same definition, vectorised. |
| Input types | Requires C-contiguous `float64` arrays and raises otherwise. | Accepts any numeric array and converts to `float64`. |
| Output | `float64` array of shape `(N, K)`. | The same. |
| Speed | Compiled loop. | Allocates an `N × K` intermediate. Not benchmarked. |

**Verification.** [`tests/test_compat.py`](tests/test_compat.py) compares the substitute with a plain loop transcribed from the upstream source (MIT, Copyright 2015 Microsoft, written by Sergey Karayev) on random boxes, touching and disjoint boxes, point-sized, inverted and negative-coordinate boxes, mixed dtypes, strided and Fortran-ordered inputs, and empty inputs. The compiled upstream binary could not be built here, so equivalence to it rests on that source transcription and was not checked against the binary itself.

**Consequence for results.** Any run that used this substitute must record it. The tracker's association costs depend on this function, so a baseline run with the substitute should not be presented as using the unchanged original dependency.
