"""Pure-NumPy stand-in for cython_bbox.bbox_overlaps, used only where no C compiler is available.

Matches the upstream pixel-inclusive convention, where box sizes are x2 - x1 + 1.
"""
import numpy as np


def bbox_overlaps(boxes, query_boxes):
    b = np.ascontiguousarray(boxes, dtype=np.float64).reshape(-1, 4)
    q = np.ascontiguousarray(query_boxes, dtype=np.float64).reshape(-1, 4)
    if not len(b) or not len(q):
        return np.zeros((len(b), len(q)), dtype=np.float64)
    area_b = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    area_q = (q[:, 2] - q[:, 0] + 1) * (q[:, 3] - q[:, 1] + 1)
    iw = np.minimum(b[:, None, 2], q[None, :, 2]) - np.maximum(b[:, None, 0], q[None, :, 0]) + 1
    ih = np.minimum(b[:, None, 3], q[None, :, 3]) - np.maximum(b[:, None, 1], q[None, :, 1]) + 1
    inter = iw * ih
    union = area_b[:, None] + area_q[None, :] - inter
    return np.where((iw > 0) & (ih > 0), inter / union, 0.0)
