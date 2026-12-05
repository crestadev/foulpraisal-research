"""One image-to-pitch homography shared by quality assessment and player projection.

The homography is fitted from the user's own image and pitch correspondences. Pairing is by index only, so the order in
which points were clicked does not matter. Pitch coordinates are metres on a pitch of configurable length (x) and width (y).

Errors on the fitted points describe how consistent the clicks are with one homography. They are not physical accuracy.
Accuracy can only be stated from ground-truth points that were not used in the fit, see validate_independent.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

OK = "ok"
EXTRAPOLATED = "extrapolated"
OUTSIDE_PITCH = "outside_pitch"
BEHIND_HORIZON = "behind_horizon"
NON_FINITE = "non_finite"

STATEMENT = ("Errors on the fitted points measure how consistent the clicked points are with a single homography. "
             "They do not establish physical accuracy, which needs ground-truth points that were not used in the fit.")


PAIRING_NOTE = ("Geometry can reveal some incorrectly paired points (orientation conflicts, residuals under redundancy), but not all: "
                "a mislabelled set that is still mutually consistent, such as a mirrored or consistently shifted labelling, fits perfectly.")


class CalibrationError(ValueError):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class PitchSpec:
    length: float = 105.0
    width: float = 68.0
    tolerance: float = 2.0

    def __post_init__(self):
        if not (self.length > 0 and self.width > 0 and self.tolerance >= 0):
            raise ValueError("Pitch length and width must be positive and the tolerance non-negative")


@dataclass(frozen=True)
class Thresholds:
    duplicate_image_px: float = 1.0
    duplicate_pitch_m: float = 0.05
    collinear_ratio: float = 0.02
    triple_area_ratio: float = 0.01
    ransac_m: float = 1.0
    min_ransac_points: int = 6
    sensitivity_warn_m_per_px: float = 2.0
    sensitivity_fail_m_per_px: float = 10.0
    min_pitch_coverage: float = 0.15
    hull_margin_fraction: float = 0.05
    consistent_median_m: float = 1.5
    consistent_max_m: float = 4.0
    marginal_median_m: float = 4.0
    marginal_max_m: float = 10.0


def _points(values, name):
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CalibrationError("bad_shape", f"{name} must be a list of [x, y] pairs")
    if not np.isfinite(arr).all():
        raise CalibrationError("non_finite", f"{name} contain non-finite values")
    return arr


def _apply(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    w = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / w[:, None], w


def _min_pair_distance(p):
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def _extent(p):
    return float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), 1e-12))


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _line_ratio(p):
    s = np.linalg.svd(p - p.mean(0), compute_uv=False)
    return float(s[1] / s[0]) if s[0] > 0 else 0.0


def _worst_triple(p):
    ratios = []
    for i, j, k in itertools.combinations(range(len(p)), 3):
        sides = (np.linalg.norm(p[j] - p[i]), np.linalg.norm(p[k] - p[i]), np.linalg.norm(p[k] - p[j]))
        ratios.append(abs(_cross(p[j] - p[i], p[k] - p[i])) / max(max(sides) ** 2, 1e-12))
    return float(min(ratios))


def _orientation_conflicts(img, pit, area_ratio):
    ei, ep = _extent(img) ** 2 * area_ratio, _extent(pit) ** 2 * area_ratio
    signs = []
    for i, j, k in itertools.combinations(range(len(img)), 3):
        a = _cross(img[j] - img[i], img[k] - img[i])
        b = _cross(pit[j] - pit[i], pit[k] - pit[i])
        if abs(a) >= ei and abs(b) >= ep:
            signs.append(np.sign(a * b))
    return int(min((np.array(signs) > 0).sum(), (np.array(signs) < 0).sum())) if signs else 0


def _collinear_triples(p, area_ratio):
    """[i, j, k] is True when the three points are almost on one line, by the same measure as _worst_triple."""
    d = p[None, :, :] - p[:, None, :]                       # d[i, j] = p[j] - p[i]
    cross = np.abs(d[:, :, None, 0] * d[:, None, :, 1] - d[:, :, None, 1] * d[:, None, :, 0])
    side = np.linalg.norm(d, axis=2)
    longest = np.maximum(np.maximum(side[:, :, None], side[:, None, :]), side[None, :, :])
    return cross / np.maximum(longest ** 2, 1e-12) < area_ratio


def _degeneracy(img, pit, area_ratio):
    """None when four of the correspondences form a quadrilateral with no three points on one line, in the image and on the pitch.

    Otherwise the points do not determine a homography, however many there are: points on one line fix it only along that line, so
    four on a line and one beside it still leave it free. Returns the size of the largest set of points on one line.
    """
    n = len(img)
    bad = _collinear_triples(img, area_ratio) | _collinear_triples(pit, area_ratio)
    quads = np.array(list(itertools.combinations(range(n), 4)))
    a, b, c, d = quads.T
    if (~(bad[a, b, c] | bad[a, b, d] | bad[a, c, d] | bad[b, c, d])).any():
        return None
    return max(2 + sum(bool(bad[i, j, k]) for k in range(n) if k not in (i, j)) for i, j in itertools.combinations(range(n), 2))


def _solve(src, dst, method, threshold):
    if method == "ransac":
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold, maxIters=5000, confidence=0.999)
        inliers = np.ones(len(src), bool) if mask is None else mask.ravel().astype(bool)
        if H is not None and inliers.sum() >= 4:
            H, _ = cv2.findHomography(src[inliers], dst[inliers], 0)
        return H, inliers
    H, _ = cv2.findHomography(src, dst, 0)
    return H, np.ones(len(src), bool)


def fit_calibration(image_points, pitch_points, pitch=PitchSpec(), thresholds=Thresholds()):
    """Fit the homography. Raises CalibrationError for degenerate or inconsistent input."""
    src, dst = _points(image_points, "image_points"), _points(pitch_points, "pitch_points")
    if len(src) != len(dst):
        raise CalibrationError("length_mismatch", "image_points and pitch_points must have the same length")
    n = len(src)
    if n < 4:
        raise CalibrationError("too_few_points", f"at least 4 correspondences are required, got {n}")
    if _min_pair_distance(src) < thresholds.duplicate_image_px:
        raise CalibrationError("duplicate_image_points", "two clicked image points coincide")
    if _min_pair_distance(dst) < thresholds.duplicate_pitch_m:
        raise CalibrationError("duplicate_pitch_points", "two pitch points coincide")
    if _line_ratio(src) < thresholds.collinear_ratio:
        raise CalibrationError("collinear_image_points", "the image points lie almost on one line")
    if _line_ratio(dst) < thresholds.collinear_ratio:
        raise CalibrationError("collinear_pitch_points", "the pitch points lie almost on one line")
    if n == 4:
        for name, p in (("image", src), ("pitch", dst)):
            if _worst_triple(p) < thresholds.triple_area_ratio:
                raise CalibrationError(f"collinear_{name}_points", f"three of the four {name} points are almost collinear")
    else:
        on_line = _degeneracy(src, dst, thresholds.triple_area_ratio)
        if on_line is not None:
            raise CalibrationError("degenerate_points", f"{on_line} of the {n} points lie on one line, which leaves the calibration undetermined: "
                                                        "at least two points are needed away from any line through the others")
    method = "exact" if n == 4 else "least_squares" if n < thresholds.min_ransac_points else "ransac"
    H, inliers = _solve(src, dst, "ransac" if method == "ransac" else "ls", thresholds.ransac_m)
    if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-18:
        raise CalibrationError("homography_failed", "no valid homography could be computed")
    H = H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H / np.linalg.norm(H)
    if inliers.sum() < 4:
        raise CalibrationError("too_few_inliers", "fewer than four points agree with one homography")
    s_in, d_in = src[inliers], dst[inliers]
    if inliers.sum() < n and inliers.sum() > 4 and _degeneracy(s_in, d_in, thresholds.triple_area_ratio) is not None:
        raise CalibrationError("degenerate_points", "the points that agree with each other lie on one line, which leaves the calibration undetermined")
    _, w = _apply(H, s_in)
    if not (np.all(w > 1e-12) or np.all(w < -1e-12)):
        raise CalibrationError("points_across_horizon", "the points lie on both sides of the homography's horizon")
    if _orientation_conflicts(s_in, d_in, thresholds.triple_area_ratio):
        raise CalibrationError("pairing_inconsistent", "the point pairing is inconsistent: some image and pitch points appear swapped")
    hull = cv2.convexHull(s_in.astype(np.float32)).reshape(-1, 2)
    cal = Calibration(H=H, H_inv=np.linalg.inv(H), pitch=pitch, thresholds=thresholds, image_points=src, pitch_points=dst,
                      inliers=inliers, method=method, w_sign=float(np.sign(np.median(w))), hull=hull)
    sens = cal.sensitivity()
    if sens["max_m_per_px"] > thresholds.sensitivity_fail_m_per_px:
        raise CalibrationError("ill_conditioned", f"a one pixel click error would move a position by up to {sens['max_m_per_px']:.1f} m")
    return cal


def calibration_from_payload(payload, thresholds=Thresholds()):
    """Build from the calibration page contract. The pitch size comes from the payload, defaulting to 105 by 68 metres."""
    pitch = PitchSpec(length=float(payload.get("court_length", 105.0)), width=float(payload.get("court_width", 68.0)))
    return fit_calibration(payload["image_points"], payload["pitch_points"], pitch, thresholds)


@dataclass(frozen=True)
class Projection:
    x: np.ndarray
    y: np.ndarray
    status: tuple

    def valid(self, allow_extrapolated=False):
        ok = {OK, EXTRAPOLATED} if allow_extrapolated else {OK}
        return np.array([s in ok for s in self.status], dtype=bool)


@dataclass(frozen=True)
class Calibration:
    H: np.ndarray
    H_inv: np.ndarray
    pitch: PitchSpec
    thresholds: Thresholds
    image_points: np.ndarray
    pitch_points: np.ndarray
    inliers: np.ndarray
    method: str
    w_sign: float
    hull: np.ndarray
    enabled: bool = True

    def project(self, points):
        """Pitch coordinates in metres with an explicit status per point. Coordinates are NaN unless the status is ok or extrapolated.

        ok            inside the region spanned by the calibration points and within the pitch.
        extrapolated  within the pitch but outside that region, so the estimate is less reliable.
        outside_pitch beyond the pitch plus tolerance. behind_horizon, non_finite: no coordinates.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        with np.errstate(invalid="ignore"):
            xy, w = _apply(self.H, pts)
        x, y = xy[:, 0].copy(), xy[:, 1].copy()
        margin = self.thresholds.hull_margin_fraction * _extent(self.hull)
        status = []
        for i, (u, v) in enumerate(pts):
            if not (np.isfinite(w[i]) and np.isfinite(x[i]) and np.isfinite(y[i])):
                status.append(NON_FINITE)
            elif np.sign(w[i]) != self.w_sign or abs(w[i]) < 1e-12:
                status.append(BEHIND_HORIZON)
            elif not (-self.pitch.tolerance <= x[i] <= self.pitch.length + self.pitch.tolerance
                      and -self.pitch.tolerance <= y[i] <= self.pitch.width + self.pitch.tolerance):
                status.append(OUTSIDE_PITCH)
            elif cv2.pointPolygonTest(self.hull, (float(u), float(v)), True) >= -margin:
                status.append(OK)
            else:
                status.append(EXTRAPOLATED)
            if status[-1] not in (OK, EXTRAPOLATED):
                x[i] = y[i] = np.nan
        return Projection(x, y, tuple(status))

    def transform_point_validated(self, point, allow_extrapolated=False):
        """Same return shape as the original transformer: ([x, y], None) or (None, reason)."""
        p = self.project([point])
        if p.status[0] == OK or (allow_extrapolated and p.status[0] == EXTRAPOLATED):
            return [round(float(p.x[0]), 2), round(float(p.y[0]), 2)], None
        return None, p.status[0]

    def to_image(self, pitch_points):
        return _apply(self.H_inv, _points(pitch_points, "pitch_points"))[0]

    def sensitivity(self, grid=24):
        """Metres of pitch movement per pixel of image error, sampled over the calibrated region."""
        lo, hi = self.hull.min(0), self.hull.max(0)
        cand = np.array([[u, v] for u in np.linspace(lo[0], hi[0], grid) for v in np.linspace(lo[1], hi[1], grid)])
        inside = np.array([cv2.pointPolygonTest(self.hull, (float(u), float(v)), False) >= 0 for u, v in cand])
        cand = cand[inside] if inside.any() else self.image_points
        values = []
        for p in cand:
            f = [_apply(self.H, np.array([p + d, p - d]))[0] for d in ([.5, 0], [0, .5])]
            J = np.column_stack([f[0][0] - f[0][1], f[1][0] - f[1][1]])
            if np.isfinite(J).all():
                values.append(np.linalg.svd(J, compute_uv=False)[0])
        values = np.array(values) if values else np.array([np.inf])
        return dict(median_m_per_px=float(np.median(values)), p95_m_per_px=float(np.percentile(values, 95)),
                    max_m_per_px=float(values.max()))

    def to_dict(self):
        return dict(homography_image_to_pitch=self.H.tolist(), method=self.method, points=len(self.image_points),
                    inliers=int(self.inliers.sum()), pitch=dict(length=self.pitch.length, width=self.pitch.width,
                                                                 tolerance=self.pitch.tolerance))


def _stats(values):
    v = np.asarray(values, float)
    return dict(n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(v.max()))


def assess(cal):
    """Consistency report. Never states physical accuracy."""
    t, n = cal.thresholds, len(cal.image_points)
    pred, _ = _apply(cal.H, cal.image_points)
    in_m = np.linalg.norm(pred - cal.pitch_points, axis=1)
    back, _ = _apply(cal.H_inv, cal.pitch_points)
    in_px = np.linalg.norm(back - cal.image_points, axis=1)
    warnings = []
    loo = None
    if n == 4:
        warnings.append("Exactly four points: the fit is exact, so residuals are zero by construction and reveal nothing about click errors.")
    elif n < t.min_ransac_points:
        warnings.append(f"Only {n} points: a least-squares fit with no outlier rejection. Use six or more spread points.")
    if n >= 5:
        errors = []
        for i in range(n):
            keep = np.arange(n) != i
            try:
                sub = fit_calibration(cal.image_points[keep], cal.pitch_points[keep], cal.pitch, t)
                errors.append(float(np.linalg.norm(_apply(sub.H, cal.image_points[i:i + 1])[0][0] - cal.pitch_points[i])))
            except CalibrationError:
                errors.append(None)
        usable = [e for e in errors if e is not None]
        loo = dict(per_point_m=errors, **(_stats(usable) if usable else {}), failed_folds=len(errors) - len(usable))
    outliers = int((~cal.inliers).sum())
    if outliers:
        warnings.append(f"{outliers} point(s) disagree with the fitted homography and were excluded. Re-click or remove them.")
    hull_p = cv2.convexHull(cal.pitch_points.astype(np.float32))
    coverage = float(cv2.contourArea(hull_p) / (cal.pitch.length * cal.pitch.width))
    if coverage < t.min_pitch_coverage:
        warnings.append(f"The pitch points span only {coverage:.0%} of the pitch. Projections away from them are extrapolated.")
    sens = cal.sensitivity()
    if sens["max_m_per_px"] > t.sensitivity_warn_m_per_px:
        warnings.append(f"A one pixel click error can move a position by up to {sens['max_m_per_px']:.1f} m in this view.")
    if loo is None or "median" not in loo:
        grade = "unassessed"
    elif loo["median"] <= t.consistent_median_m and loo["max"] <= t.consistent_max_m:
        grade = "consistent"
    elif loo["median"] <= t.marginal_median_m and loo["max"] <= t.marginal_max_m:
        grade = "marginal"
    else:
        grade = "inconsistent"
    return dict(consistency_grade=grade, physical_accuracy_established=False, statement=STATEMENT, pairing_note=PAIRING_NOTE, method=cal.method,
                points=n, inliers=int(cal.inliers.sum()), fitted_residuals=dict(pitch_m=_stats(in_m), image_px=_stats(in_px),
                                                                               per_point_pitch_m=in_m.tolist()),
                leave_one_out_m=loo, sensitivity=sens, pitch_coverage_fraction=coverage, warnings=warnings)


def validate_independent(cal, image_points, pitch_points, min_separation_px=2.0):
    """Error on ground-truth points that were not used in the fit. Refuses points that coincide with fitted ones."""
    img, pit = _points(image_points, "image_points"), _points(pitch_points, "pitch_points")
    if len(img) != len(pit) or not len(img):
        raise CalibrationError("length_mismatch", "validation points must be non-empty and paired")
    gap = np.linalg.norm(img[:, None] - cal.image_points[None], axis=2).min()
    if gap < min_separation_px:
        raise CalibrationError("not_independent", "a validation point coincides with a point used to fit the homography")
    projection = cal.project(img)
    returned = np.isfinite(projection.x)
    err = np.linalg.norm(np.c_[projection.x, projection.y][returned] - pit[returned], axis=1)
    by_status = {s: int(sum(1 for q in projection.status if q == s)) for s in set(projection.status)}
    return dict(kind="independent_holdout", points=int(len(img)), returned=int(returned.sum()), status_counts=by_status,
                error_m=_stats(err) if len(err) else None,
                note="Holds for the sampled region only. Not a global accuracy claim.")


def pitch_markings(pitch, step=1.0):
    """Standard markings as polylines in pitch metres. Areas that do not fit a small pitch are left out."""
    L, W = pitch.length, pitch.width

    def seg(a, b):
        return np.linspace(a, b, max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1))

    def arc(c, r, a0, a1):
        a = np.linspace(a0, a1, max(8, int(abs(a1 - a0) * r / step) + 1))
        return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)]

    lines = [seg((0, 0), (L, 0)), seg((L, 0), (L, W)), seg((L, W), (0, W)), seg((0, W), (0, 0)), seg((L / 2, 0), (L / 2, W))]
    if min(L, W) > 2 * 9.15:
        lines.append(arc((L / 2, W / 2), 9.15, 0, 2 * np.pi))
    pa, ga = (W - 40.32) / 2, (W - 18.32) / 2
    for x0, d in ((0.0, 1.0), (L, -1.0)):
        if pa > 0 and L > 2 * 16.5:
            lines += [seg((x0, pa), (x0 + d * 16.5, pa)), seg((x0 + d * 16.5, pa), (x0 + d * 16.5, W - pa)), seg((x0 + d * 16.5, W - pa), (x0, W - pa))]
            half, mid = np.arccos(5.5 / 9.15), 0.0 if d > 0 else np.pi
            lines.append(arc((x0 + d * 11.0, W / 2), 9.15, mid - half, mid + half))
        if ga > 0 and L > 2 * 5.5:
            lines += [seg((x0, ga), (x0 + d * 5.5, ga)), seg((x0 + d * 5.5, ga), (x0 + d * 5.5, W - ga)), seg((x0 + d * 5.5, W - ga), (x0, W - ga))]
    return lines


def markings_in_image(cal, from_reference=None, size=None):
    """The pitch markings as image polylines, for checking a calibration by eye.

    from_reference maps the image coordinates the calibration was fitted in to the target frame; None draws in those coordinates.
    Points behind the camera are dropped, and so are points far outside a frame of the given (width, height).
    """
    P = cal.H_inv if from_reference is None else np.asarray(from_reference, float) @ cal.H_inv
    sign = np.sign(np.median((np.c_[cal.pitch_points[cal.inliers], np.ones(int(cal.inliers.sum()))] @ P.T)[:, 2]))
    out = []
    for line in pitch_markings(cal.pitch):
        p = np.c_[line, np.ones(len(line))] @ P.T
        ok = p[:, 2] * sign > 1e-9
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = p[:, :2] / p[:, 2:3]
        ok &= np.isfinite(xy).all(1)
        if size is not None:
            ok &= (xy[:, 0] > -size[0]) & (xy[:, 0] < 2 * size[0]) & (xy[:, 1] > -size[1]) & (xy[:, 1] < 2 * size[1])
        run = []
        for good, q in zip(ok, xy):
            if good:
                run.append([round(float(q[0]), 1), round(float(q[1]), 1)])
            else:
                if len(run) > 1:
                    out.append(run)
                run = []
        if len(run) > 1:
            out.append(run)
    return out
