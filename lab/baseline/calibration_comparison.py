"""Before and after comparison of the original synthetic calibration cases.

Before: read from the preserved original results. After: the corrected calibration module on the same 300 test points.
Ground truth is synthetic, so these numbers show the geometry is handled correctly, not accuracy on real footage.
"""
import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "tests"))
from service.pipeline import calibration as cal  # noqa: E402
from test_calibration import CORNERS, H_TRUE, L, W, to_pixels, truth_points  # noqa: E402

RESULTS = LAB / "baseline" / "results"
CASES = {
    "registry_order_exact_corners": [[0, W], [0, 0], [L, 0], [L, W]],
    "backend_path_4_points_page_click_order": [CORNERS[0], CORNERS[1], CORNERS[3], CORNERS[2]],
    "backend_path_6_points_exact": [CORNERS[0], CORNERS[1], CORNERS[3], CORNERS[2], [L / 2, W / 2], [11, W / 2]],
    "backend_path_4_points_left_half_only": [[0, 0], [L / 2, 0], [0, W], [L / 2, W]],
}


def pixels_for(pitch):  # registry order pairs the first corner with pixel of (0, W): pairing is by value, not by order
    return to_pixels(pitch)


def summarise(c, truth):
    p = c.project(to_pixels(truth))
    err = np.linalg.norm(np.c_[p.x, p.y] - truth, axis=1)
    out = dict(of=len(truth), status_counts={s: p.status.count(s) for s in sorted(set(p.status))},
               rejected_without_coordinates=int((~np.isfinite(p.x)).sum()))
    for name in ("ok", "extrapolated"):
        sel = np.array([s == name for s in p.status])
        out[f"{name}_mean_error_m"] = float(err[sel].mean()) if sel.any() else None
        out[f"{name}_max_error_m"] = float(err[sel].max()) if sel.any() else None
    return out


def main():
    before = json.loads((RESULTS / "synthetic-baseline-original.json").read_text())["projection"]
    truth = truth_points()
    rows = {}
    for name, pitch in CASES.items():
        c = cal.fit_calibration(pixels_for(pitch), pitch)
        rows[name] = dict(before=before[name], after=summarise(c, truth), method=c.method, grade=cal.assess(c)["consistency_grade"])
    rng = np.random.default_rng(6)
    landmarks = np.array(list(CASES["backend_path_6_points_exact"]) + [[30, 20], [75, 50], [L / 2, 0], [L / 2, W]])
    noisy = to_pixels(landmarks) + rng.normal(scale=1.5, size=(len(landmarks), 2))
    noisy[[5, 7]] += [[45, -30], [-40, 35]]
    c = cal.fit_calibration(noisy, landmarks)
    new_cases = {
        "new_noisy_10_points_two_gross_outliers": dict(after=summarise(c, truth), method=c.method, outliers_excluded=int((~c.inliers).sum()),
                                                         report=cal.assess(c)),
    }
    c4 = cal.fit_calibration(to_pixels(CORNERS) + np.random.default_rng(4).normal(scale=3.0, size=(4, 2)), CORNERS)
    r4 = cal.assess(c4)
    new_cases["new_noisy_4_points"] = dict(after=summarise(c4, truth), fitted_residual_max_m=r4["fitted_residuals"]["pitch_m"]["max"],
                                           grade=r4["consistency_grade"], warnings=r4["warnings"],
                                           independent_holdout=cal.validate_independent(c4, to_pixels(truth), truth))
    out = dict(scope="Synthetic ground truth. Shows geometry handling, not accuracy on real footage.", statement=cal.STATEMENT,
               original_cases=rows, new_cases=new_cases)
    (RESULTS / "calibration-before-after.json").write_text(json.dumps(out, indent=1, default=float))
    for name, row in rows.items():
        b, a = row["before"], row["after"]
        print(f"{name}: before rejected {b['rejected']}/{b['of']} mean {b['mean_error_m']:.4g} m | after rejected "
              f"{a['rejected_without_coordinates']}/{a['of']} status {a['status_counts']} ok max {a['ok_max_error_m']}")
    for name, row in new_cases.items():
        print(name, row.get("fitted_residual_max_m"), row["after"]["status_counts"])


if __name__ == "__main__":
    main()
