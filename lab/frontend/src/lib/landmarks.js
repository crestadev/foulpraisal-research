// Pitch landmarks a person can point at precisely: corners and line intersections, in metres. x runs along the length, y across the width.
// Midpoints of lines and points on curves are left out because nobody can click them reliably.
const ARC_HALF_CHORD = Math.sqrt(9.15 ** 2 - 5.5 ** 2); // where the penalty arc meets the edge of the penalty area

export function landmarks(L = 105, W = 68) {
  const pa = (W - 40.32) / 2;
  const ga = (W - 18.32) / 2;
  const mid = W / 2;
  const list = [
    ["Corner, far left", 0, 0], ["Corner, far right", L, 0], ["Corner, near right", L, W], ["Corner, near left", 0, W],
    ["Halfway line, far touchline", L / 2, 0], ["Halfway line, near touchline", L / 2, W], ["Centre spot", L / 2, mid],
  ];
  if (Math.min(L, W) > 2 * 9.15) list.push(["Centre circle on halfway line, far", L / 2, mid - 9.15], ["Centre circle on halfway line, near", L / 2, mid + 9.15]);
  [["Left", 0, 1], ["Right", L, -1]].forEach(([side, x0, d]) => {
    if (pa > 0 && L > 33) {
      list.push([`${side} penalty area, far corner on goal line`, x0, pa], [`${side} penalty area, near corner on goal line`, x0, W - pa],
        [`${side} penalty area, far corner`, x0 + d * 16.5, pa], [`${side} penalty area, near corner`, x0 + d * 16.5, W - pa],
        [`${side} penalty arc meets the area, far`, x0 + d * 16.5, mid - ARC_HALF_CHORD], [`${side} penalty arc meets the area, near`, x0 + d * 16.5, mid + ARC_HALF_CHORD],
        [`${side} penalty spot`, x0 + d * 11, mid]);
    }
    if (ga > 0 && L > 11) {
      list.push([`${side} goal area, far corner on goal line`, x0, ga], [`${side} goal area, near corner on goal line`, x0, W - ga],
        [`${side} goal area, far corner`, x0 + d * 5.5, ga], [`${side} goal area, near corner`, x0 + d * 5.5, W - ga]);
    }
    if (W > 7.32) list.push([`${side} goal, far post`, x0, mid - 3.66], [`${side} goal, near post`, x0, mid + 3.66]);
  });
  return list.map(([label, x, y], index) => ({ index, label, x: Math.round(x * 1000) / 1000, y: Math.round(y * 1000) / 1000 }));
}

export function nearestLandmark(list, x, y, maxDistance = 3) {
  let best = null;
  let bestD = maxDistance;
  list.forEach((lm) => {
    const d = Math.hypot(lm.x - x, lm.y - y);
    if (d <= bestD) { best = lm; bestD = d; }
  });
  return best;
}

export const landmarkAt = (list, pitch) => list.find((lm) => Math.abs(lm.x - pitch[0]) < 0.02 && Math.abs(lm.y - pitch[1]) < 0.02) || null;

// Plain-language reading of the fit. It describes how well the clicked points agree with each other, never accuracy on the pitch.
export function fitQuality(preview, points) {
  if (points < 4) return { tone: "slate", label: `${points} of 4 points`, text: "Mark at least four landmarks. Six or more, spread out, make the result checkable." };
  if (!preview) return { tone: "slate", label: "Checking", text: "" };
  if (!preview.ok) return { tone: "red", label: "Cannot be used", text: friendlyError(preview) };
  const a = preview.assessment;
  const outliers = a.points - a.inliers;
  if (a.consistency_grade === "unassessed") return { tone: "amber", label: "Not checkable yet", text: `With ${a.points} points the fit cannot be checked. Add ${Math.max(1, 6 - a.points)} more landmark${6 - a.points > 1 ? "s" : ""}.` };
  const coverageWarning = a.warnings?.find((warning) => warning.includes("The pitch points span only"));
  if (coverageWarning) return { tone: "amber", label: "Limited pitch coverage", text: `${coverageWarning} Add landmarks farther across the field; positions outside their span are not used for speed or distance.` };
  if (a.consistency_grade === "consistent") return { tone: outliers ? "amber" : "green", label: outliers ? "Good fit, check the red point" : "Points agree well",
    text: outliers ? `${outliers} point${outliers > 1 ? "s do" : " does"} not agree with the others and ${outliers > 1 ? "are" : "is"} ignored. Remove or re-mark ${outliers > 1 ? "them" : "it"}.` : "The pink lines should lie on the painted pitch markings." };
  if (a.consistency_grade === "marginal") return { tone: "amber", label: "Points partly disagree", text: "Check that every marker sits exactly on its landmark, and that each one is paired with the right landmark." };
  return { tone: "red", label: "Points disagree", text: "At least one marker is on the wrong landmark. Compare the pink lines with the pitch and re-mark the points that are off." };
}

const ERRORS = {
  too_few_points: "Mark at least four landmarks.",
  collinear_image_points: "The points lie almost on one line. Add landmarks away from that line.",
  collinear_pitch_points: "The landmarks lie almost on one line. Add landmarks away from that line.",
  duplicate_image_points: "Two markers are on the same spot of the video frame.",
  duplicate_pitch_points: "The same landmark was used twice.",
  pairing_inconsistent: "Some markers seem to be paired with the wrong landmarks.",
  points_across_horizon: "The points cannot all lie on the pitch as marked. Re-check the pairing.",
  ill_conditioned: "The landmarks are too close together to fix the pitch. Add landmarks further apart.",
  too_few_inliers: "Fewer than four points agree with each other. Re-check the markers.",
  frame_unusable: "The camera position is not known on this frame. Choose another frame.",
  frame_in_other_shot: "This frame belongs to another shot.",
};
export const friendlyError = (preview) => ERRORS[preview?.code] || preview?.message || "This calibration cannot be used.";

export function restorePoints(payload, firstFrame) {
  return payload.image_points.map((image, i) => ({
    image, pitch: payload.pitch_points[i],
    frame: payload.frame_indices?.[i] ?? payload.frame_index ?? firstFrame,
  }));
}

export function calibrationBody(pairs, dims, frame, pre) {
  const frames = pairs.map((p) => p.frame ?? frame);
  if (pre && new Set(frames).size > 1) throw new Error("Before analysis, mark every point on one frame.");
  return {
    image_points: pairs.map((p) => p.image), pitch_points: pairs.map((p) => p.pitch),
    court_length: dims.L, court_width: dims.W,
    ...(pre ? { frame_index: frames[0] ?? frame } : { frame_indices: frames }),
  };
}
