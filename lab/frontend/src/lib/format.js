// Null-safe formatting. A missing measurement is shown as an em dash and never as zero.
export const MISSING = "—";

export const isNum = (v) => typeof v === "number" && Number.isFinite(v);

export function analysisKind(job) {
  if (job.refinement === "far_touchline_v1") return "Far touchline";
  if (job.refinement === "pitch_pan_v1") return "Camera drift";
  if (job.refinement) return "Pitch and feet";
  return job.derived_from ? "Recalibrated" : "";
}

export function fmt(v, digits = 1, unit = "") {
  return isNum(v) ? `${v.toFixed(digits)}${unit ? ` ${unit}` : ""}` : MISSING;
}

export const fmtPct = (v, digits = 1) => (isNum(v) ? `${v.toFixed(digits)}%` : MISSING);
export const fmtFraction = (v, digits = 0) => (isNum(v) ? `${(v * 100).toFixed(digits)}%` : MISSING);
export const fmtSeconds = (v) => (isNum(v) ? `${v.toFixed(1)} s` : MISSING);
export const shortHash = (h) => (h ? `${h.slice(0, 8)}…${h.slice(-6)}` : MISSING);

export function fmtBytes(n) {
  if (!isNum(n)) return MISSING;
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
}

// Sorts with unavailable values last in both directions.
export function sortByNullable(rows, key, desc = true) {
  return [...rows].sort((a, b) => {
    const av = a[key];
    const bv = b[key];
    if (!isNum(av) && !isNum(bv)) return 0;
    if (!isNum(av)) return 1;
    if (!isNum(bv)) return -1;
    return desc ? bv - av : av - bv;
  });
}

export const TEAM = { 1: { name: "Team 1", color: "#3b82f6" }, 2: { name: "Team 2", color: "#ef4444" }, 0: { name: "Unassigned", color: "#94a3b8" } };

export const REASON_LABELS = {
  absent: "track missing from this frame",
  unavailable: "no measurement recorded",
  speed_window: "too few nearby observations to estimate speed",
  speed_limit: "estimated speed exceeded the limit",
  insufficient_observation: "insufficient measured time for this track",
  segment_not_calibrated: "in a camera shot that is not calibrated",
  camera_unreliable: "camera movement could not be followed",
  extrapolated: "outside the area between the calibration landmarks",
  outside_pitch: "placed outside the pitch",
  behind_horizon: "above the pitch horizon",
  non_finite: "position could not be computed",
  no_foot_point: "no foot position",
  identity_uncertain: "players overlapped and the box could belong to either player",
  feet_occluded: "the tracker separated the players but could not verify their foot positions",
  implausible_displacement: "impossible jump in position",
  short_run: "seen too briefly without a break",
  rejected_speed: "movement exceeded the speed limit",
  ball_unavailable: "ball position unavailable",
  no_trusted_player_in_range: "no player with a trusted position was close enough to the ball",
  team_unknown: "the nearest player's team was unknown",
  contested: "players from opposing teams were too close to distinguish control",
};

export const reasonLabel = (r) => REASON_LABELS[r] || r;
