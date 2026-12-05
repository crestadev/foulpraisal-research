import { describe, expect, it } from "vitest";
import { fmt, fmtPct, sortByNullable, MISSING, isNum } from "../src/lib/format.js";
import { heatmapFromTrajectories, leaderboard, measuredPlayers, playerRows, scatterRows, speedSeries, splitRuns } from "../src/lib/adapters.js";
import { renderMarkdown } from "../src/lib/markdown.jsx";
import { fitQuality, landmarkAt, landmarks, nearestLandmark } from "../src/lib/landmarks.js";
import { workflow } from "../src/lib/workflow.js";

const report = {
  player_table: [
    { player_id: "1", team: 1, status: "measured", observed_distance_m: 30, avg_speed_kmh: 9, max_speed_kmh: 11, sprints: 0, observed_seconds: 3, coverage_of_clip: 1, missing_by_reason: {} },
    { player_id: "2", team: 2, status: "insufficient_observation", observed_distance_m: null, avg_speed_kmh: null, max_speed_kmh: null, sprints: null, observed_seconds: 0, coverage_of_clip: 0, missing_by_reason: { segment_not_calibrated: 10 } },
    { player_id: "3", team: 2, status: "measured", observed_distance_m: 0, avg_speed_kmh: 0, max_speed_kmh: 0.4, sprints: 0, observed_seconds: 3, coverage_of_clip: 1, missing_by_reason: {} },
  ],
  players: { 1: { jersey_advisory: null } },
  leaderboards: { distance: [{ player_id: "1", team: 1, value: 30 }, { player_id: "3", team: 2, value: 0 }, { player_id: "2", team: 2, value: null }] },
  speed_distance_scatter: [{ player_id: "1", team: 1, observed_distance_m: 30, avg_speed_kmh: 9, max_speed_kmh: 11 }, { player_id: "2", team: 2, observed_distance_m: null, avg_speed_kmh: null }],
  speed_over_time: { players: { 1: { team: 1, t: [0, 0.5, 1], speed_kmh: [8, null, 9] } }, teams: { team_1: { mean_speed_kmh: [8, null, 9] } } },
  trajectories: { players: { 1: { team: 1, points: [{ t: 0, x: 10, y: 10 }, { t: 1, x: 11, y: 10 }, { t: 5, x: 20, y: 30 }] } } },
  pitch: [105, 68], team_heatmaps: { cell_size: 2 },
};

describe("null handling", () => {
  it("never turns a missing value into zero", () => {
    expect(fmt(null)).toBe(MISSING);
    expect(fmt(undefined)).toBe(MISSING);
    expect(fmt(NaN)).toBe(MISSING);
    expect(fmt(0, 1)).toBe("0.0");
    expect(fmtPct(null)).toBe(MISSING);
    expect(isNum(0)).toBe(true);
  });
  it("keeps a measured zero distinct from an unavailable measurement", () => {
    const rows = playerRows(report);
    expect(rows.find((r) => r.id === "3").distance).toBe(0);
    expect(rows.find((r) => r.id === "2").distance).toBeNull();
    expect(measuredPlayers(report).map((p) => p.player_id)).toEqual(["1", "3"]);
  });
  it("leaderboards and scatter exclude unavailable players but keep measured zeros", () => {
    expect(leaderboard(report, "distance").map((e) => e.player_id)).toEqual(["1", "3"]);
    expect(scatterRows(report)).toHaveLength(1);
  });
  it("sorts unavailable values last in both directions", () => {
    const rows = playerRows(report);
    expect(sortByNullable(rows, "distance", true).map((r) => r.id)).toEqual(["1", "3", "2"]);
    expect(sortByNullable(rows, "distance", false).map((r) => r.id)).toEqual(["3", "1", "2"]);
  });
  it("keeps speed gaps as null so lines break", () => {
    const { rows } = speedSeries(report, null);
    expect(rows[1].p1).toBeNull();
    expect(rows[1].team_1).toBeNull();
  });
});

describe("heatmaps and markdown", () => {
  it("builds a heatmap only from samples inside the time range", () => {
    const h = heatmapFromTrajectories(report, { team: 1, tRange: [0, 2], players: null });
    expect(h.samples).toBe(2);
    expect(heatmapFromTrajectories(report, { team: 2, tRange: [0, 2], players: null })).toBeNull();
    expect(heatmapFromTrajectories(report, { team: 1, tRange: [10, 20], players: null })).toBeNull();
  });
  it("escapes HTML and renders tables", () => {
    expect(renderMarkdown("<script>alert(1)</script> text")).not.toContain("<script>");
    expect(renderMarkdown("| a | b |\n|---|---|\n| 1 | 2 |")).toContain("<td>1</td>");
    expect(renderMarkdown("# Title")).toContain("<h1>Title</h1>");
  });
});

describe("pitch landmarks", () => {
  const lm = landmarks(105, 68);
  const at = (label) => lm.find((p) => p.label === label);
  it("places the standard landmarks at their regulation positions", () => {
    expect(at("Left penalty area, far corner")).toMatchObject({ x: 16.5, y: 13.84 });
    expect(at("Right penalty area, near corner on goal line")).toMatchObject({ x: 105, y: 54.16 });
    expect(at("Right goal area, far corner")).toMatchObject({ x: 99.5, y: 24.84 });
    expect(at("Left penalty spot")).toMatchObject({ x: 11, y: 34 });
    expect(at("Left goal, near post")).toMatchObject({ x: 0, y: 37.66 });
    const arc = at("Left penalty arc meets the area, far");
    expect(Math.hypot(arc.x - 11, arc.y - 34)).toBeCloseTo(9.15, 2); // on the arc around the penalty spot
    expect(arc.x).toBe(16.5);
  });
  it("has no duplicate positions and stays inside the pitch", () => {
    const keys = new Set(lm.map((p) => `${p.x},${p.y}`));
    expect(keys.size).toBe(lm.length);
    expect(lm.every((p) => p.x >= 0 && p.x <= 105 && p.y >= 0 && p.y <= 68)).toBe(true);
  });
  it("leaves out areas that do not fit a small pitch", () => {
    const small = landmarks(40, 20);
    expect(small.some((p) => p.label.includes("penalty area"))).toBe(false);
    expect(small.every((p) => p.x >= 0 && p.x <= 40 && p.y >= 0 && p.y <= 20)).toBe(true);
  });
  it("finds the landmark under a click and nothing far from any landmark", () => {
    expect(nearestLandmark(lm, 17.5, 14.5).label).toBe("Left penalty area, far corner");
    expect(nearestLandmark(lm, 30, 34)).toBeNull();
    expect(landmarkAt(lm, [52.5, 34]).label).toBe("Centre spot");
    expect(landmarkAt(lm, [52.5, 30])).toBeNull();
  });
});

describe("calibration wording", () => {
  const preview = (grade, points, inliers = points) => ({ ok: true, assessment: { consistency_grade: grade, points, inliers } });
  it("does not call a fit good before it can be checked", () => {
    expect(fitQuality(null, 2).tone).toBe("slate");
    expect(fitQuality(preview("unassessed", 4), 4).tone).toBe("amber");
    expect(fitQuality(preview("consistent", 8), 8).tone).toBe("green");
    expect(fitQuality(preview("consistent", 8, 7), 8).tone).toBe("amber");
    expect(fitQuality(preview("inconsistent", 8), 8).tone).toBe("red");
    expect(fitQuality({ ok: false, code: "collinear_image_points" }, 4).text).toContain("one line");
  });
  it("warns when a consistent fit covers too little of the pitch", () => {
    const limited = { ok: true, assessment: { consistency_grade: "consistent", points: 6, inliers: 6,
      warnings: ["The pitch points span only 5% of the pitch. Projections away from them are extrapolated."] } };
    expect(fitQuality(limited, 6)).toMatchObject({ tone: "amber", label: "Limited pitch coverage" });
    expect(fitQuality(limited, 6).text).toContain("not used for speed or distance");
  });
});

describe("workflow", () => {
  it("names the next step from what exists", () => {
    expect(workflow({}).next.step).toBe("upload");
    expect(workflow({ video: {} }).next).toMatchObject({ step: "calibrate", to: "/calibration" });
    expect(workflow({ video: { calibrated: true } }).next.step).toBe("analyse");
    expect(workflow({ video: {}, job: { status: "running" } }).state.analyse).toBe("running");
    expect(workflow({ video: {}, job: { status: "failed" } }).state.analyse).toBe("problem");
    const done = { video: {}, job: { status: "succeeded" } };
    expect(workflow({ ...done, report: { calibration: { mode: "uncalibrated" } } }).next.to).toBe("/calibration");
    expect(workflow({ ...done, report: { calibration: { mode: "calibrated" }, has_movement_data: false } }).next.to).toBe("/calibration");
    expect(workflow({ ...done, report: { calibration: { mode: "calibrated" }, has_movement_data: true } }).next.to).toBe("/analytics");
  });
  it("never marks calibration or results done without an analysis", () => {
    const s = workflow({ video: {}, job: { status: "running" }, report: { calibration: { mode: "calibrated" }, has_movement_data: true } }).state;
    expect(s.calibrate).toBe("todo");
    expect(s.results).toBe("todo");
  });
  it("counts a calibration saved before the analysis, until the analysis shows it was not usable", () => {
    expect(workflow({ video: {} }).state.calibrate).toBe("current");
    expect(workflow({ video: { calibrated: true } }).state).toMatchObject({ calibrate: "done", analyse: "current" });
    expect(workflow({ video: { calibrated: true }, job: { status: "running" } }).state.calibrate).toBe("done");
    const unusable = workflow({ video: { calibrated: true }, job: { status: "succeeded" }, report: { calibration: { mode: "uncalibrated" } } });
    expect(unusable.state.calibrate).toBe("current");
    expect(unusable.next.to).toBe("/calibration");
  });
});

describe("trajectory runs", () => {
  it("breaks a path where a player was not measured", () => {
    const pts = [0, 0.2, 0.4, 3.0, 3.2].map((t) => ({ t }));
    expect(splitRuns(pts).map((r) => r.length)).toEqual([3, 2]);
    expect(splitRuns([])).toEqual([]);
  });
});
