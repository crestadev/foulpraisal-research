import { describe, expect, it } from "vitest";
import { fmt, fmtPct, sortByNullable, MISSING, isNum } from "../src/lib/format.js";
import { heatmapFromTrajectories, leaderboard, measuredPlayers, playerRows, scatterRows, speedSeries } from "../src/lib/adapters.js";
import { renderMarkdown } from "../src/lib/markdown.jsx";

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
