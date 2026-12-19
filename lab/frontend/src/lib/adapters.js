import { isNum } from "./format.js";

// Adapters from the report contract to chart rows. Nothing here converts null to zero.

export const measuredPlayers = (report) => (report?.player_table || []).filter((p) => p.status === "measured");

export function playerRows(report) {
  return (report?.player_table || []).map((p) => ({
    id: p.player_id,
    team: p.team,
    status: p.status,
    distance: p.observed_distance_m,
    avg_speed: p.avg_speed_kmh,
    max_speed: p.max_speed_kmh,
    sprints: p.sprints,
    observed_seconds: p.observed_seconds,
    coverage: p.coverage_of_clip,
    seen: p.visible_seconds ?? (isNum(p.detections) && report.timing?.fps ? p.detections / report.timing.fps : null),
    missing: p.missing_by_reason || {},
    jersey: report.players?.[p.player_id]?.jersey_advisory || null,
  }));
}

export function leaderboard(report, key) {
  return (report?.leaderboards?.[key] || []).filter((e) => isNum(e.value));
}

export function scatterRows(report) {
  return (report?.speed_distance_scatter || [])
    .filter((p) => isNum(p.observed_distance_m) && isNum(p.avg_speed_kmh))
    .map((p) => ({ x: p.observed_distance_m, y: p.avg_speed_kmh, max: p.max_speed_kmh, id: p.player_id, team: p.team }));
}

// Speed over time keeps gaps as null so the line breaks instead of dropping to zero.
export function speedSeries(report, ids) {
  const sot = report?.speed_over_time;
  if (!sot) return { rows: [], keys: [] };
  const players = Object.entries(sot.players || {}).filter(([id]) => !ids || ids.includes(id));
  const grid = players[0]?.[1]?.t || [];
  const rows = grid.map((t, i) => {
    const row = { t };
    players.forEach(([id, s]) => { row[`p${id}`] = isNum(s.speed_kmh[i]) ? s.speed_kmh[i] : null; });
    Object.entries(sot.teams || {}).forEach(([team, s]) => { row[team] = isNum(s.mean_speed_kmh[i]) ? s.mean_speed_kmh[i] : null; });
    return row;
  });
  return { rows, keys: players.map(([id, s]) => ({ key: `p${id}`, id, team: s.team })) };
}

// Aggregates missing-data reasons across players, for the coverage panel.
export function missingSummary(report) {
  const totals = {};
  (report?.player_table || []).forEach((p) => Object.entries(p.missing_by_reason || {}).forEach(([k, v]) => { totals[k] = (totals[k] || 0) + v; }));
  return totals;
}

// Breaks a track into runs so that no line is drawn across a stretch without measured positions.
export function splitRuns(points, maxGap = 1.0) {
  const out = [];
  points.forEach((p, i) => { if (!i || p.t - points[i - 1].t > maxGap) out.push([]); out[out.length - 1].push(p); });
  return out;
}

// Heatmap grid built from sampled trajectory points inside a time range. Returns null when no point qualifies.
export function heatmapFromTrajectories(report, { team, tRange, players }) {
  const traj = report?.trajectories?.players || {};
  const [length, width] = report?.pitch || [105, 68];
  const cell = report?.team_heatmaps?.cell_size || 2;
  const cols = Math.ceil(length / cell);
  const rows = Math.ceil(width / cell);
  const grid = Array.from({ length: rows }, () => Array(cols).fill(0));
  let n = 0;
  Object.entries(traj).forEach(([id, tr]) => {
    if (team && tr.team !== team) return;
    if (players && !players.includes(id)) return;
    tr.points.forEach((p) => {
      if (tRange && (p.t < tRange[0] || p.t > tRange[1])) return;
      grid[Math.min(Math.floor(p.y / cell), rows - 1)][Math.min(Math.floor(p.x / cell), cols - 1)] += 1;
      n += 1;
    });
  });
  if (!n) return null;
  const max = Math.max(...grid.flat());
  return { grid: grid.map((r) => r.map((v) => v / max)), samples: n, cell, rows, cols };
}
