import { viewError } from "./incidents.js";

export function matchClock(seconds) {
  const ms = Math.round(seconds * 1000);
  const two = (v) => String(Math.floor(v)).padStart(2, "0");
  return `${two(ms / 3600000)}:${two(ms / 60000 % 60)}:${two(ms / 1000 % 60)}.${String(ms % 1000).padStart(3, "0")}`;
}

export function reviewUrl(video, row) {
  return `/fouls?${new URLSearchParams({ video, start: row.start, end: row.end })}`;
}

export function reviewWindow(video, params) {
  if (!video || !params.get("start") || !params.get("end")) return null;
  const view = { video_id: video.id, start: Number(params.get("start")), end: Number(params.get("end")) };
  return viewError([view], [video]) ? null : view;
}

// Keep peaks visible without mounting thousands of bars or joining gaps with invented scores.
export function timelineBins(windows, duration, count = 180) {
  const bins = Array(Math.min(count, windows.length)).fill(null);
  for (const row of windows) {
    const bin = Math.min(bins.length - 1, Math.floor(row.time_s / duration * bins.length));
    if (!bins[bin] || bins[bin].foul_score < row.foul_score) bins[bin] = row;
  }
  return bins;
}

export function orderedRows(scan, mode) {
  if (mode === "rank") return scan.candidate_indices.map((i) => scan.windows[i]);
  return mode === "time" ? scan.windows.filter((w) => w.rank != null) : scan.windows;
}

export function scanSelection(scan, params) {
  const raw = params.get("window");
  const row = raw && /^\d+$/.test(raw) ? scan.windows[Number(raw)] : null;
  const all = params.get("order") === "all" || !scan.candidate_indices.length || (row && !row.rank);
  const mode = all ? "all" : params.get("order") === "time" ? "time" : "rank";
  return { mode, index: row?.index ?? orderedRows(scan, mode)[0].index };
}

export const REASONS = {
  candidate: "Review candidate",
  below_threshold: "Below 0.50",
  low_contrast: "Small rise above nearby play",
  insufficient_context: "Too little nearby play",
  not_peak: "A stronger or earlier peak is close",
  nearby_peak: "Grouped with a nearby peak",
  synthetic: "Synthetic check only",
};
