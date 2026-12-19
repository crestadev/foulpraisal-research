import { afterEach, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { StaticRouter } from "react-router-dom/server";
import { LabProvider } from "../src/context/LabContext.jsx";
import { ScanReport } from "../src/components/MatchScanResult.jsx";
import Fouls from "../src/pages/Fouls.jsx";
import { api } from "../src/lib/api.js";
import { matchClock, orderedRows, reviewUrl, reviewWindow, scanSelection, timelineBins } from "../src/lib/scans.js";
import { selectedAnalysis } from "../src/lib/workflow.js";

const row = (index, score, rank = null) => ({
  index, foul_score: score, rank, time_s: 1.5 + 1.5 * index, start_s: 1.5 * index, end_s: 3 + 1.5 * index,
  start: 30 * index, end: 30 * index + 59, reason: rank ? "candidate" : "below_threshold",
  heads: [42, 123, 3407, 7].map((seed) => ({ seed, score })), samples: [30 * index, 30 * index + 59],
});
const windows = Array.from({ length: 10 }, (_, i) => i === 1 ? row(i, .72, 2) : i === 8 ? row(i, .8, 1) : row(i, .2));
const scan = {
  windows, scan_id: "aaaaaaaabbbb", video_id: "bbbbbbbbcccc", candidate_indices: [8, 1], elapsed_s: 3.6,
  coverage: { duration_s: 16.5, frames: 330, covered_frames: 330, skipped: [], gaps: [] }, rule: { gap_s: .5 },
};
const render = (node) => renderToStaticMarkup(createElement(StaticRouter, { location: "/fouls?mode=scan" }, node));
afterEach(() => vi.unstubAllGlobals());

it("keeps elapsed hours and milliseconds including carries around a minute", () => {
  expect(matchClock(5400.42)).toBe("01:30:00.420");
  expect(matchClock(59.9998)).toBe("00:01:00.000");
});

it("supports ranked, chronological and exhaustive review without reordering the stored scan", () => {
  expect(orderedRows(scan, "rank").map((r) => r.index)).toEqual([8, 1]);
  expect(orderedRows(scan, "time").map((r) => r.index)).toEqual([1, 8]);
  expect(orderedRows(scan, "all").map((r) => r.index)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  expect(orderedRows({ ...scan, candidate_indices: [] }, "rank")).toEqual([]);
});

it("retains local maxima and gaps when drawing long matches", () => {
  const rows = Array.from({ length: 3599 }, (_, i) => row(i, i === 181 ? .99 : .22));
  const bins = timelineBins(rows, 5400);
  expect(bins).toHaveLength(180);
  expect(bins[9].index).toBe(181);
  expect(timelineBins(windows, 60, 8).at(-1)).toBeNull();
});

it("restores a reviewed window and sort order and handles invalid links", () => {
  const select = (query) => scanSelection(scan, new URLSearchParams(query));
  expect(select("")).toEqual({ index: 8, mode: "rank" });
  expect(select("window=1&order=time")).toEqual({ index: 1, mode: "time" });
  expect(select("window=0&order=rank")).toEqual({ index: 0, mode: "all" });
  expect(select("window=5&order=all")).toEqual({ index: 5, mode: "all" });
  expect(select("window=42&order=bad")).toEqual({ index: 8, mode: "rank" });
});

it("hands the exact inclusive window to manual review even at frame zero", () => {
  const video = { id: scan.video_id, frames: 330 };
  for (const item of windows) {
    const url = new URL(reviewUrl(video.id, item), "http://localhost");
    expect(reviewWindow(video, url.searchParams)).toEqual({ video_id: video.id, start: item.start, end: item.end });
  }
  expect(reviewWindow(video, new URLSearchParams("start=0&end=330"))).toBeNull();
  expect(reviewWindow(video, new URLSearchParams("start=-1&end=30"))).toBeNull();
});

it("uses a streamed body with explicit authorisation for a match file", async () => {
  const file = { name: "Match 1.mp4" };
  const sent = [];
  vi.stubGlobal("XMLHttpRequest", class {
    upload = {};
    open(method, path) { sent.push(method, path); }
    setRequestHeader(key, value) { sent.push([key, value]); }
    send(body) { sent.push(body); this.status = 201; this.responseText = '{"id":"abc"}'; this.onload(); }
  });
  expect(await api.upload(file, true, undefined, true)).toEqual({ id: "abc" });
  expect(sent).toEqual(["PUT", "/api/videos/match", ["X-Video-Name", "Match%201.mp4"], ["X-Authorised", "true"], file]);
});

it("opens a scan without a match analysis or a loaded private model", () => {
  vi.stubGlobal("localStorage", { getItem: () => null });
  const html = render(createElement(LabProvider, {}, createElement(Fouls)));
  expect(html).toContain("Upload match");
  expect(html).toContain("Scan history");
  expect(html).toContain("Scan full recording");
  expect(html).not.toContain("Upload camera clips");
  expect(selectedAnalysis([{ type: "foul_scan", status: "succeeded", id: "s" }], null, "s")).toBeNull();
});

it("renders the top proposal with a short preview, score evidence and download links", () => {
  const html = render(createElement(ScanReport, { scan }));
  expect(html).toContain("Candidate #1");
  expect(html).toContain("00:00:13.500");
  expect(html).toContain("/windows/8/preview");
  expect(html).toContain("/export/candidates");
  expect(html).toContain("/export/windows");
  expect(html).toContain("start=240&amp;end=299");
});

it("shows the full timeline and no negative match verdict for an empty shortlist", () => {
  const empty = { ...scan, candidate_indices: [], windows: [row(0, .12)] };
  const html = render(createElement(ScanReport, { scan: empty }));
  expect(html).toContain("Fouls could still be present");
  expect(html).toContain("/windows/0/preview");
  const demo = render(createElement(ScanReport, { scan: { ...empty, synthetic: true } }));
  expect(demo).not.toContain("Review incident and add angles");
});
