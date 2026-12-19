import { afterEach, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { StaticRouter } from "react-router-dom/server";
import { LabProvider } from "../src/context/LabContext.jsx";
import { EvaluationReport } from "../src/components/SpottingEvaluation.jsx";
import Fouls from "../src/pages/Fouls.jsx";
import { api } from "../src/lib/api.js";
import { availableRecordings, cohortTemplate, readCohort } from "../src/lib/evaluation.js";

const video = { id: "aaaaaaaaaaaa", source_kind: "user_upload", sha256: "f".repeat(64), frames: 135000, authorisation_acknowledged: true };
const parsed = () => {
  const body = cohortTemplate([video]);
  Object.assign(body, { cohort_id: "test", split_audit_ref: "generated", authorised: true, match_disjoint_verified: true, blinded_complete_annotations: true });
  Object.assign(body.matches[0], { match_id: "game", source_ref: "source", annotation_ref: "test", permission_ref: "fixture",
    halves: [{ start_s: 0, end_s: 2700 }, { start_s: 3600, end_s: 6300 }], events: [] });
  return body;
};
const primary = { precision: null, recall: 0, f1: 0, false_alerts_per_hour: 0, seconds: 5400, tp: 0, fp: 0, fn: 1, excluded_alerts: 2, mean_abs_error_s: null };
const report = {
  evaluation_id: "bbbbbbbbbbbb", registration: { title: "Fixture", cohort_sha256: "5".repeat(64) },
  protocol: { primary_tolerance_s: 3, id: "full-match-001" }, primary, matches: [{ match_id: "game", ...primary }],
  sensitivity: [1, 5].map((tolerance_s) => ({ tolerance_s, ...primary })), intervals: null, recordings: [],
  ledger: [{ match_id: "game", half: 1, outcome: "FN", reference_s: 123.2, alert_s: null, delta_s: null }],
};
const renderReport = (data) => renderToStaticMarkup(createElement(EvaluationReport, { report: data }));
afterEach(() => vi.unstubAllGlobals());

it("keeps the cohort template unsigned and unlabelled", () => {
  const body = cohortTemplate([video]);
  expect(body.authorised || body.match_disjoint_verified || body.blinded_complete_annotations).toBe(false);
  expect(body.matches[0]).toMatchObject({ video_id: video.id, sha256: video.sha256, events: null });
  expect(() => readCohort(JSON.stringify(body), [video])).toThrow();
});

it("excludes previously scored hashes, demos, short clips and duplicate uploads", () => {
  const alias = { ...video, id: "second" };
  const sources = [video, alias, { ...video, source_kind: "synthetic_demo", sha256: "other" }, { ...video, frames: 900, sha256: "short" }];
  expect(availableRecordings(sources, [])).toEqual([video]);
  for (const job of [{ type: "foul_scan", video_id: alias.id }, { type: "foul", config: { views: [{ video_id: alias.id }] } },
    { type: "foul_evaluation", config: { matches: [{ sha256: video.sha256 }] } }]) {
    expect(availableRecordings(sources, [job])).toEqual([]);
  }
});

it("accepts explicitly empty events while rejecting missing references, unknown bytes and invalid JSON", () => {
  const body = parsed();
  expect(readCohort(JSON.stringify(body), [video])).toEqual(body);
  expect(() => readCohort("?", [video])).toThrow();
  expect(() => readCohort(JSON.stringify(body), [{ ...video, sha256: "other" }])).toThrow();
  delete body.matches[0].events;
  expect(() => readCohort(JSON.stringify(body), [video])).toThrow();
});

it("requires blind annotation and a split evidence reference", () => {
  for (const change of [{ blinded_complete_annotations: false }, { split_audit_ref: "" }, { authorised: "true" }])
    expect(() => readCohort(JSON.stringify({ ...parsed(), ...change }), [video])).toThrow();
});

it("uses a separate cohort endpoint and sends no decision settings", async () => {
  const fetch = vi.fn(async () => ({ ok: true, json: async () => ({ id: "job" }) }));
  vi.stubGlobal("fetch", fetch);
  await api.submitEvaluation(parsed());
  const [url, options] = fetch.mock.calls[0];
  expect(url).toBe("/api/evaluations");
  expect(options.method).toBe("POST");
  expect(JSON.parse(options.body)).toEqual(parsed());
});

it("opens the independent workflow without displaying a scan or incident form", () => {
  vi.stubGlobal("localStorage", { getItem: () => null });
  const html = renderToStaticMarkup(createElement(StaticRouter, { location: "/fouls?mode=evaluation" },
    createElement(LabProvider, null, createElement(Fouls))));
  expect(html).toContain("Register blinded annotations");
  expect(html).toContain("No unused match recordings");
  expect(html).toContain("Lock cohort and evaluate");
  expect(html).not.toContain("Scan full recording");
});

it("distinguishes a missing metric from zero and shows misses, exclusions and private exports", () => {
  const html = renderReport(report);
  for (const text of ["Between-match intervals unavailable", "—", "0.0%", "2 outside play", "00:02:03.200", "Missed",
    "±3 s primary", "All · ±1 s", "All · ±5 s", "/export/matches", "/export/events", "?download=true"]) expect(html).toContain(text);
  expect(html).not.toMatch(/NaN|Infinity/);
});

it("shows the number of defined draws for every interval", () => {
  const intervals = Object.fromEntries(["precision", "recall", "f1", "false_alerts_per_hour"].map((key) => [key, { bounds: [0, 1], valid_draws: 950 }]));
  const html = renderReport({ ...report, intervals, matches: [...report.matches, { ...primary, match_id: "game2" }] });
  expect(html.match(/950 valid draws/g)).toHaveLength(4);
  expect(html).toContain("95% intervals resample whole matches");
});
