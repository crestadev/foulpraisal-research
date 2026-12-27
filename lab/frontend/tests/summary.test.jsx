import { expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { StaticRouter } from "react-router-dom/server";
import { GeometryReview, Player, Summary } from "../src/pages/Overview.jsx";
import { MovementSummary, ShirtCrop } from "../src/pages/PlayerReview.jsx";
import { acceptedShirt, shirtDescription, shirtSummary } from "../src/lib/jersey.js";

const render = (report) => renderToStaticMarkup(<StaticRouter><Summary report={report} /></StaticRouter>);
it("offers a new copy only for current measurements and shows its evidence", () => {
  const props = { report: { has_movement_data: true }, freshness: { report_matches_calibration: true, calibration_hash: "fit" } };
  expect(renderToStaticMarkup(<GeometryReview {...props} />)).toContain("Refine pitch and feet");
  expect(renderToStaticMarkup(<GeometryReview {...props} freshness={{}} />)).toBe("");
  expect(renderToStaticMarkup(<GeometryReview {...props} report={{}} />)).toBe("");
  const geometry = { refined_calibration_hash: "fit", landmarks_by_shot: { 0: [1, 3], 1: [2] }, boot_observations: 40 };
  const copy = renderToStaticMarkup(<GeometryReview {...props} report={{...props.report, geometry}} />);
  expect(copy).toContain("3 pitch landmarks adjusted");
  expect(copy).toContain("40 observations");
  expect(copy).not.toContain("Refine pitch and feet");
    expect(copy).toContain("Correct camera drift");
  });
  it("reports supported camera corrections and does not stack them", () => {
    const renderPan = (pan) => renderToStaticMarkup(<GeometryReview report={{has_movement_data: true, frame_count: 120, pan}}
      freshness={{report_matches_calibration: true}} />);
    const summary = renderPan({ corrected_frames: 95, anchors: 15, before_px: 1.5, after_px: 1.2, skipped_shots: [] });
    expect(summary).toContain("95 of 120 frames");
    expect(summary).toContain("1.50 to 1.20 px");
    expect(summary).not.toContain("Correct camera drift");
    expect(summary).toContain("Refine far touchline");
    const missing = renderPan({ corrected_frames: 0, anchors: 0, skipped_shots: ["0"] });
    expect(missing).toContain("original camera mapping");
    expect(missing).toContain("Changed calibrations");
    expect(missing).not.toContain("Mean line mismatch");
    expect(missing).not.toContain("Refine far touchline");
  });
  it("keeps the touchline evidence distinct from the earlier camera check", () => {
    const renderEdge = (touchline) => renderToStaticMarkup(<GeometryReview
      report={{has_movement_data: true, frame_count: 120, pan: {corrected_frames: 120, anchors: 0, skipped_shots: [], touchline}}}
      freshness={{report_matches_calibration: true}} />);
    const summary = renderEdge({corrected_frames: 80, anchors: 12, band_m: 12, before_px: 1.2, after_px: .3});
    expect(summary).toContain("80 frames within 12 m");
    expect(summary).toContain("1.20 to 0.30 px");
    expect(summary).not.toContain("Refine far touchline");
    const fallback = renderEdge({corrected_frames: 0, anchors: 0});
    expect(fallback).toContain("previous mapping");
    expect(fallback).not.toContain("Mean vertical mismatch");
});
it("shows measured coverage and average speed without inventing missing values", () => {
  const player = { observed_seconds: 5, visible_seconds: 6, avg_speed_kmh: 7.2, observed_distance_m: 10, coverage_of_clip: .5 };
  const summary = renderToStaticMarkup(<MovementSummary player={player} />);
  expect(summary).toContain("7.20 km/h");
  expect(summary).toContain("50.0%");
  expect(summary).toContain("10.00 m");
  expect(renderToStaticMarkup(<MovementSummary player={{}} />)).not.toContain("0.00 km/h");
  expect(renderToStaticMarkup(<MovementSummary player={{ avg_speed_kmh: 0 }} />)).toContain("0.00 km/h");
});

it("uses the original source for close inspection and never reuses a missing box", () => {
  const props = { videoId: "clip", frame: 89, width: 1920, height: 1080 };
  const crop = renderToStaticMarkup(<ShirtCrop {...props} box={[100, 50, 148, 130]} />);
  expect(crop).toContain('viewBox="100 50 48 44"');
  expect(crop).toContain("/api/videos/clip/frame?index=89");
  expect(renderToStaticMarkup(<ShirtCrop {...props} />)).toBe("");
});
it("separates track counts and gap estimates from observed measurements", () => {
  const report = { players: { 1: { status: "measured" } } };
  const html = renderToStaticMarkup(<StaticRouter><Summary report={report} manifest={{ stages: { association: { policy: "lab-2" } } }} /></StaticRouter>);
  expect(html).toContain("Player tracks");
  expect(html).toContain("estimated box");
  expect(render(report)).not.toContain("estimated box");
});
it("explains excluded shared boxes only when the report records them", () => {
  const report = { players: { 1: {} }, motion_coverage: { observations: 10, speeds: 5, distances: 8 } };
  expect(render(report)).not.toContain("Movement excludes");
  report.motion_coverage.identity_uncertain = 2;
  expect(render(report)).toContain("Movement excludes 2 observations");
  report.motion_coverage.feet_occluded = 4;
  expect(render(report)).toContain("4 individual observations");
  expect(render(report)).toContain("foot positions remain uncertain");
});
it("offers a first render on a recalibrated copy only after the measurements are current", () => {
  const show = (current, exists) => renderToStaticMarkup(<Player job={{ id: "copy", status: "succeeded" }}
    video={{ id: "recording" }} freshness={{ report_matches_calibration: current, annotated: { exists, fresh: true } }} />);
  expect(show(true, false)).toContain("Draw annotated video");
  expect(show(false, false)).not.toContain("Draw annotated video");
  expect(show(true, true)).not.toContain("Draw annotated video");
  expect(show(true, true)).toContain("/api/jobs/copy/annotated");
});

const jersey = { thresholds: { low: 0.35, high: 0.6 } };
const players = {
  1: { status: "measured", jersey_advisory: { status: "unreadable", confidence: 0.2, frame_budget: 5 } },
  2: { status: "insufficient_observation", jersey_advisory: { status: "abstain", candidate_number: 92, confidence: 0.52 } },
};

it("explains withheld shirts separately from frame coverage", () => {
  const html = render({ jersey, players, motion_coverage: { observations: 20, speeds: 11, distances: 18 } });
  for (const text of ["0 of 2", "5 frames", "1 below 35%", "1 abstention", "Highest score 52.0%",
    "Acceptance cutoff 60%", "1 of 2 tracks measured", "Speed 55.0%", "Distance 90.0%"]) expect(html).toContain(text);
  expect(html).not.toContain("~92");
  expect(shirtDescription(players[2].jersey_advisory, jersey.thresholds)).toContain("reader abstained");
  expect(shirtDescription(players[2].jersey_advisory, jersey.thresholds)).not.toContain("92");
});

it("keeps missing crops separate and only shows accepted numbers", () => {
  const accepted = { status: "number", number: 17, confidence: 0.6 };
  const result = shirtSummary({ jersey, players: { ...players, 3: {}, 4: { jersey_advisory: accepted } } });
  expect(result).toMatchObject({ accepted: 1, unavailable: 1, unreadable: 1, abstain: 1, best: 0.6, total: 4 });
  expect(shirtDescription(accepted, jersey.thresholds)).toContain("~17");
  expect(acceptedShirt({ ...accepted, status: "abstain" })).toBeNull();
  for (const number of [0, 1.5, 100, true, "24", null]) expect(acceptedShirt({ ...accepted, number })).toBeNull();
});

it("explains old calibration gaps without inventing percentages or shirt readings", () => {
  const html = render({ jersey: { status: "not_run" }, players: { 1: { missing_by_reason: { extrapolated: 14 } } } });
  expect(html).toContain("14 observations fell outside");
  expect(html).toContain("shirt reader was off");
  expect(html).not.toContain("Speed 0.0%");
  expect(html).not.toContain("NaN");
});

it("separates visual votes and review links from the registered classifier", () => {
  const r = { mode: "visible_digits", status: "number", number: 51, votes: 12, support: 9, evidence_frames: [21, 52] };
  const conflict = { ...r, status: "abstain", number: null, reason: "team_conflict", evidence_frames: [] };
  const html = render({ jersey: { ...jersey, advisory_budget: "visible_digits", reference_budget: "5" },
    players: { 3: { jersey_advisory: r, jersey_reference: players[1].jersey_advisory }, 4: { jersey_advisory: conflict } } });
  for (const text of ["1 of 2", "Visible digits", "T3 · ~51", "9/12 votes", "/review?track=3&amp;frame=21",
    "Classifier reference", "0 of 2 accepted at 60%"]) expect(html).toContain(text);
  expect(html).not.toContain("Highest score");
  expect(html).not.toContain("/review?track=4");
  expect(shirtDescription(r, jersey.thresholds)).not.toContain("%");
  expect(shirtDescription(conflict, jersey.thresholds)).toContain("duplicate");
});
