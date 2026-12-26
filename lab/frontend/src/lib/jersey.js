import { fmtFraction, isNum } from "./format.js";

export function acceptedShirt(reading) {
  const n = reading?.number;
  return reading?.status === "number" && Number.isInteger(n) && n >= 1 && n <= 99 ? n : null;
}

export function shirtSummary(report) {
  const readings = Object.values(report.players ?? {}).map((p) => p.jersey_advisory);
  if (report.jersey?.status === "not_run" || (!report.jersey && !readings.some(Boolean))) return null;
  const counts = { accepted: 0, unreadable: 0, abstain: 0, unavailable: 0 };
  let best = null;
  for (const r of readings) {
    if (acceptedShirt(r) !== null) counts.accepted++;
    else if (r?.status === "unreadable") counts.unreadable++;
    else if (r?.status === "abstain") counts.abstain++;
    else { counts.unavailable++; continue; }
    if (isNum(r.confidence) && (best === null || r.confidence > best)) best = r.confidence;
  }
  const budget = report.jersey?.advisory_budget ?? readings.find((r) => r?.frame_budget)?.frame_budget;
  const { low, high } = report.jersey?.thresholds ?? {};
  return { ...counts, total: readings.length, best, budget, low, high };
}

export function shirtDescription(reading, thresholds) {
  const shirt = acceptedShirt(reading);
  if (reading?.mode === "visible_digits") {
    if (shirt !== null) return `Suggested shirt number ~${shirt} · ${reading.support} of ${reading.votes} votes`;
    const reason = { single_burst: "matches too close in time", competing_numbers: "conflicting digits",
      team_conflict: "duplicate on simultaneous teammates", too_few_matches: "too few clear matches" };
    return `No shirt suggestion · ${reason[reading.reason] ?? "insufficient evidence"}`;
  }
  const label = shirt !== null ? `Suggested shirt number ~${shirt}`
    : reading?.status === "unreadable" ? "No number accepted · low confidence"
    : reading?.status === "abstain" ? "No number accepted · reader abstained" : "No shirt reading available";
  return [label, isNum(reading?.confidence) && `score ${fmtFraction(reading.confidence, 1)}`,
    isNum(thresholds?.high) && `cutoff ${fmtFraction(thresholds.high)}`].filter(Boolean).join(" · ");
}

export function preferredBudget(arms) {
  return ["5", "1", "25", "full"].find((key) => arms?.[key]);
}

export function budgetLabel(budget) {
  if (budget === "visible_digits") return "Visible digits · experimental";
  if (budget === "full") return "Full tracklet";
  return budget ? `${budget} ${String(budget) === "1" ? "frame" : "frames"}` : "No budget";
}

export function comparisonSummary(result, budget) {
  // Old exports can have empty pair tables. Never infer unanimity from a missing count.
  const data = result.comparisons?.[budget] ?? (result.frame_budget_for_comparison === budget ? result : {});
  const pairs = Object.entries(data.pairwise_agreement ?? {});
  const disagreements = data.disagreements ?? [];
  const compared = data.compared_tracks;
  const available = pairs.some(([, pair]) => pair.tracks > 0);
  const message = !available ? "No comparison available" :
    compared == null ? "See the saved pair counts below." :
      `${disagreements.length} of ${compared} tracks differed in candidate or decision across available readers.`;
  return { pairs, disagreements, message };
}
