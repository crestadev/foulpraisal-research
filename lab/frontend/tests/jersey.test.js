import { expect, it } from "vitest";
import { comparisonSummary, preferredBudget } from "../src/lib/jersey.js";

it("uses the requested frame budget even when five frames were not selected", () => {
  expect(preferredBudget({ 25: {}, 1: {} })).toBe("1");
  expect(preferredBudget({ full: {} })).toBe("full");
  expect(preferredBudget({ 1: {}, 5: {} })).toBe("5");
  const pairwise_agreement = { "A vs B": { tracks: 8 } };
  const comparisons = { 1: { compared_tracks: 8, pairwise_agreement, disagreements: [{ track_id: 2 }] }, 25: { compared_tracks: 8, pairwise_agreement, disagreements: [] } };
  expect(comparisonSummary({ comparisons }, "1").message).toContain("1 of 8");
  expect(comparisonSummary({ comparisons }, "25").message).toContain("0 of 8");
});

it("never claims agreement for missing comparisons or zero pairs", () => {
  const legacy = { frame_budget_for_comparison: null, disagreements: [], pairwise_agreement: {} };
  expect(comparisonSummary(legacy, "1").message).toBe("No comparison available");
  const comparisons = { full: { pairwise_agreement: { "A vs B": { tracks: 0 } } } };
  expect(comparisonSummary({ comparisons }, "full").message).toBe("No comparison available");
});
