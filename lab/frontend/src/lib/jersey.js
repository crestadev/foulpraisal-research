export function preferredBudget(arms) {
  return ["5", "1", "25", "full"].find((key) => arms?.[key]);
}

export function budgetLabel(budget) {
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
