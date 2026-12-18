import { expect, it } from "vitest";
import { redrawLayers, selectedAnalysis } from "../src/lib/workflow.js";

it("preserves the latest chosen layers including an empty selection", () => {
  const job = { config: { layers: ["pitch", "ids"] } };
  expect(redrawLayers(null, job)).toEqual(["pitch", "ids"]);
  expect(redrawLayers({ annotated: { layers: ["pitch"] } }, job)).toEqual(["pitch"]);
  expect(redrawLayers({ annotated: { layers: [] } }, job)).toEqual([]);
});

it("only selects a finished analysis belonging to the chosen video", () => {
  const job = { id: "A", video_id: "one", status: "succeeded", type: "analysis" };
  const jobs = [job, { ...job, id: "B", video_id: "two" }, { ...job, id: "C", type: "experiment" }];
  expect(selectedAnalysis(jobs, "two", "A").id).toBe("B");
  expect(selectedAnalysis(jobs, "three", "A")).toBeNull();
  expect(selectedAnalysis(jobs, "one", "C")).toEqual(job);
});
