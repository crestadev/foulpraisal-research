import { expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { createElement } from "react";
import { StaticRouter } from "react-router-dom/server";
import { LabProvider } from "../src/context/LabContext.jsx";
import Fouls from "../src/pages/Fouls.jsx";
import { displayScore, uploadViews, viewError, viewFor } from "../src/lib/incidents.js";
import { api } from "../src/lib/api.js";
import { selectedAnalysis } from "../src/lib/workflow.js";

const a = { id: "a", frames: 5000, fps: 25, sha256: "a" };
const b = { id: "b", frames: 75, fps: 25, sha256: "b" };
const demo = { ...b, id: "demo", source_kind: "synthetic_demo", sha256: "demo" };

it("checks permission and capacity before uploading multiple clips in selection order", async () => {
  const send = vi.spyOn(api, "upload").mockResolvedValueOnce(a).mockResolvedValueOnce(b);
  const progress = vi.fn();
  try {
    await expect(uploadViews(["a", "b"], false, 0, progress)).rejects.toThrow(/permission/);
    await expect(uploadViews(["a", "b"], true, 3, progress)).rejects.toThrow(/four/);
    expect(send).not.toHaveBeenCalled();
    const result = await uploadViews(["a", "b"], true, 2, progress);
    expect(result.added).toEqual([viewFor(a), viewFor(b)]);
    expect(send.mock.calls.map(([file, authorised]) => [file, authorised])).toEqual([["a", true], ["b", true]]);
    expect(progress).toHaveBeenLastCalledWith(.5);
  } finally { send.mockRestore(); }
});

it("reports a failed second upload without losing the first view", async () => {
  const error = new Error("Unreadable view");
  const send = vi.spyOn(api, "upload").mockResolvedValueOnce(b).mockRejectedValueOnce(error);
  try {
    expect(await uploadViews(["b", "bad"], true, 0, vi.fn())).toEqual({ added: [viewFor(b)], error });
  } finally { send.mockRestore(); }
});

it("preserves an inclusive window at either end of a source video", () => {
  expect(viewFor(a, 4)).toEqual({ video_id: "a", start: 0, end: 99 });
  expect(viewFor(a, 1200)).toEqual({ video_id: "a", start: 1150, end: 1249 });
  expect(viewFor(a, 4999)).toEqual({ video_id: "a", start: 4900, end: 4999 });
  expect(viewFor(b, 20)).toEqual(viewFor(b));
});

it("requires explicit trimming of long videos and validates each selected view", () => {
  expect(viewError([viewFor(a)], [a])).toMatch(/900/);
  expect(viewError([viewFor(a, 1200), viewFor(b)], [a, b])).toBeNull();
  for (const [start, end] of [[0, 14], [0, 75], [-1, 17], ["", 17], [4.5, 27]]) {
    expect(viewError([{ video_id: b.id, start, end }], [b])).toMatch(/16/);
  }
  expect(viewError([{ video_id: b.id, start: 0, end: 15 }], [b])).toBeNull();
});

it("keeps demos separate and refuses copies under different ids", () => {
  const copy = { ...b, id: "copy" };
  expect(viewError([viewFor(b), viewFor(copy)], [b, copy])).toMatch(/Duplicate/);
  expect(viewError([viewFor(b), viewFor(demo)], [b, demo])).toMatch(/demo/);
  expect(viewError([viewFor(demo)], [demo])).toBeNull();
  expect(viewError([viewFor(b)], [])).toMatch(/unavailable/);
});

it("avoids displaying a rounded threshold tie on either side of 0.5", () => {
  expect(displayScore(.49998)).toBe("<0.500");
  expect(displayScore(.5)).toBe("0.500");
  expect(displayScore(.50001)).toBe(">0.500");
});

it("never replaces an active tracking analysis with a successful foul job", () => {
  const match = { type: "analysis", status: "succeeded", id: "match", video_id: "a" };
  const incident = { ...match, id: "foul", type: "foul" };
  expect(selectedAnalysis([incident, match], "a", "foul")).toEqual(match);
  expect(selectedAnalysis([incident], "a", null)).toBeNull();
});

it("opens incident review without a selected match or tracking results", () => {
  vi.stubGlobal("localStorage", { getItem: () => null });
  try {
    const html = renderToStaticMarkup(createElement(StaticRouter, { location: "/fouls" }, createElement(LabProvider, {}, createElement(Fouls))));
    expect(html).toContain("Upload camera clips");
    expect(html).toContain("Incident history");
    expect(html).toContain("Score incident");
  } finally { vi.unstubAllGlobals(); }
});
