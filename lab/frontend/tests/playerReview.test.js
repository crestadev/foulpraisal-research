import { expect, it } from "vitest";
import { frameAt, splitObservations, gaps, reviewLink } from "../src/lib/playerReview.js";

it("uses recorded times for frame selection and clamps to the clip", () => {
  const times = [0, 0.032, 0.22, 0.25];
  expect([-1, 0.032, 0.20, 0.22, 12].map((t) => frameAt(times, t))).toEqual([0, 1, 1, 2, 3]);
  expect(reviewLink("5", 0)).toBe("/review?track=5&frame=0");
});

it("breaks lines at missing measurements, discontinuities and cuts while retaining zero", () => {
  const row = { speed: 0, distance: 2, run: 1, shot: 0 };
  const samples = [row, row, null, row, { ...row, run: 2 }, { ...row, run: 2, shot: 1 }, { ...row, speed: null }];
  expect(splitObservations(samples, "speed").map((line) => line.map((p) => p.i))).toEqual([[0, 1], [3], [4], [5]]);
  expect(splitObservations(samples, "distance").at(-1)[0].i).toBe(6);
});

it("groups adjacent gaps with the same reason without conflating track loss and camera failure", () => {
  expect(gaps([null, null, { reason: "camera_unreliable" }, { speed: 0 }, null])).toEqual([
    { start: 0, end: 1, reason: "absent" }, { start: 2, end: 2, reason: "camera_unreliable" }, { start: 4, end: 4, reason: "absent" },
  ]);
});
