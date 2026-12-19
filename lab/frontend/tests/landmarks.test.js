import { expect, it } from "vitest";
import { calibrationBody, restorePoints } from "../src/lib/landmarks.js";

it("round-trips source frames after analysis without moving the points to the preview frame", () => {
  const data = { image_points: [[10, 30], [70, 80]], pitch_points: [[0, 0], [105, 0]], frame_indices: [0, 25], court_length: 105, court_width: 68 };
  const points = restorePoints(data, 32);
  expect(calibrationBody(points, { L: 105, W: 68 }, 50, false)).toEqual(data);
  expect(() => calibrationBody(points, {}, 0, true)).toThrow(/one frame/);
});

it("keeps legacy single-frame landmarks at their recorded frame", () => {
  const points = restorePoints({ frame_index: 5, image_points: [[1, 2]], pitch_points: [[0, 0]] }, 22);
  expect(calibrationBody(points, {}, 12, true).frame_index).toBe(5);
  expect(calibrationBody(points, {}, 12, false).frame_indices).toEqual([5]);
});
