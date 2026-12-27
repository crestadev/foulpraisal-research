import { expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { TrackRole } from "../src/pages/Inspector.jsx";

const render = track => renderToStaticMarkup(<TrackRole track={track} />);

it("keeps the frame label visible when the track role disagrees", () => {
  const view = render({ track_class: "referee", frame_class: "player",
    primary_votes: { player: 45, referee: 30 }, role_reason: "repeated_referee_support" });
  expect(view).toContain("referee");
  expect(view).toContain("Frame · player");
  expect(view).toContain("45 player, 30 referee");
  expect(view).toContain("separate time windows");
});

it("shows which official fragments support a role without claiming one identity", () => {
  const view = render({ track_class: "referee", frame_class: "player",
    primary_votes: { player: 5 }, supporting_official_tracks: [7, 8] });
  expect(view).toContain("Matching official tracks #7, #8");
  expect(view).toContain("IDs remain separate");
});

it("can read older jobs with no vote record", () => {
  expect(render({ track_class: "player", frame_class: "player" })).toBe("player");
  expect(render({ track_class: "player", frame_class: "referee" })).toContain("Frame · referee");
});
