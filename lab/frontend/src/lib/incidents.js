import { api } from "./api.js";

// Keep completed views if a later upload fails. Never run inference from a partial batch automatically.
export async function uploadViews(files, authorised, existing, onProgress) {
  if (!authorised) throw new Error("Confirm permission to process the clips before uploading.");
  if (files.length + existing > 4) throw new Error("Select up to four views in total.");
  const added = [];
  try {
    for (const file of files) {
      const i = added.length;
      onProgress(i / files.length);
      const video = await api.upload(file, authorised, (p) => onProgress((i + p) / files.length));
      added.push(viewFor(video));
    }
    return { added };
  } catch (error) { return { added, error }; }
}

// Windows are inclusive decoded frame numbers. FPS is only a guide for the initial window.
export function viewFor(video, anchor = null) {
  const last = video.frames - 1;
  const view = { video_id: video.id, start: 0, end: last };
  if (anchor == null || !Number.isInteger(anchor) || anchor < 0 || anchor > last) return view;
  const length = Math.min(video.frames, 900, Math.max(16, Math.round(4 * (video.fps || 25))));
  const start = Math.max(0, Math.min(anchor - Math.floor(length / 2), video.frames - length));
  return { ...view, start, end: start + length - 1 };
}

export function viewError(views, videos, model) {
  if (!views.length) return "Choose at least one camera view.";
  if (views.length > 4) return "Use up to four camera views.";
  const seen = new Set();
  const min = model?.min_frames ?? 16, max = model?.max_frames ?? 900;
  for (const [index, { video_id, start, end }] of views.entries()) {
    const video = videos.find((v) => v.id === video_id);
    if (!video) return "A selected video is unavailable.";
    if (seen.has(video.sha256)) return "Duplicate footage. Choose a different camera angle.";
    seen.add(video.sha256);
    if (views.length > 1 && video.source_kind === "synthetic_demo") return "Use the demo clip on its own.";
    if (![start, end].every(Number.isInteger) || start < 0 || end >= video.frames || end - start + 1 < min || end - start + 1 > max)
      return `View ${index + 1} needs ${min} to ${max} consecutive frames within this video.`;
  }
  return null;
}

export function displayScore(value) {
  // A rounded-down or rounded-up 0.500 must not contradict the server's full precision decision.
  if (value !== 0.5 && value.toFixed(3) === "0.500") return value < 0.5 ? "<0.500" : ">0.500";
  return value.toFixed(3);
}
