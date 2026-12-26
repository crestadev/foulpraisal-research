// The five steps of the main workflow and what the user should do next, derived from what exists. No step is marked done without evidence.
export const STEPS = [
  ["upload", "Upload video"], ["calibrate", "Calibrate pitch"], ["configure", "Configure"], ["analyse", "Analyse"], ["results", "View results"],
];

export const DEFAULT_LAYERS = ["boxes", "ids", "teams", "jersey", "camera", "motion"];

export function redrawLayers(freshness, job) {
  return freshness?.annotated?.layers ?? job?.config?.layers ?? DEFAULT_LAYERS;
}

export function selectedAnalysis(jobs, videoId, jobId) {
  const usable = jobs.filter((j) => j.type === "analysis" && j.status === "succeeded" && !j.video_missing &&
    (!videoId || j.video_id === videoId));
  return usable.find((j) => j.id === jobId) ?? usable[0] ?? null;
}

export function workflow({ video, job, report }) {
  const status = job?.status;
  const analysed = status === "succeeded";
  const calibrated = analysed && report?.calibration?.mode === "calibrated";
  const measured = analysed && !!report?.has_movement_data;
  const waiting = !job && !video?.calibrated;   // calibration is the suggested next step, so the later steps are not highlighted yet
  const state = {
    upload: video ? "done" : "current",
    configure: !video || waiting ? "todo" : job ? "done" : "current",
    analyse: !video || waiting ? "todo" : analysed ? "done" : ["queued", "running"].includes(status) ? "running" : ["failed", "cancelled"].includes(status) ? "problem" : "current",
    calibrate: !video ? "todo" : calibrated || (!analysed && video.calibrated) ? "done" : ["queued", "running"].includes(status) ? "todo" : "current",
    results: !analysed ? "todo" : calibrated ? "current" : "available",
  };
  let next;
  if (!video) next = { step: "upload", title: "Upload a match video", text: "Choose a video file to begin." };
  else if (["queued", "running"].includes(status)) next = { step: "analyse", title: "Analysis in progress", text: "You can leave this page. The analysis keeps running." };
  else if (status === "failed") next = { step: "analyse", title: "The analysis failed", text: "Read the message below, then try again." };
  else if (!analysed && !job && !video.calibrated) next = { step: "calibrate", title: "Calibrate the pitch", text: "Mark a few pitch landmarks first, so the analysis measures distance and speed. You can skip this and calibrate afterwards.", to: "/calibration", action: "Calibrate pitch" };
  else if (!analysed) next = { step: "analyse", title: "Analyse the video", text: "The default settings work for most broadcast footage." };
  else if (!calibrated) next = { step: "calibrate", title: "Calibrate the pitch", text: "Players are tracked. To measure distance and speed and to draw pitch maps, mark a few pitch landmarks.", to: "/calibration", action: "Calibrate pitch" };
  else if (!measured) next = { step: "calibrate", title: "No player could be measured yet", text: "The calibrated shots hold too little trusted tracking. Calibrate another shot, or check the calibration.", to: "/calibration", action: "Open calibration" };
  else next = { step: "results", title: "Results are ready", text: "Open the match analytics and the tactical view.", to: "/analytics", action: "View match analytics" };
  return { state, next, analysed, calibrated, measured };
}

// Plain-language stage names and what each one does.
export const STAGES = [
  ["timeline", "Reading the video", "Reads the time of every frame so that speeds use real time."],
  ["detect_and_track", "Finding and following players", "Detects players, referees and the ball in every frame, follows each player through the clip, sorts players into two teams by shirt colour and tracks how the camera moves."],
  ["jersey", "Reading shirt numbers", "Scores sampled frames and, when enabled, checks for repeated visible digits. Results are suggestions only."],
  ["analytics", "Computing statistics", "Turns positions into distance, speed, sprints and ball control. Needs a calibrated pitch."],
  ["export", "Saving results", "Writes tables and raw records you can download."],
  ["annotate", "Drawing the annotated video", "Renders the selected layers, including track IDs and any accepted shirt suggestions."],
];

export function fmtClock(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) return "—";
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
