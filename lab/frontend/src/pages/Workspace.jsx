import { useEffect, useRef, useState } from "react";
import { Beaker, Film, Loader2, Play, RefreshCw, Square, Trash2, UploadCloud } from "lucide-react";
import { api } from "../lib/api.js";
import { useLab } from "../context/LabContext.jsx";
import { Card, Chip, ErrorBox, JobChip, Notice, PageHeader, ProgressBar, StageIcon, Empty } from "../components/ui.jsx";
import { fmtBytes } from "../lib/format.js";

const LAYER_LABELS = { boxes: "Boxes", ids: "Track IDs", teams: "Team colours", jersey: "Jersey advisory", camera: "Camera banner", projection: "Projection status" };
const STAGE_LABELS = { timeline: "Timestamps", detect_and_track: "Detect, track, appearance, camera", jersey: "Jersey recognition", analytics: "Analytics", export: "Export", annotate: "Annotated video" };
const RECIPES = [
  ["", "No jersey recognition"], ["historical", "Historical EfficientNet-B0"], ["whole_number", "Whole-number classifier"],
  ["digit_head", "Digit-compositional classifier"], ["colour_augmented_digit_head", "Colour-augmented digit classifier"],
];

function Upload({ onDone }) {
  const [authorised, setAuthorised] = useState(false);
  const [drag, setDrag] = useState(false);
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState(null);
  const input = useRef();
  const { config } = useLab();

  const send = async (file) => {
    setError(null);
    if (!file) return;
    try {
      setProgress(0);
      const meta = await api.upload(file, authorised, setProgress);
      onDone(meta);
    } catch (e) {
      setError(e);
    } finally {
      setProgress(null);
    }
  };

  return (
    <Card title="Video" subtitle={`Local only. Up to ${config?.max_upload_mb ?? "…"} MB. Formats: ${(config?.allowed_extensions || []).join(" ")}`}>
      <label className="mb-3 flex items-start gap-2 text-xs text-slate-600 dark:text-slate-300">
        <input type="checkbox" className="mt-0.5" checked={authorised} onChange={(e) => setAuthorised(e.target.checked)} />
        <span>I confirm I am authorised to process this footage on this machine. Footage is stored locally and never leaves it.</span>
      </label>
      <div
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); send(e.dataTransfer.files[0]); }}
        onClick={() => input.current.click()} role="button" tabIndex={0} aria-label="Upload video"
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-4 py-8 text-center transition ${drag ? "border-sky-500 bg-sky-50 dark:bg-sky-950/30" : "border-slate-300 dark:border-slate-600"} ${authorised ? "" : "opacity-60"}`}>
        <UploadCloud size={26} className="text-slate-400" />
        <p className="mt-2 text-sm font-medium">Drag a video here, or click to choose</p>
        <p className="mt-1 text-xs text-slate-500">{authorised ? "Ready" : "Tick the authorisation box first"}</p>
        <input ref={input} type="file" hidden accept="video/*,.mkv,.avi" onChange={(e) => { send(e.target.files[0]); e.target.value = ""; }} />
      </div>
      {progress !== null && <div className="mt-3"><ProgressBar fraction={progress} /><p className="mt-1 text-xs text-slate-500">Uploading {(progress * 100).toFixed(0)}%</p></div>}
      <div className="mt-3"><ErrorBox error={error} /></div>
    </Card>
  );
}

function VideoList({ videos, activeId, onSelect, onDelete }) {
  if (!videos.length) return <Empty title="No videos yet">Upload footage you are authorised to process, or generate the synthetic demonstration.</Empty>;
  return (
    <ul className="divide-y divide-slate-100 dark:divide-slate-800">
      {videos.map((v) => (
        <li key={v.id} className={`flex items-center justify-between gap-3 py-2 ${v.id === activeId ? "font-medium" : ""}`}>
          <button className="min-w-0 flex-1 text-left" onClick={() => onSelect(v.id)}>
            <p className="truncate text-sm">{v.name}</p>
            <p className="text-xs text-slate-500">{v.width}×{v.height} · {v.frames} frames · {v.fps?.toFixed(2)} fps · {fmtBytes(v.size_bytes)}</p>
          </button>
          {v.source_kind === "synthetic_demo" ? <Chip tone="violet" title="Generated scene with scripted detections">synthetic demo</Chip> : <Chip>upload</Chip>}
          <button className="btn !px-2" aria-label="Delete video" onClick={() => onDelete(v.id)}><Trash2 size={13} /></button>
        </li>
      ))}
    </ul>
  );
}

function ConfigPanel({ video, state, setState }) {
  const { models, config } = useLab();
  const set = (k, v) => setState((s) => ({ ...s, [k]: v }));
  const recipe = state.recipe;
  const available = (r, f) => models?.jersey?.find((m) => m.recipe === r && (m.fold || null) === (f || null))?.available;
  const spec = models?.jersey?.find((m) => m.recipe === recipe && (m.fold || null) === (state.fold || null));
  const researchRecipe = recipe && recipe !== "historical";
  const synthetic = video?.source_kind === "synthetic_demo";
  const num = (k, min, max, step = 0.01) => (
    <input type="number" className="input" min={min} max={max} step={step} value={state[k]} onChange={(e) => set(k, Number(e.target.value))} />
  );
  return (
    <Card title="Analysis configuration">
      <div className="grid gap-4 md:grid-cols-2">
        <div className="space-y-3">
          <h3>Detector and tracker</h3>
          <div>
            <label className="label" htmlFor="detector">Detector</label>
            <select id="detector" className="input" value={state.detector} onChange={(e) => set("detector", e.target.value)}>
              <option value="yolo26">YOLO26 (trained model, original weights)</option>
              <option value="scripted_synthetic" disabled={!synthetic}>Scripted synthetic detections {synthetic ? "(not a model)" : "(demo videos only)"}</option>
            </select>
            {state.detector === "scripted_synthetic" && <p className="mt-1 text-xs text-violet-700 dark:text-violet-300">Detections are scripted from the known geometry. Appearance features and jersey readers still run as real models.</p>}
          </div>
          <div className="grid grid-cols-3 gap-2">
            <div><label className="label">Player conf.</label>{num("player_conf", 0.01, 0.99)}</div>
            <div><label className="label">Referee conf.</label>{num("referee_conf", 0.01, 0.99)}</div>
            <div><label className="label">Ball conf.</label>{num("ball_conf", 0.01, 0.99)}</div>
          </div>
          <div className="grid grid-cols-3 gap-2">
            <div><label className="label" title="Weight of box overlap in association">IoU weight</label>{num("tracker_w_iou", 0, 1)}</div>
            <div><label className="label" title="Weight of appearance in association">Appearance weight</label>{num("tracker_w_app", 0, 1)}</div>
            <div><label className="label" title="Appearance gating threshold">Appearance gate</label>{num("tracker_app_thresh", 0, 1)}</div>
          </div>
          <p className="text-xs text-slate-500">Defaults are the original application&apos;s settings. These are detector and tracker thresholds, not jersey confidence thresholds.</p>
        </div>
        <div className="space-y-3">
          <h3>Jersey recognition (advisory)</h3>
          <div>
            <label className="label" htmlFor="recipe">Model</label>
            <select id="recipe" className="input" value={recipe} onChange={(e) => setState((s) => ({ ...s, recipe: e.target.value, fold: e.target.value === "historical" || !e.target.value ? "" : s.fold }))}>
              {RECIPES.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
            </select>
          </div>
          {researchRecipe && (
            <div>
              <span className="label">Held-out match (fold, required)</span>
              <div className="flex gap-2" role="radiogroup" aria-label="Fold">
                {["4", "6", "9"].map((f) => (
                  <label key={f} className={`btn cursor-pointer ${state.fold === f ? "!border-sky-600 !bg-sky-50 dark:!bg-sky-950/40" : ""} ${available(recipe, f) ? "" : "opacity-50"}`}>
                    <input type="radio" name="fold" className="sr-only" checked={state.fold === f} onChange={() => set("fold", f)} />Match {f}{available(recipe, f) ? "" : " (missing)"}
                  </label>
                ))}
              </div>
            </div>
          )}
          {spec && <p className="rounded-md bg-slate-50 p-2 text-xs text-slate-600 dark:bg-slate-800/60 dark:text-slate-300"><b>Fitting exposure:</b> {spec.fitting_exposure}</p>}
          {recipe && (
            <div>
              <span className="label">Frame budgets</span>
              <div className="flex flex-wrap gap-3 text-sm">
                {[1, 5, 25].map((a) => (
                  <label key={a} className="flex items-center gap-1.5">
                    <input type="checkbox" checked={state.arms.includes(a)} onChange={(e) => set("arms", e.target.checked ? [...state.arms, a].sort((x, y) => x - y) : state.arms.filter((x) => x !== a))} />{a} frame{a > 1 ? "s" : ""}
                  </label>
                ))}
                <label className="flex items-center gap-1.5"><input type="checkbox" checked={state.full} onChange={(e) => set("full", e.target.checked)} />Full tracklet</label>
              </div>
              <p className="mt-1 text-xs text-slate-500">Offline registered sampling over each complete tracklet. Decision rule: unreadable below {config?.decision_thresholds?.low}, number at or above {config?.decision_thresholds?.high} (registered, unchanged).</p>
            </div>
          )}
          <div>
            <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={state.annotate} onChange={(e) => set("annotate", e.target.checked)} />Render annotated video</label>
            {state.annotate && (
              <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs">
                {Object.entries(LAYER_LABELS).map(([k, l]) => (
                  <label key={k} className="flex items-center gap-1"><input type="checkbox" checked={state.layers.includes(k)} onChange={(e) => set("layers", e.target.checked ? [...state.layers, k] : state.layers.filter((x) => x !== k))} />{l}</label>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </Card>
  );
}

function JobPanel({ job, onCancel, onRetry, onSelect, isActive }) {
  if (!job) return <Empty title="No analysis yet">Choose a video, configure the analysis and run it.</Empty>;
  const running = ["queued", "running"].includes(job.status);
  return (
    <Card title="Analysis progress" right={<JobChip status={job.status} />}>
      <div className="space-y-2">
        {Object.entries(STAGE_LABELS).map(([k, l]) => (
          <div key={k} className="flex items-center gap-2 text-sm"><StageIcon status={job.stages?.[k]} /><span className={job.stages?.[k] === "skipped" ? "text-slate-400" : ""}>{l}</span>
            {job.progress?.stage === k && job.stages[k] === "running" && <span className="ml-auto text-xs tabular-nums text-slate-500">{job.progress.done}/{job.progress.total}</span>}
          </div>
        ))}
      </div>
      <div className="mt-3"><ProgressBar fraction={job.progress?.fraction} tone={job.status === "succeeded" ? "green" : "sky"} /></div>
      {job.error && <div className="mt-3"><ErrorBox error={job.error} /></div>}
      <div className="mt-3 flex flex-wrap gap-2">
        {running && <button className="btn btn-danger" onClick={() => onCancel(job.id)}><Square size={13} />Cancel</button>}
        {["failed", "cancelled"].includes(job.status) && <button className="btn" onClick={() => onRetry(job.id)}><RefreshCw size={13} />Retry</button>}
        {job.status === "succeeded" && <button className="btn" disabled={isActive} onClick={() => onSelect(job.id)}>{isActive ? "Selected for analysis views" : "Use this analysis"}</button>}
      </div>
      <p className="mt-2 text-xs text-slate-500">Job {job.id}{job.attempt > 1 ? ` · attempt ${job.attempt}` : ""} · one job runs at a time (single GPU)</p>
    </Card>
  );
}

function VideoPlayers({ job, video, freshness, onRerender, rendering }) {
  const [tab, setTab] = useState("original");
  const [layers, setLayers] = useState(job?.config?.layers || ["boxes", "ids", "teams", "jersey", "camera"]);
  const annotated = freshness?.annotated;
  return (
    <Card title="Playback" right={
      <div className="flex gap-1">
        {["original", "annotated"].map((t) => <button key={t} className={`btn !py-1 ${tab === t ? "!border-sky-600 !bg-sky-50 dark:!bg-sky-950/40" : ""}`} onClick={() => setTab(t)}>{t === "original" ? "Original" : "Annotated"}</button>)}
      </div>}>
      {tab === "original" && video && <video key={video.id} className="w-full rounded-md bg-black" controls src={api.urls.videoFile(video.id)} />}
      {tab === "annotated" && (
        !job || job.status !== "succeeded" ? <Empty title="Not available yet">The annotated video is rendered after the analysis succeeds.</Empty> : (
          <div className="space-y-3">
            {annotated?.exists && !annotated.fresh && <Notice><b>Stale.</b> {annotated.stale_reason} Re-render it to match the current calibration.</Notice>}
            {annotated?.exists && annotated.fresh && <Chip tone="green">current with the calibration · layers: {(annotated.layers || []).join(", ")}</Chip>}
            {annotated?.exists
              ? <video key={annotated.generated} className="w-full rounded-md bg-black" controls src={api.urls.annotated(job.id, annotated.generated)} />
              : <Empty title="No annotated video">Render one below.</Empty>}
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs">
              {Object.entries(LAYER_LABELS).map(([k, l]) => (
                <label key={k} className="flex items-center gap-1"><input type="checkbox" checked={layers.includes(k)} onChange={(e) => setLayers(e.target.checked ? [...layers, k] : layers.filter((x) => x !== k))} />{l}</label>
              ))}
              <button className="btn btn-primary ml-auto" disabled={rendering} onClick={() => onRerender(layers)}>{rendering ? <Loader2 size={13} className="animate-spin" /> : <Film size={13} />}Render with these layers</button>
            </div>
          </div>
        )
      )}
    </Card>
  );
}

export default function Workspace() {
  const lab = useLab();
  const { videos, jobs, activeVideoId, selectVideo, active, activeJobId, setActiveJobId, freshness } = lab;
  const [state, setState] = useState({ detector: "yolo26", player_conf: 0.4, referee_conf: 0.4, ball_conf: 0.12, tracker_w_iou: 0.5, tracker_w_app: 0.5, tracker_app_thresh: 0.5,
    recipe: "", fold: "", arms: [1, 5, 25], full: false, annotate: true, layers: ["boxes", "ids", "teams", "jersey", "camera"] });
  const [error, setError] = useState(null);
  const [trackedJobId, setTracked] = useState(null);
  const video = videos.find((v) => v.id === activeVideoId) || null;
  const videoJobs = jobs.filter((j) => j.video_id === activeVideoId && j.type === "analysis");
  const shown = jobs.find((j) => j.id === trackedJobId) || videoJobs[0] || null;
  const annotating = jobs.some((j) => j.type === "annotate" && ["queued", "running"].includes(j.status) && j.parent_job === activeJobId);

  useEffect(() => { if (!activeVideoId && videos.length) selectVideo(videos[0].id); }, [videos, activeVideoId, selectVideo]);
  useEffect(() => { if (video && video.source_kind !== "synthetic_demo" && state.detector === "scripted_synthetic") setState((s) => ({ ...s, detector: "yolo26" })); }, [video, state.detector]);

  const wrap = (fn) => async (...a) => { setError(null); try { await fn(...a); } catch (e) { setError(e); } };
  const onUploaded = wrap(async (meta) => { await lab.refreshVideos(); selectVideo(meta.id); });
  const makeDemo = wrap(async () => {
    const meta = await api.demo({ frames: 120 });
    await lab.refreshVideos();
    selectVideo(meta.id);
    setState((s) => ({ ...s, detector: "scripted_synthetic" }));
  });
  const run = wrap(async () => {
    const jersey = state.recipe ? { recipe: state.recipe, fold: state.fold || null, arms: state.arms, full: state.full } : null;
    const job = await api.createJob({ video_id: activeVideoId, detector: state.detector, player_conf: state.player_conf, referee_conf: state.referee_conf, ball_conf: state.ball_conf,
      tracker_w_iou: state.tracker_w_iou, tracker_w_app: state.tracker_w_app, tracker_app_thresh: state.tracker_app_thresh, jersey, annotate: state.annotate, layers: state.layers });
    setTracked(job.id);
    await lab.refreshJobs();
  });
  const cancel = wrap(async (id) => { await api.cancel(id); await lab.refreshJobs(); });
  const retry = wrap(async (id) => { const j = await api.retry(id); setTracked(j.id); await lab.refreshJobs(); });
  const remove = wrap(async (id) => { await api.deleteVideo(id); if (id === activeVideoId) selectVideo(null); await lab.refreshVideos(); });
  const rerender = wrap(async (layers) => { await api.annotate(activeJobId, layers); await lab.refreshJobs(); });
  const needsFold = state.recipe && state.recipe !== "historical" && !state.fold;

  return (
    <>
      <PageHeader title="Analysis workspace" subtitle="Upload a video, configure the detector, tracker and jersey reader, then run the staged pipeline. Every result keeps its raw records and provenance."
        actions={<button className="btn" onClick={makeDemo}><Beaker size={14} />Generate synthetic demonstration</button>} />
      <div className="mb-4"><ErrorBox error={error} /></div>
      <div className="grid gap-4 xl:grid-cols-[360px_1fr]">
        <div className="space-y-4">
          <Upload onDone={onUploaded} />
          <Card title="Videos"><VideoList videos={videos} activeId={activeVideoId} onSelect={selectVideo} onDelete={remove} /></Card>
        </div>
        <div className="space-y-4">
          <ConfigPanel video={video} state={state} setState={setState} />
          <div className="flex items-center gap-3">
            <button className="btn btn-primary" disabled={!video || needsFold || (state.recipe && !state.arms.length && !state.full) || lab.offline} onClick={run}><Play size={14} />Run analysis</button>
            {needsFold && <span className="text-xs text-amber-700 dark:text-amber-300">Choose the held-out match for this research model.</span>}
            {!video && <span className="text-xs text-slate-500">Select or generate a video first.</span>}
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            <JobPanel job={shown} onCancel={cancel} onRetry={retry} onSelect={setActiveJobId} isActive={shown?.id === activeJobId} />
            <Card title="Analyses for this video">
              {videoJobs.length === 0 ? <p className="text-sm text-slate-500">None yet.</p> : (
                <ul className="divide-y divide-slate-100 text-sm dark:divide-slate-800">
                  {videoJobs.map((j) => (
                    <li key={j.id} className="flex items-center justify-between py-1.5">
                      <button className="text-left" onClick={() => setTracked(j.id)}>
                        <span className="font-mono text-xs">{j.id}</span> <span className="text-xs text-slate-500">{j.config.detector}{j.config.jersey ? ` · ${j.config.jersey.recipe}${j.config.jersey.fold ? `/${j.config.jersey.fold}` : ""}` : ""}</span>
                      </button>
                      <span className="flex items-center gap-2">{j.id === activeJobId && <Chip tone="blue">selected</Chip>}<JobChip status={j.status} /></span>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
          </div>
          <VideoPlayers job={active} video={video} freshness={freshness} onRerender={rerender} rendering={annotating} />
        </div>
      </div>
    </>
  );
}
