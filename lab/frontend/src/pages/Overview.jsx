import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ArrowRight, Check, CircleDot, Clock, Cpu, Film, Hash, Loader2, Play, RefreshCw, Shirt, Square, Target, Trash2, UploadCloud, Users, Video } from "lucide-react";
import { api } from "../lib/api.js";
import Exports from "../components/Exports.jsx";
import { useLab } from "../context/LabContext.jsx";
import { Advanced, Card, Chip, ErrorBox, JobChip, Notice, PageHeader, ProgressBar, StageIcon, Stat, Tabs, Toggle } from "../components/ui.jsx";
import { analysisKind, fmtBytes, fmtFraction, isNum } from "../lib/format.js";
import { acceptedShirt, budgetLabel, shirtSummary } from "../lib/jersey.js";
import { DEFAULT_LAYERS, STAGES, STEPS, fmtClock, redrawLayers, workflow } from "../lib/workflow.js";

const LAYERS = [["boxes", "Player boxes"], ["ids", "Track numbers"], ["teams", "Team colours"], ["jersey", "Shirt numbers"], ["motion", "Speed and distance per player"], ["pitch", "Pitch lines (after calibration)"], ["camera", "Frame and shot caption"], ["projection", "Measured or not, per player"]];
const RECIPES = [["historical", "Original Foulpraisal reader (EfficientNet-B0)"], ["whole_number", "Research: whole-number classifier"],
  ["digit_head", "Research: digit classifier"], ["colour_augmented_digit_head", "Research: colour-augmented digit classifier"]];
const DEFAULTS = { detector: "yolo26", player_conf: 0.4, referee_conf: 0.4, ball_conf: 0.12, tracker_w_iou: 0.5, tracker_w_app: 0.5, tracker_app_thresh: 0.5,
  jersey: true, visible_digits: true, recipe: "historical", fold: "", arms: [1, 5, 25], full: false, annotate: true, layers: DEFAULT_LAYERS };

function StepBar({ state }) {
  return (
    <ol className="mb-6 grid grid-cols-1 gap-2 sm:grid-cols-3 lg:grid-cols-5" aria-label="Workflow">
      {STEPS.map(([key, label], i) => {
        const s = state[key];
        const tone = s === "done" ? "border-green-200 bg-green-50 text-green-800 dark:border-green-900 dark:bg-green-950/40 dark:text-green-300"
          : s === "current" || s === "running" ? "border-blue-300 bg-blue-50 text-blue-800 dark:border-blue-800 dark:bg-blue-950/50 dark:text-blue-200"
            : s === "problem" ? "border-red-200 bg-red-50 text-red-800 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300"
              : "border-slate-200 bg-white text-slate-400 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-500";
        return (
          <li key={key} className={`flex items-center gap-2 rounded-xl border px-3 py-2 text-sm font-semibold ${tone}`} aria-current={s === "current" || s === "running" ? "step" : undefined}>
            <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-white/70 text-xs dark:bg-black/20">
              {s === "done" ? <Check size={14} /> : s === "running" ? <Loader2 size={14} className="animate-spin" /> : i + 1}
            </span>
            <span className="min-w-0 break-words">{label}</span>
          </li>
        );
      })}
    </ol>
  );
}

function UploadZone({ onDone, compact }) {
  const [authorised, setAuthorised] = useState(false);
  const [drag, setDrag] = useState(false);
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState(null);
  const input = useRef();
  const { config } = useLab();
  const send = async (file) => {
    setError(null);
    if (!file) return;
    if (!authorised) { setError("Tick the box to confirm you may process this video."); return; }
    try { setProgress(0); onDone(await api.upload(file, authorised, setProgress)); } catch (e) { setError(e); } finally { setProgress(null); }
  };
  return (
    <div>
      <div onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={(e) => { e.preventDefault(); setDrag(false); send(e.dataTransfer.files[0]); }}
        onClick={() => (authorised ? input.current.click() : setError("Tick the box to confirm you may process this video."))} role="button" tabIndex={0} aria-label="Upload video"
        onKeyDown={(e) => e.key === "Enter" && input.current.click()}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed text-center transition ${compact ? "px-4 py-6" : "px-6 py-14"} ${drag ? "border-blue-500 bg-blue-50 dark:bg-blue-950/30" : "border-slate-300 hover:border-blue-400 dark:border-slate-600"}`}>
        <UploadCloud size={compact ? 24 : 36} className="text-blue-500" />
        <p className={`mt-2 font-semibold ${compact ? "text-sm" : "text-base"}`}>Drop a match video here, or click to choose a file</p>
        <p className="hint mt-1">{(config?.allowed_extensions || []).join("  ")} · up to {config?.max_upload_mb ?? "…"} MB · stays on this computer</p>
        <input ref={input} type="file" hidden accept="video/*,.mkv,.avi" onChange={(e) => { send(e.target.files[0]); e.target.value = ""; }} />
      </div>
      <label className="mt-3 flex items-start gap-2 text-sm text-slate-600 dark:text-slate-300">
        <input type="checkbox" className="mt-1" checked={authorised} onChange={(e) => { setAuthorised(e.target.checked); setError(null); }} />
        <span>I am allowed to process this video on this computer.</span>
      </label>
      {progress !== null && <div className="mt-3"><ProgressBar fraction={progress} /><p className="hint mt-1">Uploading {(progress * 100).toFixed(0)}%</p></div>}
      <div className="mt-3"><ErrorBox error={error} /></div>
    </div>
  );
}

function ModelSummary({ settings, synthetic, stages }) {
  const { health, models, config } = useLab();
  const gpu = health?.gpu;
  if (stages) {
    const details = [["Detector", stages.detector], ["Appearance", stages.appearance], [stages.visible_digits ? "Shirt classifier reference" : "Shirt numbers", stages.jersey]];
    if (stages.visible_digits) details.push(["Shirt suggestions", { name: "Visible digits · experimental" }]);
    return <dl className="space-y-2 text-sm">
      {details.map(([label, stage]) => <div key={label}>
        <dt className="text-xs text-slate-500">{label}</dt>
        <dd className="break-words">{stage?.name ?? stage?.recipe?.replaceAll("_", " ") ?? "Off"}
          {stage?.fold && ` · fold ${stage.fold}`}{stage?.device && ` · ${stage.device}`}
          {stage?.hash_verified_against && <span className="text-xs text-green-700 dark:text-green-400"> · verified weights</span>}
        </dd>
      </div>)}
      <div><dt className="text-xs text-slate-500">Tracking</dt><dd>{stages.tracker === "scripted_synthetic" ? "Scripted demo track IDs" : stages.association?.name ?? stages.tracker}</dd></div>
    </dl>;
  }
  const rows = [
    ["Finds players and the ball", settings.detector === "scripted_synthetic" ? "Scripted positions of the demo clip (no model)" : "YOLO26, original Foulpraisal weights", settings.detector === "scripted_synthetic" || models?.stages?.detector],
    settings.detector === "scripted_synthetic" && !models?.original_configured
      ? ["Track IDs", "Scripted demo tracks. Tracking and appearance models are skipped.", true]
      : ["Follows each player", "ByteTrack with camera compensation and OSNet appearance matching", models?.stages?.appearance],
    ["Reads shirt numbers", !settings.jersey ? "Off" : settings.visible_digits && config?.visible_digits && !synthetic && settings.recipe === "historical"
      ? "Visible digits · experimental, with the original classifier for comparison"
      : `${RECIPES.find(([r]) => r === settings.recipe)?.[1]}${settings.fold ? `, held-out match ${settings.fold}` : ""}`, true],
    ["Hardware available", !gpu ? "Checking…" : gpu.available ? `${gpu.name} and CPU` : "CPU only", true],
  ];
  return (
    <dl className="space-y-1.5 text-sm">
      {rows.map(([k, v, ok]) => (
        <div key={k} className="grid grid-cols-[minmax(0,2fr)_minmax(0,3fr)] gap-2 break-words">
          <dt className="text-slate-500 dark:text-slate-400">{k}</dt>
          <dd className={ok === false ? "text-amber-700 dark:text-amber-300" : ""}>{v}{ok === false ? " (weights not found)" : ""}</dd>
        </div>
      ))}
      {synthetic && settings.detector !== "scripted_synthetic" && <p className="hint">This is the generated demo clip. The detector was not trained on it.</p>}
    </dl>
  );
}

function Num({ label, hint, value, onChange, min, max }) {
  return (
    <div>
      <label className="label">{label}</label>
      <input type="number" className="input" min={min} max={max} step={0.01} value={value} onChange={(e) => onChange(Number(e.target.value))} />
      <p className="hint mt-1">{hint}</p>
    </div>
  );
}

function AdvancedSettings({ settings, set, video }) {
  const { models, config } = useLab();
  const floor = config?.detector_floor ?? 0.10;
  const available = (r, f) => models?.jersey?.find((m) => m.recipe === r && (m.fold || null) === (f || null))?.available;
  const spec = models?.jersey?.find((m) => m.recipe === settings.recipe && (m.fold || null) === (settings.fold || null));
  const research = settings.recipe !== "historical";
  return (
    <Advanced hint="detection, tracking, shirt-number model, overlays">
      <div className="space-y-6">
        <div>
          <h3 className="mb-2">Detection sensitivity</h3>
          <div className="grid gap-3 sm:grid-cols-3">
            <Num label="Players" min={floor} max={0.99} value={settings.player_conf} onChange={(v) => set("player_conf", v)} hint="Lower finds more players and more false ones." />
            <Num label="Referees" min={floor} max={0.99} value={settings.referee_conf} onChange={(v) => set("referee_conf", v)} hint="Same, for referees." />
            <Num label="Ball" min={floor} max={0.99} value={settings.ball_conf} onChange={(v) => set("ball_conf", v)} hint="Kept low because the ball is small." />
          </div>
        </div>
        {(settings.detector !== "scripted_synthetic" || models?.original_configured) && <div>
          <h3 className="mb-2">Player tracking</h3>
          <div className="grid gap-3 sm:grid-cols-3">
            <Num label="Position weight" min={0} max={1} value={settings.tracker_w_iou} onChange={(v) => set("tracker_w_iou", v)} hint="Weight of predicted position and box overlap." />
            <Num label="Appearance weight" min={0} max={1} value={settings.tracker_w_app} onChange={(v) => set("tracker_w_app", v)} hint="How much looks decide who is who." />
            <Num label="Appearance limit" min={0} max={1} value={settings.tracker_app_thresh} onChange={(v) => set("tracker_app_thresh", v)} hint="Matches that look less alike are refused." />
          </div>
          <p className="hint mt-2">Only detections above the selected threshold can start a track. Weaker detections can briefly continue a nearby track. A camera cut starts new IDs.</p>
        </div>}
        <div>
          <h3 className="mb-2">Shirt-number model</h3>
          <select className="input" value={settings.recipe} disabled={!settings.jersey} aria-label="Shirt-number model"
            onChange={(e) => { set("recipe", e.target.value); set("fold", ""); }}>
            {RECIPES.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
          </select>
          {settings.jersey && research && (
            <div className="mt-3">
              <span className="label">Which training match was held out (required for research models)</span>
              <div className="flex gap-2" role="radiogroup" aria-label="Held-out match">
                {["4", "6", "9"].map((f) => (
                  <label key={f} className={`btn btn-sm cursor-pointer ${settings.fold === f ? "btn-on" : ""} ${available(settings.recipe, f) ? "" : "opacity-50"}`}>
                    <input type="radio" name="fold" className="sr-only" checked={settings.fold === f} onChange={() => set("fold", f)} />Match {f}{available(settings.recipe, f) ? "" : " (missing)"}
                  </label>
                ))}
              </div>
            </div>
          )}
          {settings.jersey && spec && <p className="hint mt-2">{spec.fitting_exposure}</p>}
          {settings.jersey && (
            <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
              <span className="hint">Classifier frames per player</span>
              {[1, 5, 25].map((a) => (
                <label key={a} className="flex items-center gap-1.5"><input type="checkbox" checked={settings.arms.includes(a)}
                  onChange={(e) => set("arms", e.target.checked ? [...settings.arms, a].sort((x, y) => x - y) : settings.arms.filter((x) => x !== a))} />{a}</label>
              ))}
              <label className="flex items-center gap-1.5"><input type="checkbox" checked={settings.full} onChange={(e) => set("full", e.target.checked)} />every frame</label>
            </div>
          )}
          <p className="hint mt-2">The classifier uses a cutoff of {config?.decision_thresholds?.high ?? 0.6}. {config?.notice}</p>
        </div>
        {settings.annotate && (
          <div>
            <h3 className="mb-2">Drawn on the annotated video</h3>
            <div className="flex flex-wrap gap-x-5 gap-y-1.5 text-sm">
              {LAYERS.map(([k, l]) => (
                <label key={k} className="flex items-center gap-1.5"><input type="checkbox" checked={settings.layers.includes(k)}
                  onChange={(e) => set("layers", e.target.checked ? [...settings.layers, k] : settings.layers.filter((x) => x !== k))} />{l}</label>
              ))}
            </div>
          </div>
        )}
        {video?.source_kind === "synthetic_demo" && (
          <div>
            <h3 className="mb-2">Demo clip detections</h3>
            <select className="input" value={settings.detector} onChange={(e) => set("detector", e.target.value)} aria-label="Detector">
              <option value="scripted_synthetic">Scripted positions (recommended for the demo clip)</option>
              <option value="yolo26">YOLO26 model</option>
            </select>
          </div>
        )}
      </div>
    </Advanced>
  );
}

function Progress({ job, onCancel }) {
  const active = STAGES.filter(([k]) => job.stages?.[k] !== "skipped");
  return (
    <div>
      <ul className="space-y-2.5">
        {active.map(([k, label, what]) => {
          const s = job.stages?.[k];
          return (
            <li key={k} className="flex gap-3">
              <StageIcon status={s} />
              <div className="min-w-0 flex-1">
                <p className={`text-sm font-medium ${s === "pending" ? "text-slate-400" : ""}`}>{label}
                  {s === "running" && job.progress?.stage === k && job.progress.total > 1 && <span className="ml-2 font-normal tabular-nums text-slate-500">{job.progress.done + 1} of {job.progress.total} frames</span>}
                </p>
                {s === "running" && <p className="hint">{what}</p>}
                {s === "running" && job.progress?.stage === k && <div className="mt-1.5"><ProgressBar fraction={job.progress.fraction} /></div>}
              </div>
            </li>
          );
        })}
      </ul>
      {["queued", "running"].includes(job.status) && <button className="btn btn-danger mt-4" onClick={() => onCancel(job.id)}><Square size={14} />Stop analysis</button>}
    </div>
  );
}

function TouchlineReview({ pan, busy, refineTouchline }) {
  const edge = pan.touchline;
  if (!edge && !pan.corrected_frames) return null;
  if (!edge) return <>
    <button type="button" disabled={busy} className="btn w-full" onClick={refineTouchline}>Refine far touchline</button>
    <p className="hint">Check the distant sideline against the paint in a new copy. The correction fades toward midfield.</p>
  </>;
  return <div className="space-y-1">
    <strong>Far touchline · experimental</strong>
    <p className="hint">{edge.corrected_frames
      ? `Adjusted ${edge.corrected_frames.toLocaleString()} frames within ${edge.band_m} m of the far touchline.`
      : "No supported touchline adjustment. The previous mapping is in use."}</p>
    {edge.anchors > 0 && <p className="hint">Mean vertical mismatch on the checked strips changed from {edge.before_px.toFixed(2)} to {edge.after_px.toFixed(2)} px across {edge.anchors} sampled frames. Errors are capped at 3 px.</p>}
  </div>;
}

export function GeometryReview({ report, freshness, busy, refine, correctPan, refineTouchline }) {
  if (!report?.has_movement_data || !freshness?.report_matches_calibration) return null;
  const evidence = report.geometry;
  const pan = report.pan;
  const count = evidence && Object.values(evidence.landmarks_by_shot).reduce((total, marks) => total + marks.length, 0);
  return <div className="space-y-2 text-sm">
    {evidence && <p className="hint">{evidence.refined_calibration_hash === freshness.calibration_hash
      ? `${count} pitch landmarks adjusted.` : "The calibration has changed since this copy was created."}{" "}
      Visible boots helped locate the feet in {evidence.boot_observations.toLocaleString()} observations.</p>}
    {pan ? <>
      <strong>Camera drift · experimental</strong>
      <p className="hint">{pan.corrected_frames ? `Adjusted pitch projections on ${pan.corrected_frames.toLocaleString()} of ${report.frame_count.toLocaleString()} frames.`
        : "No supported corrections. The original camera mapping is in use."}</p>
      {pan.anchors > 0 && <p className="hint">Mean line mismatch fell from {pan.before_px.toFixed(2)} to {pan.after_px.toFixed(2)} px across {pan.anchors} sampled frames. This check caps errors at 3 px.</p>}
      {pan.skipped_shots.length > 0 && <p className="hint">Changed calibrations disabled the correction on {pan.skipped_shots.length} shots.</p>}
      <TouchlineReview pan={pan} busy={busy} refineTouchline={refineTouchline} />
    </> : <>
      {!evidence && <button type="button" disabled={busy} className="btn w-full" onClick={refine}>Refine pitch and feet</button>}
      <button type="button" disabled={busy} className="btn w-full" onClick={correctPan}>Correct camera drift</button>
      <p className="hint">Each option creates an experimental copy with the same IDs. Drift correction follows painted lines as the camera pans.</p>
    </>}
  </div>;
}

export function Player({ job, video, freshness, onRedraw, redrawing }) {
  const annotated = freshness?.annotated;
  const has = job?.status === "succeeded" && annotated?.exists;
  const [tab, setTab] = useState("annotated");
  const show = has ? tab : "original";
  if (!video) return null;
  return (
    <Card className="overflow-hidden !p-0">
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3">
        <h2 className="flex items-center gap-2"><Play size={16} />{show === "annotated" ? "Annotated video" : "Original video"}</h2>
        {has && <Tabs value={tab} onChange={setTab} options={[["annotated", "Annotated"], ["original", "Original"]]} />}
        {job?.status === "succeeded" && annotated?.exists === false && freshness.report_matches_calibration &&
          <button className="btn btn-sm" disabled={redrawing} onClick={onRedraw}><Film size={13} />Draw annotated video</button>}
      </div>
      <div className="bg-black">
        <video key={show === "annotated" ? `a${annotated.generated}` : `o${video.id}`} className="mx-auto aspect-video max-h-[70vh] w-full object-contain" controls preload="metadata"
          src={show === "annotated" ? api.urls.annotated(job.id, annotated.generated) : api.urls.videoFile(video.id)} />
      </div>
      {has && show === "annotated" && !annotated.fresh && (
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-amber-200 bg-amber-50 px-5 py-3 text-sm text-amber-900 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200">
          <span>{annotated.stale_reason}</span>
          {freshness.report_matches_calibration && <button className="btn btn-sm" disabled={redrawing} onClick={onRedraw}>{redrawing ? <Loader2 size={13} className="animate-spin" /> : <Film size={13} />}Redraw it</button>}
        </div>
      )}
      {redrawing && <p className="hint border-t border-slate-200 px-5 py-2 dark:border-slate-700">Drawing a new annotated video…</p>}
    </Card>
  );
}

function DigitSummary({ report }) {
  const players = Object.entries(report.players);
  const reference = players.filter(([, p]) => acceptedShirt(p.jersey_reference) !== null).length;
  const accepted = players.filter(([, p]) => acceptedShirt(p.jersey_advisory) !== null);
  return <>
    <p className="hint">At least eight matching frames across separate moments are required. Select a suggestion to inspect the footage.</p>
    <div className="flex flex-wrap gap-2">
      {accepted.map(([id, p]) => {
        const r = p.jersey_advisory;
        return <Link key={id} className="btn btn-sm" to={`/review?track=${id}&frame=${r.evidence_frames[0]}`}>
          T{id} · ~{r.number} · {r.support}/{r.votes} votes <ArrowRight size={13} />
        </Link>;
      })}
    </div>
    <p className="hint">{players.length - accepted.length} withheld · ~ marks an unverified suggestion. Votes do not measure accuracy.</p>
    <p className="hint">Classifier reference · {budgetLabel(report.jersey.reference_budget)} · {reference} of {players.length} accepted at {fmtFraction(report.jersey.thresholds.high)}.</p>
  </>;
}

export function Summary({ report, manifest, job }) {
  const tr = report.tracking || {};
  const rows = report.player_table ?? Object.values(report.players ?? {});
  const shirts = shirtSummary(report);
  const motion = report.motion_coverage;
  const measured = rows.filter((p) => p.status === "measured").length;
  const outside = motion?.extrapolated ?? rows.reduce((n, p) => n + (p.missing_by_reason?.extrapolated ?? 0), 0);
  const shots = report.camera?.segments || [];
  const calibrated = shots.filter((s) => s.calibrated).length;
  const ball = tr.frames ? Math.round((100 * (tr.ball_frames_detected ?? 0)) / tr.frames) : null;
  const seconds = manifest?.processing?.total_seconds;
  return (
    <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,11.5rem),1fr))] gap-3">
      <Stat icon={Users} label="Player tracks" value={tr.person_tracks ?? rows.length} hint="One person may have several track IDs after an occlusion, a cut or a return to view." />
      <Stat icon={Shirt} tone="violet" label="Team 1 vs Team 2" value={tr.team_tracks ? `${tr.team_tracks[1]} · ${tr.team_tracks[2]}` : "—"} hint="Tracks sorted into two teams by shirt colour" />
      <Stat icon={Target} tone="amber" label="Frames with the ball" value={ball === null ? "—" : `${ball}%`} hint="Share of frames in which the ball was detected" />
      <Stat icon={Hash} tone={shirts?.accepted ? "green" : "slate"} label="Shirt suggestions accepted" value={shirts ? `${shirts.accepted} of ${shirts.total}` : "Off"} hint="One decision per player track. A suggestion can still be incorrect." />
      <Stat icon={Video} tone="slate" label="Camera shots calibrated" value={`${calibrated} of ${shots.length}`} hint="Each camera shot needs its own pitch calibration" />
      <Stat icon={Clock} tone="slate" label={`${job?.derived_from ? "Recalculation" : "Analysis"} time · ${report.frame_count} frames`} value={isNum(seconds) ? fmtClock(seconds) : "—"} hint={job?.finished} />
      {rows.length > 0 && <div className="card col-span-full grid gap-4 text-sm sm:grid-cols-2">
        <section className="space-y-1.5">
          <h3>Movement · {measured} of {rows.length} tracks measured</h3>
          {motion?.observations > 0 && <>
            <p className="font-medium tabular-nums">Speed {fmtFraction(motion.speeds / motion.observations, 1)} · Distance {fmtFraction(motion.distances / motion.observations, 1)}</p>
            <p className="hint">Share of {motion.observations.toLocaleString()} player observations with a measurement. Each visible player counts once per frame.</p>
            {motion.identity_uncertain > 0 && <p className="hint">Movement excludes {motion.identity_uncertain.toLocaleString()} {motion.identity_uncertain === 1 ? "observation" : "observations"} where players shared a box. A question mark after the IDs flags uncertainty. Distance skips the gap.</p>}
            {motion.feet_occluded > 0 && <p className="hint">The tracker separated overlapping players in {motion.feet_occluded.toLocaleString()} individual observations. Their foot positions remain uncertain, so speed and distance skip these observations.</p>}
          </>}
          {outside > 0 ? <p className="hint">{outside.toLocaleString()} observations fell outside the calibrated area. <Link to="/calibration" className="underline">Mark more widely spaced landmarks</Link> across the same shot.</p>
            : <p className="hint">Speed needs a continuous run of positions. Distance includes only measured movement.</p>}
          <p className="hint">Missing measurements are omitted on new videos and marked N/A on older ones.</p>
          {manifest?.stages?.association && <p className="hint">Corner marks and a star (*) indicate an estimated box during a short gap. These estimates contribute no speed or distance measurements.</p>}
        </section>
        <section className="space-y-1.5">
          <h3>Shirt numbers{shirts?.budget && ` · ${budgetLabel(shirts.budget)}`}</h3>
          {shirts?.budget === "visible_digits" ? <DigitSummary report={report} /> : shirts ? <>
            <p className="font-medium tabular-nums">{[isNum(shirts.best) && `Highest score ${fmtFraction(shirts.best, 1)}`,
              isNum(shirts.high) && `Acceptance cutoff ${fmtFraction(shirts.high)}`].filter(Boolean).join(" · ")}</p>
            <p className="hint">{shirts.unreadable} {isNum(shirts.low) ? `below ${fmtFraction(shirts.low)}` : "low-confidence decisions"} · {shirts.abstain} {shirts.abstain === 1 ? "abstention" : "abstentions"}{shirts.unavailable > 0 && ` · ${shirts.unavailable} unavailable`}</p>
            <p className="hint">Low confidence alone cannot establish whether a shirt is legible. A tilde (~) marks a suggestion.</p>
          </> : <p className="hint">The shirt reader was off.</p>}
          <p className="hint">T followed by a number identifies a track.</p>
        </section>
      </div>}
    </div>
  );
}

export default function Overview() {
  const lab = useLab();
  const [params, setParams] = useSearchParams();
  const { videos, jobs, activeVideoId, selectVideo, active, activeJobId, setActiveJobId, freshness, report, manifest, models } = lab;
  const [settings, setSettings] = useState(DEFAULTS);
  const [error, setError] = useState(null);
  const [trackedId, setTracked] = useState(null);
  const [again, setAgain] = useState(false);
  const [adding, setAdding] = useState(false);
  const set = (k, v) => setSettings((s) => ({ ...s, [k]: v }));
  const video = videos.find((v) => v.id === activeVideoId) || null;
  const videoJobs = useMemo(() => jobs.filter((j) => j.video_id === activeVideoId && j.type === "analysis"), [jobs, activeVideoId]);
  const tracked = jobs.find((j) => j.id === trackedId && j.video_id === activeVideoId);
  const shown = tracked || videoJobs.find((j) => ["queued", "running"].includes(j.status)) || videoJobs.find((j) => j.id === activeJobId) || videoJobs[0] || null;
  const parent = shown?.derived_from && videoJobs.find((j) => j.status === "succeeded" && j.id === shown.derived_from);
  const child = shown && videoJobs.find((j) => j.status === "succeeded" && j.derived_from === shown.id);
  const running = shown && ["queued", "running"].includes(shown.status);
  const redrawing = jobs.some((j) => j.type === "annotate" && ["queued", "running"].includes(j.status) && j.parent_job === activeJobId);
  const mine = active?.video_id === activeVideoId;
  const flow = workflow({ video, job: shown, report: mine && shown?.id === activeJobId ? report : null });
  const synthetic = video?.source_kind === "synthetic_demo";
  const canReadDigits = !!lab.config?.visible_digits && !synthetic && settings.recipe === "historical" && settings.jersey;
  const historical = models?.jersey?.find((m) => m.recipe === "historical")?.available;
  const scripted = synthetic && settings.detector === "scripted_synthetic";
  const ready = !!models && ((scripted && !models.original_configured) || (!!models.stages?.appearance && (scripted || !!models.stages?.detector)));
  const needsFold = settings.jersey && settings.recipe !== "historical" && !settings.fold;
  const noFrames = settings.jersey && !settings.arms.length && !settings.full;
  const floor = lab.config?.detector_floor ?? 0.10;
  const invalidConfidence = [settings.player_conf, settings.referee_conf, settings.ball_conf].some((v) => v < floor || v > 0.99);

  useEffect(() => { if (videos.length && !videos.some((v) => v.id === activeVideoId)) selectVideo(videos[0].id); }, [videos, activeVideoId, selectVideo]);
  useEffect(() => {
    const id = params.get("analysis");
    if (!id || !videos.length || !jobs.length) return;
    const target = jobs.find((j) => j.id === id && j.type === "analysis" && j.status === "succeeded" && !j.video_missing);
    if (target && videos.some((v) => v.id === target.video_id)) {
      if (target.id !== activeJobId || target.video_id !== activeVideoId) {
        setActiveJobId(target.id);
        return;
      }
    } else setError("The linked analysis is unavailable.");
    const next = new URLSearchParams(params);
    next.delete("analysis");
    setParams(next, { replace: true });
  }, [params, setParams, videos, jobs, activeVideoId, activeJobId, setActiveJobId]);
  useEffect(() => { setSettings((s) => ({ ...s, detector: synthetic ? "scripted_synthetic" : "yolo26" })); setAgain(false); setTracked(null); }, [activeVideoId, synthetic]);
  useEffect(() => { if (models && historical === false) setSettings((s) => (s.recipe === "historical" ? { ...s, jersey: false } : s)); }, [models, historical]);
  // When the analysis being watched finishes, show its results everywhere.
  useEffect(() => {
    if (tracked?.status === "succeeded") {
      if (activeJobId !== tracked.id) setActiveJobId(tracked.id);
      setTracked(null);
      setAgain(false);
    }
  }, [tracked?.status, tracked?.id, activeJobId, setActiveJobId]);

  const wrap = (fn) => async (...a) => { setError(null); try { await fn(...a); } catch (e) { setError(e); } };
  const onUploaded = wrap(async (meta) => { await lab.refreshVideos(); selectVideo(meta.id); setAdding(false); });
  const makeDemo = wrap(async () => { const meta = await api.demo({ frames: 120 }); await lab.refreshVideos(); selectVideo(meta.id); setAdding(false); });
  const run = wrap(async () => {
    const jersey = settings.jersey ? { recipe: settings.recipe, fold: settings.fold || null, arms: settings.arms, full: settings.full } : null;
    const job = await api.createJob({ video_id: activeVideoId, detector: settings.detector, player_conf: settings.player_conf, referee_conf: settings.referee_conf, ball_conf: settings.ball_conf,
      tracker_w_iou: settings.tracker_w_iou, tracker_w_app: settings.tracker_w_app, tracker_app_thresh: settings.tracker_app_thresh, jersey,
      visible_digits: canReadDigits && settings.visible_digits, annotate: settings.annotate, layers: settings.layers });
    setTracked(job.id); setAgain(false);
    await lab.refreshJobs();
  });
  const cancel = wrap(async (id) => { await api.cancel(id); await lab.refreshJobs(); });
  const retry = wrap(async (id) => { const j = await api.retry(id); setTracked(j.id); await lab.refreshJobs(); });
  const remove = wrap(async () => {
    if (!window.confirm(`Delete "${video.name}" and all analyses, match scans, incident reviews and entire evaluation reports that use it? Other recordings will be kept.`)) return;
    await api.deleteVideo(video.id); selectVideo(null); await lab.refreshVideos(); await lab.refreshJobs();
  });
  const redraw = wrap(async () => { await api.annotate(activeJobId, redrawLayers(freshness, active)); await lab.refreshJobs(); });
  const recalculate = wrap(async () => { await api.reanalyse(activeJobId); lab.reloadReport(); });
  const makeCopy = (action) => wrap(async () => {
    const job = await action(activeJobId);
    setTracked(job.id);
    setAgain(false);
    await lab.refreshJobs();
  });

  const showSettings = video && !running && (!shown || again || ["failed", "cancelled"].includes(shown.status));
  const results = mine && report && shown?.id === activeJobId && shown.status === "succeeded";

  return (
    <>
      <PageHeader title="Overview and Analysis" subtitle="Upload a match video, calibrate the pitch and analyse it. Distance and speed need the calibration."
        actions={<>
          <Link className="btn" to={video ? `/fouls?mode=scan&video=${video.id}` : "/fouls?mode=scan"}>Scan match for fouls <ArrowRight size={15}/></Link>
          <Link className="btn" to={video ? `/fouls?video=${video.id}` : "/fouls"}>Review a foul incident <ArrowRight size={15}/></Link>
        </>} />
      <StepBar state={flow.state} />
      <div className="mb-4"><ErrorBox error={error} /></div>

      {!video ? (
        <Card className="mx-auto max-w-2xl">
          <UploadZone onDone={onUploaded} />
          <p className="hint mt-4 text-center">No footage at hand? <button className="font-semibold text-blue-600 hover:underline dark:text-blue-400" onClick={makeDemo}>Create a short synthetic demo clip</button> to try the workflow.</p>
        </Card>
      ) : (
        <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_400px]">
          <div className="min-w-0 space-y-5">
            {results && (parent || child) && <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
              <strong>{parent ? `${analysisKind(shown)} · saved tracks` : "Original analysis"}</strong>
              {parent && <button className="btn btn-sm" onClick={() => setActiveJobId(parent.id)}>Show source analysis</button>}
              {child && <button className="btn btn-sm" onClick={() => setActiveJobId(child.id)}>Show {analysisKind(child).toLowerCase()} copy</button>}
            </div>}
            <Player job={mine ? active : null} video={video} freshness={mine ? freshness : null} onRedraw={redraw} redrawing={redrawing} />
            {results && (freshness?.report_matches_calibration === false
              ? <Notice>Calibration has changed. <button className="btn btn-sm" onClick={recalculate}>Recalculate measurements</button></Notice>
              : <Summary report={report} manifest={manifest} job={shown} />)}
            {results && <Exports key={shown.id} job={shown.id} freshness={freshness}/>}
          </div>

          <div className="min-w-0 space-y-5">
            <Card>
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <h2 className="truncate" title={video.name}>{video.name}</h2>
                  <p className="hint mt-0.5">{fmtClock(video.duration_s)} · {video.width}×{video.height} · {video.fps?.toFixed(0)} fps · {fmtBytes(video.size_bytes)}</p>
                </div>
                {synthetic && <Chip tone="violet">demo clip</Chip>}
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                {videos.length > 1 && (
                  <select className="input max-w-full !w-auto !py-1.5 text-xs" value={activeVideoId || ""} onChange={(e) => selectVideo(e.target.value)} aria-label="Choose video">
                    {videos.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
                  </select>
                )}
                <button className="btn btn-sm" onClick={() => setAdding((a) => !a)}><UploadCloud size={13} />Add another video</button>
                <button className="btn btn-sm btn-danger" onClick={remove} disabled={running} aria-label="Delete video"><Trash2 size={13} />Delete</button>
              </div>
              {adding && (
                <div className="mt-4"><UploadZone onDone={onUploaded} compact />
                  <button className="hint mt-2 font-semibold text-blue-600 hover:underline dark:text-blue-400" onClick={makeDemo}>or create a synthetic demo clip</button></div>
              )}
            </Card>

            {showSettings && (
              <Card title={shown && again ? "Analyse again" : "Analysis settings"} subtitle="The defaults suit most broadcast footage.">
                <div className="space-y-4">
                  {!videoJobs.some((j) => j.status === "succeeded") && (
                    <div className="flex items-center justify-between gap-3 rounded-xl border border-slate-200 p-3 dark:border-slate-700">
                      <div className="min-w-0">
                        <p className="flex items-center gap-2 text-sm font-semibold">Pitch calibration{video.calibrated && <Chip tone="green">saved</Chip>}</p>
                        <p className="hint mt-0.5">{video.calibrated ? "This analysis will measure distance and speed." : "Calibrate first and this analysis measures distance and speed. You can also calibrate afterwards."}</p>
                      </div>
                      <Link to="/calibration" className={`btn btn-sm shrink-0 ${video.calibrated ? "" : "btn-primary"}`}>{video.calibrated ? "Edit" : "Calibrate pitch"}</Link>
                    </div>
                  )}
                  <Toggle checked={settings.jersey} onChange={(v) => set("jersey", v)} disabled={settings.recipe === "historical" && historical === false} label="Read shirt numbers"
                    hint={settings.recipe === "historical" && historical === false ? "The shirt-number model was not found on this computer." : "Suggestions only. A number is shown when the reader is confident enough."} />
                  <Toggle checked={settings.annotate} onChange={(v) => set("annotate", v)} label="Create an annotated video" hint="The video with player boxes, track numbers and team colours drawn on it." />
                  <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-900/50"><ModelSummary settings={settings} synthetic={synthetic} /></div>
                  <AdvancedSettings settings={settings} set={set} video={video} />
                  {!ready && models && <Notice>The selected analysis needs the original {scripted ? "appearance model" : "detector and appearance model"}. Check <code>FOULPRAISAL_ORIGINAL_AI</code> and the private weights.</Notice>}
                  {["failed", "cancelled"].includes(shown?.status) && !again && (
                    <Notice>{shown.status === "failed" ? <><b>The last analysis failed.</b> {shown.error}</> : "The last analysis was stopped."}</Notice>
                  )}
                  <button className="btn btn-primary btn-lg w-full" disabled={!ready || needsFold || noFrames || invalidConfidence || lab.offline} onClick={run}><Play size={18} />Analyse video</button>
                  {invalidConfidence && <p className="hint text-amber-700 dark:text-amber-300">Set detection thresholds between {floor.toFixed(2)} and 0.99.</p>}
                  {needsFold && <p className="hint text-amber-700 dark:text-amber-300">Open Advanced settings and choose the held-out match for this research model.</p>}
                  {canReadDigits && <Toggle checked={settings.visible_digits} onChange={(v) => set("visible_digits", v)}
                    label="Use visible digits for suggestions · experimental"
                    hint="Checks real frames for repeated dark digits on bright shirts. The classifier is kept for comparison. Turn off to use its decisions." />}
                  {noFrames && <p className="hint text-amber-700 dark:text-amber-300">Choose at least one frame count for the shirt-number reader.</p>}
                  {["failed", "cancelled"].includes(shown?.status) && <button className="btn w-full" onClick={() => retry(shown.id)}><RefreshCw size={14} />Retry with the same settings</button>}
                  {again && <button className="btn w-full" onClick={() => setAgain(false)}>Keep the current analysis</button>}
                </div>
              </Card>
            )}

            {shown && !showSettings && (
              <Card title={running ? "Analysing" : "Analysis"} right={<JobChip status={shown.status} />}>
                {running ? <Progress job={shown} onCancel={cancel} /> : (
                  <div className="space-y-4">
                    <div className={`rounded-xl border p-4 ${flow.next.step === "results" ? "border-green-200 bg-green-50 dark:border-green-900 dark:bg-green-950/30" : "border-blue-200 bg-blue-50 dark:border-blue-900 dark:bg-blue-950/30"}`}>
                      <p className="flex items-center gap-2 text-sm font-semibold"><CircleDot size={15} />Next: {flow.next.title}</p>
                      <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">{flow.next.text}</p>
                      {flow.next.to && <Link to={flow.next.to} className="btn btn-primary mt-3">{flow.next.action}<ArrowRight size={15} /></Link>}
                      {flow.calibrated && flow.measured && <Link to="/tactical" className="btn ml-2 mt-3">Tactical view</Link>}
                      {results && report.player_table.length > 0 && <Link to="/review" className="btn mt-3 w-full">Review a player</Link>}
                    </div>
                    <ModelSummary stages={results ? manifest?.stages : null} settings={{ detector: shown.config.detector, jersey: !!shown.config.jersey, visible_digits: shown.config.visible_digits, recipe: shown.config.jersey?.recipe, fold: shown.config.jersey?.fold }} synthetic={synthetic} />
                    {results && <GeometryReview report={report} freshness={freshness} busy={lab.busy || redrawing}
                      refine={makeCopy(api.refineGeometry)} correctPan={makeCopy(api.correctPan)}
                      refineTouchline={makeCopy(api.refineTouchline)} />}
                    <button className="btn w-full" onClick={() => setAgain(true)}><RefreshCw size={14} />Analyse again with other settings</button>
                  </div>
                )}
              </Card>
            )}

            {videoJobs.length > 1 && (
              <Advanced title={`Analyses of this video (${videoJobs.length})`}>
                <ul className="divide-y divide-slate-100 text-sm dark:divide-slate-700">
                  {videoJobs.map((j) => (
                    <li key={j.id} className="flex items-center justify-between gap-2 py-2">
                      <span className="tabular-nums text-slate-600 dark:text-slate-300">{(j.created || "").slice(0, 16).replace("T", " ")}{analysisKind(j) && ` · ${analysisKind(j)}`}{j.config.jersey ? " · shirt numbers" : ""}</span>
                      <span className="flex items-center gap-2">
                        <JobChip status={j.status} />
                        {j.status === "succeeded" && (j.id === activeJobId ? <Chip tone="blue">shown</Chip> : <button className="btn btn-sm" onClick={() => { setActiveJobId(j.id); setTracked(j.id); }}>Show</button>)}
                      </span>
                    </li>
                  ))}
                </ul>
              </Advanced>
            )}
          </div>
        </div>
      )}
      {video && !results && !running && <p className="hint mt-5 flex items-center gap-2"><Cpu size={14} />Everything runs on this computer. Nothing is uploaded elsewhere.</p>}
    </>
  );
}
