import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, ChevronLeft, ChevronRight, Crosshair, Loader2, RotateCcw, Save, Trash2, Undo2, Wand2 } from "lucide-react";
import { api } from "../lib/api.js";
import { useLab } from "../context/LabContext.jsx";
import { Advanced, Card, Chip, ErrorBox, NeedAnalysis, Notice, PageHeader } from "../components/ui.jsx";
import { PitchSvg } from "../components/pitch.jsx";
import { fmt, reasonLabel } from "../lib/format.js";
import { calibrationBody, fitQuality, landmarkAt, landmarks, nearestLandmark, restorePoints } from "../lib/landmarks.js";
import { fmtClock, redrawLayers } from "../lib/workflow.js";

const LINE = "#ff2bd6";
const snapUsable = (ranges, f) => {
  if (!ranges?.length) return f;
  let best = ranges[0][0];
  ranges.forEach(([a, b]) => { const c = Math.min(b, Math.max(a, f)); if (Math.abs(c - f) < Math.abs(best - f)) best = c; });
  return best;
};

function marker(ctx, x, y, color, label, size) {
  ctx.save();
  ctx.lineWidth = Math.max(2, size / 5);
  ctx.strokeStyle = "rgba(0,0,0,0.75)";
  ctx.beginPath(); ctx.arc(x, y, size, 0, Math.PI * 2); ctx.stroke();
  ctx.strokeStyle = color; ctx.lineWidth = Math.max(1.5, size / 8);
  ctx.beginPath(); ctx.arc(x, y, size, 0, Math.PI * 2); ctx.moveTo(x - size * 1.7, y); ctx.lineTo(x - size * 0.4, y); ctx.moveTo(x + size * 0.4, y); ctx.lineTo(x + size * 1.7, y);
  ctx.moveTo(x, y - size * 1.7); ctx.lineTo(x, y - size * 0.4); ctx.moveTo(x, y + size * 0.4); ctx.lineTo(x, y + size * 1.7); ctx.stroke();
  ctx.font = `bold ${size * 1.9}px sans-serif`; ctx.lineWidth = 3; ctx.strokeStyle = "rgba(0,0,0,0.8)"; ctx.fillStyle = color;
  ctx.strokeText(String(label), x + size * 1.3, y - size * 1.2); ctx.fillText(String(label), x + size * 1.3, y - size * 1.2);
  ctx.restore();
}

// The video frame with markers, projected pitch lines and a magnifier that follows the pointer.
function Frame({ src, markers, lines, region, pending, probe, locked, onPick }) {
  const canvas = useRef();
  const lens = useRef();
  const img = useRef(null);
  const [ready, setReady] = useState(0);
  const [hover, setHover] = useState(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const el = new Image();
    setFailed(false);
    el.onload = () => { img.current = el; setReady((r) => r + 1); };
    el.onerror = () => setFailed(true);
    el.src = src;
    return () => { el.onload = null; el.onerror = null; };
  }, [src]);

  useEffect(() => {
    const c = canvas.current; const el = img.current;
    if (!c || !el) return;
    c.width = el.naturalWidth; c.height = el.naturalHeight;
    const ctx = c.getContext("2d");
    ctx.drawImage(el, 0, 0);
    const size = Math.max(6, c.width / 140);
    if (region?.length >= 3) {
      ctx.save();
      ctx.beginPath();
      region.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      ctx.closePath();
      ctx.fillStyle = "rgba(34,211,238,0.12)";
      ctx.fill();
      ctx.strokeStyle = "#67e8f9";
      ctx.setLineDash([size, size / 2]);
      ctx.lineWidth = size / 3;
      ctx.stroke();
      ctx.restore();
    }
    if (lines?.length) {
      ctx.save(); ctx.lineJoin = "round";
      [["rgba(0,0,0,0.55)", size / 1.6], [LINE, size / 3.2]].forEach(([color, w]) => {
        ctx.strokeStyle = color; ctx.lineWidth = Math.max(1.5, w);
        lines.forEach((line) => { ctx.beginPath(); line.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); });
      });
      ctx.restore();
    }
    (markers || []).forEach((m) => marker(ctx, m.x, m.y, m.bad ? "#ef4444" : "#22c55e", m.label, size));
    if (pending) marker(ctx, pending[0], pending[1], "#f59e0b", "?", size);
    if (probe) marker(ctx, probe.image[0], probe.image[1], probe.status === "ok" ? "#a78bfa" : "#f97316", "", size);
  }, [ready, markers, lines, region, pending, probe]);

  useEffect(() => {
    const l = lens.current; const c = canvas.current;
    if (!l || !c || !hover) return;
    const ctx = l.getContext("2d");
    const zoom = 4; const span = l.width / zoom;
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, l.width, l.height);
    ctx.drawImage(c, hover.x - span / 2, hover.y - span / 2, span, span, 0, 0, l.width, l.height);
    ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(l.width / 2, 0); ctx.lineTo(l.width / 2, l.height / 2 - 6); ctx.moveTo(l.width / 2, l.height / 2 + 6); ctx.lineTo(l.width / 2, l.height);
    ctx.moveTo(0, l.height / 2); ctx.lineTo(l.width / 2 - 6, l.height / 2); ctx.moveTo(l.width / 2 + 6, l.height / 2); ctx.lineTo(l.width, l.height / 2); ctx.stroke();
  }, [hover, ready, markers, lines, pending]);

  const at = (e) => {
    const r = canvas.current.getBoundingClientRect();
    return { x: ((e.clientX - r.left) * canvas.current.width) / r.width, y: ((e.clientY - r.top) * canvas.current.height) / r.height, left: e.clientX - r.left < r.width / 2 };
  };
  if (failed) return <Notice>This frame could not be read from the video.</Notice>;
  return (
    <div className="relative">
      <canvas ref={canvas} className={`block h-auto w-full rounded-xl bg-slate-900 ${locked ? "cursor-default" : "cursor-crosshair"}`} aria-label="Video frame"
        onMouseMove={(e) => setHover(at(e))} onMouseLeave={() => setHover(null)}
        onClick={(e) => { if (!locked) { const p = at(e); onPick([Math.round(p.x * 10) / 10, Math.round(p.y * 10) / 10]); } }} />
      {!ready && <div className="absolute inset-0 flex items-center justify-center"><Loader2 className="animate-spin text-white/70" /></div>}
      {hover && !locked && <canvas ref={lens} width={168} height={168} className={`pointer-events-none absolute top-3 rounded-xl border-2 border-white shadow-lg ${hover.left ? "right-3" : "left-3"}`} aria-hidden />}
    </div>
  );
}

function ShotStrip({ shots, jobId, segment, onSelect, fps }) {
  const [all, setAll] = useState(false);
  const major = (s) => s.usable_frames >= fps && (s.mean_people ?? 0) >= 4;
  const main = shots.filter(major);
  const list = all || !main.length ? shots : shots.filter((s) => major(s) || s.id === segment || s.saved_payload);
  const hidden = shots.length - list.length;
  return (
    <Card title="Camera shot" subtitle="The video switches between cameras, and each shot needs its own calibration. Calibrate the wide shots of live play. Skip replays: they repeat play that is already measured, often in slow motion, and the lab cannot tell them apart." className="mb-5">
      <div className="flex gap-3 overflow-x-auto pb-1">
        {list.map((s) => (
          <button key={s.id} onClick={() => onSelect(s.id)} aria-pressed={segment === s.id}
            className={`w-44 shrink-0 overflow-hidden rounded-xl border-2 text-left transition ${segment === s.id ? "border-blue-600 shadow-md" : "border-transparent hover:border-slate-300 dark:hover:border-slate-600"}`}>
            <img src={api.urls.jobFrame(jobId, { index: s.usable_ranges?.[0]?.[0] ?? s.start, width: 352 })} alt="" loading="lazy" className="aspect-video w-full bg-slate-900 object-cover" />
            <div className="px-2 py-1.5">
              <p className="flex items-center justify-between text-sm font-semibold">Shot {s.id + 1}
                {s.saved_payload ? <Chip tone={s.diagnostics?.ok ? "green" : "red"}>{s.diagnostics?.ok ? "calibrated" : "invalid"}</Chip> : null}</p>
              <p className="hint">{fmtClock(s.start_s)} · {(s.frames / fps).toFixed(1)} s{s.mean_people != null ? ` · ${Math.round(s.mean_people)} players` : ""}</p>
            </div>
          </button>
        ))}
      </div>
      {(hidden > 0 || all) && main.length > 0 && (
        <button className="hint mt-2 font-semibold text-blue-600 hover:underline dark:text-blue-400" onClick={() => setAll(!all)}>
          {all ? "Show only the main shots" : `Show ${hidden} more short shots or shots with few players`}
        </button>
      )}
    </Card>
  );
}

function Diagnostics({ preview, pairs, edit, removeAt, lm, probeMode, setProbeMode, probe, shot, data, report, onRemoveSaved, busy, pre }) {
  const a = preview?.ok ? preview.assessment : null;
  const reasons = (report?.player_table || []).reduce((acc, p) => { Object.entries(p.missing_by_reason || {}).forEach(([k, v]) => { acc[k] = (acc[k] || 0) + v; }); return acc; }, {});
  const H = preview?.ok ? preview.calibration.homography_image_to_pitch : null;
  return (
    <Advanced title="Advanced diagnostics" hint="point table, residuals, probe, homography" className="mt-5 bg-white dark:bg-slate-800">
      <div className="space-y-6">
        <div>
          <h3 className="mb-2">Point pairs</h3>
          {pairs.length === 0 ? <p className="hint">No points yet.</p> : (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead><tr className="border-b border-slate-200 dark:border-slate-700">{["#", "Landmark", "Image x", "Image y", "Pitch x (m)", "Pitch y (m)", "Misfit (m)", "Misfit (px)", "Left out (m)", ""].map((h) => <th key={h} className="th">{h}</th>)}</tr></thead>
                <tbody>
                  {pairs.map((p, i) => {
                    const d = preview?.per_point?.[i];
                    return (
                      <tr key={i} className={d && !d.inlier ? "bg-red-50 dark:bg-red-950/30" : ""}>
                        <td className="td">{i + 1} · F{p.frame}</td><td className="td">{landmarkAt(lm, p.pitch)?.label || "free point"}</td>
                        {[["image", 0], ["image", 1], ["pitch", 0], ["pitch", 1]].map(([k, j]) => (
                          <td key={`${k}${j}`} className="td"><input type="number" className="input !w-24 !rounded-lg !px-1.5 !py-0.5 text-xs" value={p[k][j]} step="0.1" onChange={(e) => edit(i, k, j, e.target.value)} aria-label={`${k} ${j ? "y" : "x"} of point ${i + 1}`} /></td>))}
                        <td className="td">{d ? fmt(d.error_m, 3) : "—"}</td><td className="td">{d ? fmt(d.error_px, 2) : "—"}</td><td className="td">{d?.leave_one_out_m != null ? fmt(d.leave_one_out_m, 2) : "—"}</td>
                        <td className="td"><button className="btn btn-sm" aria-label={`Remove point ${i + 1}`} onClick={() => removeAt(i)}><Trash2 size={11} /></button></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <p className="hint mt-1">Misfit: how far a point lies from the fitted solution. Left out: its error when the solution is fitted without it (needs five or more points).</p>
            </div>
          )}
        </div>
        {a && (
          <div>
            <h3 className="mb-2">Consistency of the fit</h3>
            <dl className="grid max-w-2xl grid-cols-2 gap-x-6 gap-y-1 text-xs">
              <dt className="text-slate-500">Method, points used</dt><dd>{a.method.replace("_", " ")}, {a.inliers} of {a.points}</dd>
              <dt className="text-slate-500">Misfit, mean / max</dt><dd className="tabular-nums">{fmt(a.fitted_residuals.pitch_m.mean, 3)} / {fmt(a.fitted_residuals.pitch_m.max, 3)} m</dd>
              <dt className="text-slate-500">Left-one-out error, median / max</dt><dd className="tabular-nums">{a.leave_one_out_m?.median != null ? `${fmt(a.leave_one_out_m.median, 2)} / ${fmt(a.leave_one_out_m.max, 2)} m` : "needs five or more points"}</dd>
              <dt className="text-slate-500">Effect of a 1 px click error, median / max</dt><dd className="tabular-nums">{fmt(a.sensitivity.median_m_per_px, 2)} / {fmt(a.sensitivity.max_m_per_px, 2)} m</dd>
              <dt className="text-slate-500">Share of the pitch between the points</dt><dd className="tabular-nums">{fmt(a.pitch_coverage_fraction * 100, 0)}%</dd>
            </dl>
            <p className="hint mt-2 max-w-3xl">{a.statement} {a.pairing_note}</p>
            {H && <pre className="mt-2 overflow-x-auto rounded-lg bg-slate-100 p-2 text-[11px] dark:bg-slate-900">{H.map((r) => r.map((v) => v.toExponential(5).padStart(13)).join(" ")).join("\n")}</pre>}
          </div>
        )}
        <div>
          <h3 className="mb-2">Probe</h3>
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={probeMode} onChange={(e) => setProbeMode(e.target.checked)} />Clicking the video shows where that spot lands on the pitch instead of adding a point</label>
          {probe && <p className="mt-1 text-xs">({probe.image.map((v) => v.toFixed(0)).join(", ")}) px: <b>{probe.status === "ok" ? "measured" : reasonLabel(probe.status)}</b>{probe.x_m != null && ` at (${probe.x_m.toFixed(1)}, ${probe.y_m.toFixed(1)}) m`}{probe.status === "extrapolated" && ", not used for statistics"}</p>}
        </div>
        {!pre && (
          <div>
            <h3 className="mb-2">Camera tracking in this shot</h3>
            <p className="text-xs text-slate-600 dark:text-slate-300">Frames {shot.start} to {shot.end}. Camera position known on {shot.usable_frames} of {shot.frames} frames. Started by: {shot.started_by.replaceAll("_", " ")}.
              Whole video: {Object.entries(data.camera_state_counts || {}).map(([k, v]) => `${v} ${k.replaceAll("_", " ")}`).join(", ")}.</p>
            {Object.keys(reasons).length > 0 && <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">Player samples without a position in the current results: {Object.entries(reasons).map(([k, v]) => `${v} ${reasonLabel(k)}`).join(", ")}.</p>}
          </div>
        )}
        <div className="flex flex-wrap gap-2">
          {shot.saved_payload && <button className="btn btn-sm btn-danger" onClick={onRemoveSaved} disabled={!!busy}><Trash2 size={13} />{pre ? "Remove the saved calibration" : "Remove this shot's saved calibration"}</button>}
        </div>
      </div>
    </Advanced>
  );
}

export default function Calibration() {
  const { activeVideoId, activeJobId } = useLab();
  return <CalibrationEditor key={activeJobId ?? activeVideoId} />;
}

function CalibrationEditor() {
  const lab = useLab();
  const { activeJobId, active, videos, jobs, activeVideoId } = lab;
  const [data, setData] = useState(null);
  const [segment, setSegment] = useState(null);
  const [frame, setFrame] = useState(0);
  const [markFrame, setMarkFrame] = useState(null);
  const [pairs, setPairs] = useState([]);
  const [dims, setDims] = useState({ L: 105, W: 68 });
  const [pendingLm, setPendingLm] = useState(null);
  const [pendingImg, setPendingImg] = useState(null);
  const [preview, setPreview] = useState(null);
  const [probeMode, setProbeMode] = useState(false);
  const [probe, setProbe] = useState(null);
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState(null);
  const [applied, setApplied] = useState(null);
  const [dirty, setDirty] = useState(false);
  const pitchRef = useRef();
  const lm = useMemo(() => landmarks(dims.L, dims.W), [dims]);
  const video = videos.find((v) => v.id === activeVideoId) || null;
  const videoJob = video ? jobs.find((j) => j.type === "analysis" && j.status === "succeeded" && j.video_id === video.id) : null;
  // Before its first finished analysis a video is calibrated on its own, on one frame. Afterwards the calibration belongs to the analysis, shot by shot.
  const pre = !!video && !videoJob;
  const videoId = pre ? video.id : null;
  const ok = pre || (!!activeJobId && active?.status === "succeeded" && !active.video_missing);
  const report = pre ? null : lab.report;
  const freshness = pre ? null : lab.freshness;
  const rate = (pre ? video.fps : report?.timing?.fps) || 25;
  const fps = Math.max(1, Math.round(rate));

  const load = useCallback(async () => {
    if (!ok) return null;
    try { const d = await (pre ? api.videoCalibration(videoId) : api.calibration(activeJobId)); setData(d); return d; } catch (e) { setError(e); return null; }
  }, [activeJobId, ok, pre, videoId]);
  useEffect(() => { setData(null); setSegment(null); load(); }, [load]);

  const shots = data?.segments || [];
  const shot = shots.find((s) => s.id === segment) || null;
  useEffect(() => {
    if (!shots.length || shot) return;
    const major = shots.filter((s) => s.usable_frames >= fps && (s.mean_people ?? 0) >= 4);
    setSegment((major.find((s) => !s.saved_payload) || major[0] || shots.find((s) => s.usable_frames > 0) || shots[0]).id);
  }, [shots, shot, fps]);

  // Selecting a shot loads its saved points, or starts empty on the shot's first usable frame.
  useEffect(() => {
    if (!shot) return;
    const saved = shot.saved_payload;
    const start = snapUsable(shot.usable_ranges, saved?.frame_indices?.[0] ?? saved?.frame_index ?? shot.start);
    setPairs(saved ? restorePoints(saved, start) : []);
    if (saved) setDims({ L: saved.court_length, W: saved.court_width });
    setMarkFrame(saved ? start : null); setFrame(start);
    setPendingLm(null); setPendingImg(null); setProbe(null); setPreview(null); setDirty(false); setApplied(null); setError(null);
  }, [shot?.id, activeJobId, videoId]); // eslint-disable-line react-hooks/exhaustive-deps

  const marking = !pre || markFrame === null || frame === markFrame;
  useEffect(() => { setPendingImg(null); setProbe(null); }, [frame]);
  const body = useCallback(() => calibrationBody(pairs, dims, frame, pre), [pairs, dims, frame, pre]);
  const fit = useCallback((extra) => (pre ? api.previewVideoCalibration(videoId, { ...body(), ...extra }) : api.previewShotCalibration(activeJobId, segment, { ...body(), ...extra })),
    [pre, videoId, activeJobId, segment, body]);
  const valid = pairs.length >= 4 && pairs.every((p) => [...p.image, ...p.pitch].every(Number.isFinite));
  useEffect(() => {
    setPreview(null);
    if (!valid || segment === null) return undefined;
    let stale = false;
    const t = setTimeout(() => {
      fit({ view_frame: frame }).then((d) => { if (!stale) setPreview(d); }).catch((e) => { if (!stale) setError(e); });
    }, 200);
    return () => { stale = true; clearTimeout(t); };
  }, [valid, fit, frame, segment]);

  const addPair = (image, landmark) => {
    setPairs((p) => [...p.filter((q) => !landmarkAt([landmark], q.pitch)), { image, pitch: [landmark.x, landmark.y], frame }]);
    if (markFrame === null) setMarkFrame(frame);
    setPendingLm(null); setPendingImg(null); setDirty(true); setApplied(null);
  };
  const onFrame = async (pt) => {
    setError(null);
    if (probeMode) {
      if (!preview?.ok) { setError("Mark at least four landmarks before probing."); return; }
      try { const res = await fit({ probe_points: [pt], view_frame: frame }); setProbe({ image: pt, ...res.probes[0] }); } catch (e) { setError(e); }
      return;
    }
    if (pendingLm) addPair(pt, pendingLm); else setPendingImg(pt);
  };
  const onPitch = (e) => {
    const r = pitchRef.current.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * (dims.L + 3) - 1.5; const y = ((e.clientY - r.top) / r.height) * (dims.W + 3) - 1.5;
    const hit = nearestLandmark(lm, x, y, 3.5);
    if (!hit || !marking) return;
    setError(null);
    if (pendingImg) addPair(pendingImg, hit); else setPendingLm((cur) => (cur?.index === hit.index ? null : hit));
  };
  const undo = () => { if (pendingLm || pendingImg) { setPendingLm(null); setPendingImg(null); } else { setPairs((p) => p.slice(0, -1)); setDirty(true); setApplied(null); } };
  const reset = () => { setPairs([]); setPendingLm(null); setPendingImg(null); setMarkFrame(null); setPreview(null); setProbe(null); setDirty(true); setApplied(null); };
  const removeAt = (i) => { setPairs((ps) => ps.filter((_, n) => n !== i)); setDirty(true); setApplied(null); };
  const edit = (i, k, j, v) => { setPairs((ps) => ps.map((p, n) => (n === i ? { ...p, [k]: p[k].map((x, m) => (m === j ? Number(v) : x)) } : p))); setDirty(true); setApplied(null); };
  useEffect(() => { if (pairs.length === 0 && markFrame !== null && !shot?.saved_payload) setMarkFrame(null); }, [pairs.length]); // eslint-disable-line react-hooks/exhaustive-deps

  // Arrow keys move the last marker by one image pixel, for landmarks that are hard to hit with the pointer.
  useEffect(() => {
    const onKey = (e) => {
      const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!step || pairs.at(-1)?.frame !== frame || !marking || ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
      e.preventDefault();
      const k = e.shiftKey ? 5 : 1;
      setPairs((ps) => ps.map((p, n) => (n === ps.length - 1 ? { ...p, image: [p.image[0] + step[0] * k, p.image[1] + step[1] * k] } : p)));
      setDirty(true); setApplied(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pairs, frame, marking]);

  const run = (name, fn) => async () => {
    setBusy(name); setError(null);
    try { await fn(); } catch (e) { setError(e); lab.reloadReport(); } finally { setBusy(null); }
  };
  const apply = run("apply", async () => {
    if (pre) {
      await api.saveVideoCalibration(videoId, body());
      setDirty(false); setApplied({ pre: true });
      await lab.refreshVideos(); await load();
      return;
    }
    await api.saveCalibration(activeJobId, segment, body());
    const res = await api.reanalyse(activeJobId);
    const measured = (res.report.player_table || []).filter((p) => p.status === "measured").length;
    setDirty(false); setApplied({ measured, total: (res.report.player_table || []).length, video: !!freshness?.annotated?.exists });
    lab.reloadReport(); await lab.refreshJobs(); await load();
  });
  const redraw = run("redraw", async () => {
    await api.annotate(activeJobId, redrawLayers(freshness, active));
    setApplied((a) => ({ ...a, video: false, redrawing: true })); await lab.refreshJobs();
  });
  const removeSaved = run("remove", async () => {
    if (pre) { await api.deleteVideoCalibration(videoId); await lab.refreshVideos(); } else { await api.deleteCalibration(activeJobId, segment); await api.reanalyse(activeJobId); lab.reloadReport(); }
    await load(); reset();
  });
  const demo = data?.demo_payloads?.[String(segment)];
  const loadDemo = () => {
    const f = snapUsable(shot.usable_ranges, demo.frame_index ?? shot.start);
    setPairs(restorePoints(demo, f));
    setDims({ L: demo.court_length, W: demo.court_width }); setMarkFrame(f); setFrame(f); setDirty(true); setApplied(null);
  };

  if (!ok) return (<><PageHeader title="Pitch Calibration" /><NeedAnalysis /></>);
  if (!data || !shot) return (<><PageHeader title="Pitch Calibration" /><ErrorBox error={error} />{!error && <p className="hint flex items-center gap-2"><Loader2 size={14} className="animate-spin" />{pre ? "Loading the video…" : "Loading the camera shots…"}</p>}</>);

  const quality = fitQuality(preview, pairs.length);
  const view = preview?.ok && preview.view?.frame === frame ? preview.view : null;
  const lines = view?.usable ? view.markings : null;
  const markers = pairs.flatMap((p, i) => {
    const point = p.frame === frame ? p.image : view?.points?.[i];
    return point ? [{ x: point[0], y: point[1], label: i + 1, bad: preview?.per_point?.[i] && !preview.per_point[i].inlier }] : [];
  });
  const step = (d) => setFrame((f) => snapUsable(shot.usable_ranges, Math.min(shot.end, Math.max(shot.start, f + d))));
  const noCamera = shot.usable_frames === 0;
  const instruction = noCamera ? "The camera could not be followed in this shot, so it cannot be calibrated. Choose another shot."
    : !marking ? (pre ? `You marked the points on frame ${markFrame}. Before the analysis all points go on that one frame.` : `You marked the points on frame ${markFrame}. This is frame ${frame}: the pink lines show the same calibration here.`)
      : probeMode ? "Probe mode: click anywhere on the video to see where that spot lands on the pitch."
        : pendingLm ? `Now click “${pendingLm.label}” in the video.`
          : pendingImg ? "Now click the matching landmark on the pitch diagram."
            : pairs.length === 0 ? "Pick a frame where the pitch lines are clear. Then click a landmark on the pitch diagram that you can see in the video."
              : pairs.length < 4 ? `Click the next landmark on the pitch diagram. ${4 - pairs.length} more needed.`
                : "Check that the pink lines lie on the painted pitch markings. Add landmarks to improve the fit, then save.";

  return (
    <>
      <PageHeader title="Pitch Calibration" subtitle="The camera sees the pitch at an angle. Mark a few known landmarks and the lab can place every player on the pitch in metres." />
      {shots.length > 1 && <ShotStrip shots={shots} jobId={activeJobId} segment={segment} onSelect={setSegment} fps={fps} />}
      {!pre && !shot.saved_payload && <p className="mb-3 text-sm text-amber-700 dark:text-amber-300">Shot {segment + 1} is uncalibrated. It contributes no measured speed or distance.</p>}
      {demo && <button className="btn mb-3" onClick={loadDemo} disabled={!!busy}><Wand2 size={14} />Fill in the demo clip's known points</button>}

      <div className={`mb-4 flex items-center gap-3 rounded-xl border px-4 py-3 text-sm font-medium ${noCamera ? "border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200" : "border-blue-200 bg-blue-50 text-blue-900 dark:border-blue-900 dark:bg-blue-950/40 dark:text-blue-100"}`} role="status">
        <Crosshair size={18} className="shrink-0" /><span className="min-w-0 flex-1">{instruction}</span>
        {!marking && <button className="btn btn-sm" onClick={() => setFrame(markFrame)}>Back to frame {markFrame}</button>}
      </div>
      <div className="mb-4"><ErrorBox error={error} /></div>
      {!pre && !shot.saved_payload && shot.projection_reasons?.status === "invalid" && (
        <div className="mb-4"><Notice>The calibration marked before the analysis could not be used for this shot: {shot.projection_reasons.message}. Mark the landmarks again here.</Notice></div>
      )}

      <div className="grid gap-5 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Card className="!p-3">
          <Frame src={pre ? api.urls.videoFrame(videoId, frame) : api.urls.jobFrame(activeJobId, { index: frame })} markers={markers} lines={lines} pending={marking ? pendingImg : null} probe={marking ? probe : null}
            region={view?.trusted_region} locked={noCamera || !marking} onPick={onFrame} />
          <div className="mt-3 flex items-center gap-2 px-1">
            <button className="btn btn-sm" onClick={() => step(-1)} aria-label="Previous frame"><ChevronLeft size={14} /></button>
            <input type="range" className="min-w-0 flex-1" min={shot.start} max={shot.end} value={frame} aria-label={pre ? "Frame of the video" : "Frame of the shot"}
              onChange={(e) => setFrame(snapUsable(shot.usable_ranges, Number(e.target.value)))} />
            <button className="btn btn-sm" onClick={() => step(1)} aria-label="Next frame"><ChevronRight size={14} /></button>
            <span className="w-36 text-right text-xs tabular-nums text-slate-500">frame {frame} · {(frame / rate).toFixed(1)} s</span>
          </div>
          <p className="hint mt-1 px-1">{markFrame === null ? "Move the slider to choose the frame to mark." : pre ? "The analysis carries this calibration through the rest of the shot." : "Move the slider to check the pink lines on other frames of this shot."}
            {pre && " If the video cuts between cameras, it covers the shot this frame belongs to. Other shots can be calibrated after the analysis."}
            {!pre && " Combine landmarks from usable frames in this shot. Each point keeps its source frame."}</p>
          {view?.trusted_region && <p className="hint mt-2">The dashed cyan outline encloses the calibration landmarks. Positions beyond it are excluded by default.</p>}
        </Card>

        <Card className="!p-3">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 px-1">
            <div className="flex items-center gap-2"><Chip tone={quality.tone}>{quality.label}</Chip><span className="text-xs text-slate-500">{pairs.length} point{pairs.length === 1 ? "" : "s"}</span></div>
            <div className="flex items-center gap-1.5 text-xs text-slate-500">
              Pitch
              <input type="number" className="input !w-16 !rounded-lg !px-1.5 !py-1 text-xs" min={20} max={130} step={0.5} value={dims.L} aria-label="Pitch length in metres" onChange={(e) => { setDims((d) => ({ ...d, L: Number(e.target.value) })); setDirty(true); }} />
              ×
              <input type="number" className="input !w-16 !rounded-lg !px-1.5 !py-1 text-xs" min={20} max={100} step={0.5} value={dims.W} aria-label="Pitch width in metres" onChange={(e) => { setDims((d) => ({ ...d, W: Number(e.target.value) })); setDirty(true); }} />
              m
            </div>
          </div>
          <PitchSvg length={dims.L} width={dims.W} svgRef={pitchRef} onClick={onPitch} className={marking && !noCamera ? "cursor-pointer" : "opacity-70"}>
            {lm.map((p) => {
              const used = pairs.findIndex((q) => landmarkAt([p], q.pitch));
              const on = pendingLm?.index === p.index;
              const bad = used >= 0 && preview?.per_point?.[used] && !preview.per_point[used].inlier;
              return (
                <g key={p.index}>
                  <title>{p.label}</title>
                  {on && <circle cx={p.x} cy={p.y} r="3.2" fill="none" stroke="#f59e0b" strokeWidth="0.5"><animate attributeName="r" values="2.2;3.6;2.2" dur="1.2s" repeatCount="indefinite" /></circle>}
                  <circle cx={p.x} cy={p.y} r={used >= 0 || on ? 1.7 : 1.25} fill={on ? "#f59e0b" : used >= 0 ? (bad ? "#ef4444" : "#22c55e") : "rgba(255,255,255,0.92)"} stroke="rgba(0,0,0,0.55)" strokeWidth="0.3" />
                  {used >= 0 && <text x={p.x} y={p.y + 0.85} fontSize="2.3" textAnchor="middle" fill="white" fontWeight="bold" fontFamily="sans-serif" pointerEvents="none">{used + 1}</text>}
                </g>
              );
            })}
            {preview?.ok && probe?.x_m != null && <circle cx={probe.x_m} cy={probe.y_m} r="1.4" fill="#a78bfa" stroke="white" strokeWidth="0.3" />}
          </PitchSvg>
          <p className="hint mt-2 px-1">{pendingLm ? pendingLm.label : quality.text || "White dots are landmarks. The top of the diagram is the far side of the pitch as the main camera sees it."}</p>
          <div className="mt-3 flex flex-wrap items-center gap-2 px-1">
            <button className="btn btn-sm" onClick={undo} disabled={!pairs.length && !pendingLm && !pendingImg}><Undo2 size={13} />Undo</button>
            <button className="btn btn-sm" onClick={reset} disabled={!pairs.length}><RotateCcw size={13} />Reset</button>
            <button className="btn btn-primary ml-auto" onClick={apply} disabled={!!busy || !preview?.ok || (!dirty && !!shot.saved_payload && (pre || freshness?.report_matches_calibration))}>
              {busy === "apply" ? <Loader2 size={15} className="animate-spin" /> : <Save size={15} />}{pre ? "Save calibration" : "Save and apply"}
            </button>
          </div>
          {pairs.at(-1)?.frame === frame && <p className="hint mt-2 px-1">Arrow keys nudge the last marker by one pixel.</p>}
        </Card>
      </div>

      {applied?.pre && (
        <div className="mt-5 rounded-xl border border-green-200 bg-green-50 px-4 py-3 text-sm text-green-900 dark:border-green-900 dark:bg-green-950/30 dark:text-green-200">
          <p className="font-semibold">Pitch calibration saved.</p>
          <p className="mt-0.5">The analysis will use it for distance and speed. Select Pitch lines in Advanced settings to draw the markings on the video.</p>
          <Link to="/" className="btn btn-primary btn-sm mt-2">Continue to the analysis<ArrowRight size={13} /></Link>
        </div>
      )}
      {applied && !applied.pre && (
        <div className="mt-5 rounded-xl border border-green-200 bg-green-50 px-4 py-3 text-sm text-green-900 dark:border-green-900 dark:bg-green-950/30 dark:text-green-200">
          <p className="font-semibold">Calibration applied to shot {segment + 1}.</p>
          <p className="mt-0.5">{applied.measured > 0 ? `${applied.measured} of ${applied.total} tracked players now have distance and speed.` : "No player could be measured yet: this shot holds too little trusted tracking. Try another shot."}
            {applied.redrawing && " The annotated video is being redrawn with your selected layers. Watch it on Overview."}</p>
          <div className="mt-2 flex flex-wrap gap-2">
            {applied.measured > 0 && <Link to="/analytics" className="btn btn-primary btn-sm">Match analytics<ArrowRight size={13} /></Link>}
            {applied.measured > 0 && <Link to="/tactical" className="btn btn-sm">Tactical view</Link>}
            {applied.video && <button className="btn btn-sm" onClick={redraw} disabled={!!busy}>Redraw annotated video</button>}
            {shots.some((s) => !s.saved_payload && s.id !== segment && s.usable_frames >= fps && (s.mean_people ?? 0) >= 4) && <span className="self-center text-xs">Other wide shots are still uncalibrated.</span>}
          </div>
        </div>
      )}
      {!applied && freshness && !freshness.report_matches_calibration && !dirty && <div className="mt-5"><Notice>A saved calibration has not been applied to the results yet. Press Save and apply.</Notice></div>}

      <Diagnostics preview={preview} pairs={pairs} edit={edit} removeAt={removeAt} lm={lm} probeMode={probeMode} setProbeMode={setProbeMode} probe={probe} shot={shot} data={data} report={report}
        onRemoveSaved={removeSaved} busy={busy} pre={pre} />
    </>
  );
}
