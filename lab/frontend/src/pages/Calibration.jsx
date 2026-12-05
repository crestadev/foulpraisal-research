import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Loader2, RefreshCw, Save, Trash2, Undo2, Wand2 } from "lucide-react";
import { api } from "../lib/api.js";
import { useLab } from "../context/LabContext.jsx";
import { Card, Chip, ErrorBox, NeedAnalysis, Notice, PageHeader } from "../components/ui.jsx";
import { PitchSvg } from "../components/pitch.jsx";
import { fmt, reasonLabel } from "../lib/format.js";

// Landmark list adapted from the original calibration page, scaled to the configured pitch.
export function landmarks(L, W) {
  const pa = (W - 40.32) / 2;
  const ga = (W - 18.32) / 2;
  return [
    ["Top-left corner", 0, 0], ["Top-right corner", L, 0], ["Bottom-right corner", L, W], ["Bottom-left corner", 0, W],
    ["Centre spot", L / 2, W / 2], ["Top centre line", L / 2, 0], ["Bottom centre line", L / 2, W],
    ["Left penalty spot", 11, W / 2], ["Right penalty spot", L - 11, W / 2],
    ["Left 18-yard box, top", 0, pa], ["Left 18-yard box, bottom", 0, W - pa], ["Right 18-yard box, top", L, pa], ["Right 18-yard box, bottom", L, W - pa],
    ["Left penalty area far corner, top", 16.5, pa], ["Left penalty area far corner, bottom", 16.5, W - pa],
    ["Right penalty area far corner, top", L - 16.5, pa], ["Right penalty area far corner, bottom", L - 16.5, W - pa],
    ["Left 6-yard box, top", 0, ga], ["Left 6-yard box, bottom", 0, W - ga], ["Right 6-yard box, top", L, ga], ["Right 6-yard box, bottom", L, W - ga],
  ];
}

const GRADE = { consistent: ["green", "consistent"], marginal: ["amber", "marginal"], inconsistent: ["red", "inconsistent"], unassessed: ["slate", "unassessed"] };

function drawCross(ctx, x, y, color, label, size) {
  ctx.save();
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = Math.max(2, size / 8);
  ctx.beginPath(); ctx.moveTo(x - size, y); ctx.lineTo(x + size, y); ctx.moveTo(x, y - size); ctx.lineTo(x, y + size); ctx.stroke();
  ctx.font = `bold ${size * 1.5}px sans-serif`; ctx.fillText(String(label), x + size * 0.8, y - size * 0.8);
  ctx.restore();
}

function FrameCanvas({ src, pairs, preview, pending, probe, onPick, onSize }) {
  const canvas = useRef();
  const img = useRef(new Image());
  const [ready, setReady] = useState(0);
  useEffect(() => {
    const el = img.current;
    el.onload = () => { onSize?.([el.naturalWidth, el.naturalHeight]); setReady((r) => r + 1); };
    el.src = src;
  }, [src, onSize]);

  useEffect(() => {
    const c = canvas.current; const el = img.current;
    if (!c || !el.complete || !el.naturalWidth) return;
    c.width = el.naturalWidth; c.height = el.naturalHeight;
    const ctx = c.getContext("2d");
    ctx.drawImage(el, 0, 0);
    const size = Math.max(7, c.width / 90);
    if (preview?.ok) {
      ctx.save(); ctx.strokeStyle = "rgba(56,189,248,0.95)"; ctx.lineWidth = Math.max(2, size / 4); ctx.setLineDash([size, size / 2]);
      ctx.beginPath(); preview.pitch_outline_image.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath(); ctx.stroke(); ctx.restore();
      preview.per_point.forEach((p) => {
        const [bx, by] = p.back_projected_image;
        ctx.save(); ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2; ctx.beginPath();
        ctx.moveTo(bx, by - size); ctx.lineTo(bx + size, by); ctx.lineTo(bx, by + size); ctx.lineTo(bx - size, by); ctx.closePath(); ctx.stroke(); ctx.restore();
      });
    }
    pairs.forEach((p, i) => {
      const d = preview?.per_point?.[i];
      drawCross(ctx, p.image[0], p.image[1], d && !d.inlier ? "#ef4444" : "#22c55e", i + 1, size);
    });
    if (pending) drawCross(ctx, pending[0], pending[1], "#f59e0b", "?", size);
    if (probe) drawCross(ctx, probe.image[0], probe.image[1], probe.status === "ok" ? "#a78bfa" : "#f97316", "probe", size);
  }, [ready, pairs, preview, pending, probe]);

  return (
    <canvas ref={canvas} className="block h-auto w-full cursor-crosshair rounded-md border border-slate-300 bg-slate-100 dark:border-slate-700 dark:bg-slate-900" aria-label="Video frame"
      onClick={(e) => {
        const r = canvas.current.getBoundingClientRect();
        onPick([(e.clientX - r.left) * canvas.current.width / r.width, (e.clientY - r.top) * canvas.current.height / r.height]);
      }} />
  );
}

function Assessment({ preview }) {
  if (!preview) return <p className="text-sm text-slate-500">Add at least four correspondences to see a consistency assessment.</p>;
  if (!preview.ok) return <Notice><b>Invalid calibration ({preview.code}).</b> {preview.message}</Notice>;
  const a = preview.assessment;
  const [tone, label] = GRADE[a.consistency_grade];
  return (
    <div className="space-y-3 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <Chip tone={tone}>consistency: {label}</Chip>
        <Chip>method: {a.method.replace("_", " ")}</Chip>
        <Chip>{a.inliers}/{a.points} points used</Chip>
        <Chip tone="slate" title="Residuals describe consistency of the clicks with one homography">physical accuracy: not established</Chip>
      </div>
      <Notice tone="info">{a.statement}</Notice>
      {a.warnings.map((w) => <Notice key={w}>{w}</Notice>)}
      <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-xs">
        <dt className="text-slate-500">Fitted residual, mean / max</dt><dd className="tabular-nums">{fmt(a.fitted_residuals.pitch_m.mean, 3)} / {fmt(a.fitted_residuals.pitch_m.max, 3)} m</dd>
        <dt className="text-slate-500">Reprojection, mean / max</dt><dd className="tabular-nums">{fmt(a.fitted_residuals.image_px.mean, 2)} / {fmt(a.fitted_residuals.image_px.max, 2)} px</dd>
        <dt className="text-slate-500">Leave-one-out, median / max</dt><dd className="tabular-nums">{a.leave_one_out_m?.median != null ? `${fmt(a.leave_one_out_m.median, 2)} / ${fmt(a.leave_one_out_m.max, 2)} m` : "needs five or more points"}</dd>
        <dt className="text-slate-500">Click sensitivity, median / max</dt><dd className="tabular-nums">{fmt(a.sensitivity.median_m_per_px, 2)} / {fmt(a.sensitivity.max_m_per_px, 2)} m per px</dd>
        <dt className="text-slate-500">Pitch area spanned by the points</dt><dd className="tabular-nums">{fmt(a.pitch_coverage_fraction * 100, 0)}%</dd>
      </dl>
      <p className="text-xs text-slate-500">{a.pairing_note}</p>
    </div>
  );
}

export default function Calibration() {
  const lab = useLab();
  const { activeJobId, active, report } = lab;
  const [data, setData] = useState(null);
  const [segment, setSegment] = useState(0);
  const [pairs, setPairs] = useState([]);
  const [dims, setDims] = useState({ L: 105, W: 68 });
  const [mode, setMode] = useState("pair");
  const [pending, setPending] = useState(null);
  const [landmark, setLandmark] = useState(0);
  const [snap, setSnap] = useState(true);
  const [preview, setPreview] = useState(null);
  const [probe, setProbe] = useState(null);
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState(null);
  const [message, setMessage] = useState(null);
  const pitchRef = useRef();
  const lm = useMemo(() => landmarks(dims.L, dims.W), [dims]);

  const load = useCallback(async () => {
    if (!activeJobId || active?.status !== "succeeded") return;
    try { setData(await api.calibration(activeJobId)); } catch (e) { setError(e); }
  }, [activeJobId, active?.status]);
  useEffect(() => { load(); }, [load, report]);

  const seg = data?.segments?.find((s) => s.id === segment);
  useEffect(() => {
    const payload = seg?.saved_payload;
    setPairs(payload ? payload.image_points.map((ip, i) => ({ image: ip, pitch: payload.pitch_points[i] })) : []);
    if (payload) setDims({ L: payload.court_length, W: payload.court_width });
    setPending(null); setProbe(null); setPreview(null);
  }, [seg?.id, seg?.saved_payload]);

  const payload = useCallback(() => ({ image_points: pairs.map((p) => p.image), pitch_points: pairs.map((p) => p.pitch), court_length: dims.L, court_width: dims.W }), [pairs, dims]);
  useEffect(() => {
    if (pairs.length < 4 || pairs.some((p) => [...p.image, ...p.pitch].some((v) => !Number.isFinite(v)))) { setPreview(null); return undefined; }
    const t = setTimeout(() => api.previewCalibration(payload()).then(setPreview).catch((e) => setError(e)), 300);
    return () => clearTimeout(t);
  }, [pairs, dims, payload]);

  const pitchPoint = (e) => {
    const svg = pitchRef.current; const r = svg.getBoundingClientRect();
    let x = ((e.clientX - r.left) / r.width) * (dims.L + 3) - 1.5; let y = ((e.clientY - r.top) / r.height) * (dims.W + 3) - 1.5;
    x = Math.min(dims.L, Math.max(0, x)); y = Math.min(dims.W, Math.max(0, y));
    if (snap) {
      const near = lm.map(([n, lx, ly]) => [Math.hypot(lx - x, ly - y), lx, ly]).sort((a, b) => a[0] - b[0])[0];
      if (near[0] < 2.5) return [near[1], near[2]];
    }
    return [Math.round(x * 100) / 100, Math.round(y * 100) / 100];
  };

  const onFrame = async (pt) => {
    setMessage(null);
    if (mode === "probe") {
      if (!preview?.ok) { setError(new Error("Fit a valid calibration (four or more points) before probing")); return; }
      const res = await api.previewCalibration({ ...payload(), probe_points: [pt] });
      setProbe({ image: pt, ...res.probes[0] });
    } else if (mode === "landmark") {
      setPairs((p) => [...p, { image: pt.map((v) => Math.round(v * 10) / 10), pitch: [lm[landmark][1], lm[landmark][2]] }]);
      setLandmark((l) => Math.min(l + 1, lm.length - 1));
    } else {
      setPending(pt.map((v) => Math.round(v * 10) / 10));
    }
  };
  const onPitch = (e) => {
    if (mode !== "pair" || !pending) return;
    setPairs((p) => [...p, { image: pending, pitch: pitchPoint(e) }]);
    setPending(null);
  };
  const edit = (i, k, j, v) => setPairs((ps) => ps.map((p, n) => (n === i ? { ...p, [k]: p[k].map((x, m) => (m === j ? Number(v) : x)) } : p)));

  const run = (name, fn) => async () => {
    setBusy(name); setError(null); setMessage(null);
    try { await fn(); } catch (e) { setError(e); } finally { setBusy(null); }
  };
  const save = run("save", async () => {
    const res = await api.saveCalibration(activeJobId, segment, payload());
    setMessage(res.reanalysis_needed ? "Saved. Statistics and the annotated video are out of date until you reanalyse." : "Saved.");
    await lab.refreshJobs(); await load(); lab.reloadReport();
  });
  const reanalyse = run("reanalyse", async () => {
    await api.reanalyse(activeJobId);
    setMessage("Reanalysis finished without running detection or tracking. The annotated video is marked stale until it is re-rendered in the Workspace.");
    lab.reloadReport(); await load();
  });
  const remove = run("delete", async () => { await api.deleteCalibration(activeJobId, segment); await load(); lab.reloadReport(); setMessage("Calibration removed. Reanalyse to apply."); });
  const loadDemo = () => {
    const p = data?.demo_payloads?.[String(segment)];
    if (!p) return;
    setPairs(p.image_points.map((ip, i) => ({ image: ip, pitch: p.pitch_points[i] })));
    setDims({ L: p.court_length, W: p.court_width });
  };

  if (!activeJobId || active?.status !== "succeeded") return (<><PageHeader title="Pitch calibration" /><NeedAnalysis /></>);

  const reasons = report?.player_table?.reduce((acc, p) => { Object.entries(p.missing_by_reason || {}).forEach(([k, v]) => { acc[k] = (acc[k] || 0) + v; }); return acc; }, {}) || {};
  const warnReasons = ["extrapolated", "outside_pitch", "behind_horizon", "non_finite", "segment_not_calibrated", "camera_unreliable"].filter((k) => reasons[k]);
  const fresh = data?.freshness;

  return (
    <>
      <PageHeader title="Pitch calibration" subtitle="Pair image points with pitch coordinates for one camera segment. One homography is fitted from your points and used for both the assessment and every player projection. Reanalysis never re-runs detection."
        actions={<>
          {seg?.saved_payload && <button className="btn btn-danger" onClick={remove} disabled={busy}><Trash2 size={13} />Remove saved</button>}
          <button className="btn" onClick={save} disabled={busy || !preview?.ok}>{busy === "save" ? <Loader2 size={13} className="animate-spin" /> : <Save size={13} />}Save to segment {segment}</button>
          <button className="btn btn-primary" onClick={reanalyse} disabled={busy}>{busy === "reanalyse" ? <Loader2 size={13} className="animate-spin" /> : <RefreshCw size={13} />}Reanalyse</button>
        </>} />
      <div className="mb-4 space-y-2"><ErrorBox error={error} />{message && <Notice tone="info">{message}</Notice>}
        {fresh && !fresh.report_matches_calibration && <Notice><b>Statistics are out of date.</b> The saved calibration differs from the one used for the current report. Reanalyse to apply it.</Notice>}</div>

      <Card title="Camera segments" subtitle="A calibration describes the first frame of its segment. Cuts, zoom and unrecoverable tracking loss start a new segment that has no calibration until you provide one." className="mb-4">
        <div className="flex flex-wrap gap-2">
          {data?.segments?.map((s) => (
            <button key={s.id} onClick={() => setSegment(s.id)} className={`btn ${segment === s.id ? "!border-sky-600 !bg-sky-50 dark:!bg-sky-950/40" : ""}`}>
              Segment {s.id} <span className="text-xs text-slate-500">frames {s.start}–{s.end} · {s.started_by.replaceAll("_", " ")}</span>
              {s.saved_payload ? (s.diagnostics?.ok ? <Chip tone="green">calibrated</Chip> : <Chip tone="red">invalid</Chip>) : <Chip tone="amber">uncalibrated</Chip>}
            </button>
          ))}
        </div>
      </Card>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Video frame" subtitle={`Segment ${segment} reference frame ${seg?.start ?? ""}. Green: used. Red: excluded as an outlier. Blue diamonds: reprojection of the pitch points. Dashed: projected pitch outline.`}
          right={<div className="flex gap-1">{[["pair", "Image → pitch"], ["landmark", "Landmark → image"], ["probe", "Probe"]].map(([m, l]) => (
            <button key={m} className={`btn !py-1 text-xs ${mode === m ? "!border-sky-600 !bg-sky-50 dark:!bg-sky-950/40" : ""}`} onClick={() => { setMode(m); setPending(null); }}>{l}</button>))}</div>}>
          <FrameCanvas src={api.urls.jobFrame(activeJobId, { segment })} pairs={pairs} preview={preview} pending={pending} probe={probe} onPick={onFrame} />
          <p className="mt-2 text-xs text-slate-500">
            {mode === "pair" && (pending ? "Now click the matching spot on the pitch diagram." : "Click a point on the frame, then the same point on the pitch diagram.")}
            {mode === "landmark" && "Choose a landmark on the right, then click it on the frame. The pitch point is filled in for you."}
            {mode === "probe" && "Click anywhere on the frame to see where it projects and whether that projection would be trusted."}
          </p>
          {probe && (
            <div className={`mt-2 rounded-md px-3 py-2 text-xs ${probe.status === "ok" ? "info" : "note"}`}>
              Probe at ({probe.image.map((v) => v.toFixed(0)).join(", ")}) px: <b>{probe.status === "ok" ? "trusted" : reasonLabel(probe.status)}</b>
              {probe.x_m != null && ` · pitch (${probe.x_m.toFixed(1)}, ${probe.y_m.toFixed(1)}) m`}
              {probe.status === "extrapolated" && " · excluded from trusted statistics by default"}
              {probe.status !== "ok" && probe.status !== "extrapolated" && " · no coordinates are produced"}
            </div>
          )}
        </Card>
        <Card title="Pitch" subtitle="Dimensions are configurable. Landmark hints are faint dots; free clicks snap to a landmark within 2.5 m when snapping is on.">
          <div className="mb-3 grid grid-cols-4 items-end gap-2">
            <div><label className="label">Length (m)</label><input type="number" className="input" min={20} max={130} step={0.1} value={dims.L} onChange={(e) => setDims((d) => ({ ...d, L: Number(e.target.value) }))} /></div>
            <div><label className="label">Width (m)</label><input type="number" className="input" min={20} max={100} step={0.1} value={dims.W} onChange={(e) => setDims((d) => ({ ...d, W: Number(e.target.value) }))} /></div>
            <label className="flex items-center gap-1 pb-2 text-xs"><input type="checkbox" checked={snap} onChange={(e) => setSnap(e.target.checked)} />Snap</label>
            <button className="btn" onClick={loadDemo} disabled={!data?.demo_payloads?.[String(segment)]} title="Available for the synthetic demonstration only"><Wand2 size={13} />Demo points</button>
          </div>
          {mode === "landmark" && (
            <select className="input mb-2" value={landmark} onChange={(e) => setLandmark(Number(e.target.value))} aria-label="Landmark">
              {lm.map(([n], i) => <option key={n} value={i}>{n}</option>)}
            </select>
          )}
          <PitchSvg length={dims.L} width={dims.W} svgRef={pitchRef} onClick={onPitch} className={mode === "pair" && pending ? "cursor-crosshair ring-2 ring-amber-400" : ""}>
            {lm.map(([n, x, y]) => <circle key={n} cx={x} cy={y} r="0.8" fill="rgba(255,255,255,0.3)" />)}
            {preview?.ok && preview.per_point.map((p) => <path key={`r${p.index}`} d={`M${p.projected_pitch[0]},${p.projected_pitch[1] - 1.2} l1.2,1.2 l-1.2,1.2 l-1.2,-1.2 z`} fill="none" stroke="#7dd3fc" strokeWidth="0.3" />)}
            {preview?.ok && probe?.x_m != null && <circle cx={probe.x_m} cy={probe.y_m} r="1.2" fill={probe.status === "ok" ? "#a78bfa" : "#f97316"} />}
            {pairs.map((p, i) => (
              <g key={i}>
                <path d={`M${p.pitch[0] - 1.2},${p.pitch[1]} h2.4 M${p.pitch[0]},${p.pitch[1] - 1.2} v2.4`} stroke={preview?.per_point?.[i] && !preview.per_point[i].inlier ? "#ef4444" : "#4ade80"} strokeWidth="0.45" />
                <text x={p.pitch[0] + 1.4} y={p.pitch[1] - 1.2} fontSize="2.6" fill="white" fontFamily="sans-serif">{i + 1}</text>
              </g>
            ))}
          </PitchSvg>
        </Card>
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-2">
        <Card title="Correspondences" right={<div className="flex gap-2"><button className="btn !py-1" onClick={() => setPairs((p) => p.slice(0, -1))} disabled={!pairs.length}><Undo2 size={12} />Undo</button><button className="btn !py-1" onClick={() => setPairs([])} disabled={!pairs.length}>Clear</button></div>}>
          {pairs.length === 0 ? <p className="text-sm text-slate-500">No points yet. Use at least four, spread across the pitch, and six or more for outlier rejection and a leave-one-out check.</p> : (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead><tr className="border-b border-slate-200 dark:border-slate-700"><th className="th">#</th><th className="th">Image x</th><th className="th">Image y</th><th className="th">Pitch x (m)</th><th className="th">Pitch y (m)</th><th className="th">Err (m)</th><th className="th">Err (px)</th><th className="th">LOO (m)</th><th className="th" /></tr></thead>
                <tbody>
                  {pairs.map((p, i) => {
                    const d = preview?.per_point?.[i];
                    return (
                      <tr key={i} className={d && !d.inlier ? "bg-red-50 dark:bg-red-950/30" : ""}>
                        <td className="td">{i + 1}</td>
                        {[["image", 0], ["image", 1], ["pitch", 0], ["pitch", 1]].map(([k, j]) => (
                          <td key={`${k}${j}`} className="td"><input type="number" className="input !w-20 !px-1.5 !py-0.5 text-xs" value={p[k][j]} step="0.1" onChange={(e) => edit(i, k, j, e.target.value)} /></td>))}
                        <td className="td">{d ? fmt(d.error_m, 3) : "—"}</td><td className="td">{d ? fmt(d.error_px, 2) : "—"}</td><td className="td">{d?.leave_one_out_m != null ? fmt(d.leave_one_out_m, 2) : "—"}</td>
                        <td className="td"><button className="btn !px-1.5 !py-0.5" aria-label={`Remove point ${i + 1}`} onClick={() => setPairs((ps) => ps.filter((_, n) => n !== i))}><Trash2 size={11} /></button></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </Card>
        <Card title="Consistency assessment and projection warnings">
          <Assessment preview={pairs.length < 4 ? null : preview} />
          {warnReasons.length > 0 && (
            <div className="mt-4">
              <h3 className="mb-1 flex items-center gap-1"><AlertTriangle size={14} className="text-amber-500" />Samples excluded in the current report</h3>
              <ul className="space-y-0.5 text-xs text-slate-600 dark:text-slate-300">
                {warnReasons.map((k) => <li key={k}>{reasons[k]} × {reasonLabel(k)}</li>)}
              </ul>
              <p className="mt-1 text-xs text-slate-500">Extrapolated coordinates are excluded from trusted movement statistics by default.</p>
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
