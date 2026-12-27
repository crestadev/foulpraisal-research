import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Download } from "lucide-react";
import { api } from "../lib/api.js";
import { useLab } from "../context/LabContext.jsx";
import { Card, Chip, ErrorBox, NeedAnalysis, PageHeader, ProvenanceBanner, Spinner, Notice } from "../components/ui.jsx";
import { MISSING, TEAM, fmt, reasonLabel } from "../lib/format.js";
import { budgetLabel, preferredBudget, shirtDescription } from "../lib/jersey.js";

const PAGE = 25;

function Pager({ offset, total, limit, onChange }) {
  return (
    <div className="flex items-center gap-2 text-xs text-slate-500">
      <button className="btn !px-2 !py-1" disabled={offset <= 0} onClick={() => onChange(Math.max(0, offset - limit))} aria-label="Previous page"><ChevronLeft size={13} /></button>
      <span className="tabular-nums">{total ? `${offset + 1}–${Math.min(offset + limit, total)} of ${total}` : "0"}</span>
      <button className="btn !px-2 !py-1" disabled={offset + limit >= total} onClick={() => onChange(offset + limit)} aria-label="Next page"><ChevronRight size={13} /></button>
    </div>
  );
}

function FrameView({ jobId, frame, record }) {
  const canvas = useRef();
  const img = useRef(new Image());
  useEffect(() => {
    const el = img.current;
    el.onload = () => {
      const c = canvas.current; if (!c) return;
      c.width = el.naturalWidth; c.height = el.naturalHeight;
      const ctx = c.getContext("2d");
      ctx.drawImage(el, 0, 0);
      ctx.lineWidth = Math.max(2, c.width / 400); ctx.font = `${Math.max(12, c.width / 60)}px sans-serif`;
      (record?.detections || []).forEach((d) => { ctx.strokeStyle = "rgba(250,204,21,0.8)"; ctx.setLineDash([6, 4]); ctx.strokeRect(d.xyxy[0], d.xyxy[1], d.xyxy[2] - d.xyxy[0], d.xyxy[3] - d.xyxy[1]); });
      ctx.setLineDash([]);
      (record?.tracks || []).forEach((t) => {
        ctx.strokeStyle = t.track_class === "referee" ? "#fde047" : TEAM[t.team || 0].color;
        ctx.strokeRect(t.xyxy[0], t.xyxy[1], t.xyxy[2] - t.xyxy[0], t.xyxy[3] - t.xyxy[1]);
        ctx.fillStyle = ctx.strokeStyle; ctx.fillText(`#${t.track_id}`, t.xyxy[0], t.xyxy[1] - 4);
      });
    };
    el.src = api.urls.jobFrame(jobId, { index: frame });
  }, [jobId, frame, record]);
  return <canvas ref={canvas} className="block h-auto w-full rounded-md border border-slate-300 bg-slate-100 dark:border-slate-700 dark:bg-slate-900" aria-label={`Frame ${frame}`} />;
}

export function TrackRole({ track }) {
  const { track_class: role, frame_class: label, primary_votes: votes, role_reason: reason } = track;
  const disagrees = label && role && label !== role;
  const peers = track.supporting_official_tracks || [];
  const summary = <>{role || MISSING}{disagrees && (
    <span className="ml-1 text-amber-700 dark:text-amber-300">Frame · {label}</span>
  )}</>;
  if (!votes || (!disagrees && Object.keys(votes).length <= 1 && !peers.length)) return summary;
  return (
    <details>
      <summary className="cursor-pointer whitespace-nowrap">{summary}</summary>
      <div className="mt-1 w-52 whitespace-normal text-slate-600 dark:text-slate-300">
        <div>Primary detections · {Object.entries(votes).map(([key, count]) => `${count} ${key}`).join(", ")}</div>
        {reason === "repeated_referee_support" && <div>Repeated referee detections in separate time windows.</div>}
        {peers.length > 0 && <div>Matching official tracks {peers.map(id => `#${id}`).join(", ")}. IDs remain separate.</div>}
      </div>
    </details>
  );
}

function FrameDetail({ record }) {
  if (!record) return null;
  const c = record.camera;
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-x-6 gap-y-1 text-xs md:grid-cols-4">
        <div><span className="text-slate-500">Frame </span>{record.frame}</div><div><span className="text-slate-500">Time </span>{record.t.toFixed(3)} s</div>
        <div><span className="text-slate-500">Size </span>{record.width}×{record.height}</div>
        <div><span className="text-slate-500">Camera </span><Chip tone={c.state === "ok" || c.state === "reference" ? "green" : "amber"}>{c.state}</Chip></div>
        <div><span className="text-slate-500">Centre shift </span>{c.offset.map((v) => (v === null ? MISSING : v.toFixed(2))).join(", ")} px</div>
        <div><span className="text-slate-500">Confidence </span>{fmt(c.confidence, 2)}</div><div><span className="text-slate-500">Shot </span>{c.segment + 1}</div>
        <div><span className="text-slate-500">Registration sigma </span>{fmt(c.uncertainty_px, 2)} px</div>
        {c.event && <div className="col-span-2"><Chip tone="violet">shot started: {c.event}</Chip></div>}
      </div>
      <div>
        <h3 className="mb-1">Tracks ({record.tracks.length})</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead><tr className="border-b border-slate-200 dark:border-slate-700">
              {["Track", "Track role", "Team", "Det. conf", "IoU", "Appearance cos.", "Pitch (m)", "Projection", "Jersey suggestion"].map((h) => <th key={h} className="th">{h}</th>)}</tr></thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {record.tracks.map((t) => {
                const budget = preferredBudget(t.jersey);
                const j = t.jersey?.[budget];
                return (
                  <tr key={t.track_id}>
                    <td className="td font-medium">#{t.track_id}</td><td className="td"><TrackRole track={t} /></td>
                    <td className="td" title={t.team_status}><span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: TEAM[t.team || 0]?.color }} />{t.team || "—"}</td>
                    <td className="td">{fmt(t.conf, 2)}</td><td className="td">{fmt(t.iou, 2)}</td><td className="td">{fmt(t.appearance_cosine, 3)}</td>
                    <td className="td">{t.projection?.x_m != null ? `${t.projection.x_m.toFixed(1)}, ${t.projection.y_m.toFixed(1)}` : MISSING}</td>
                    <td className="td">{t.projection ? (t.projection.status === "trusted" ? <Chip tone="green">trusted</Chip> : <Chip tone="amber">{reasonLabel(t.projection.status)}</Chip>) : MISSING}</td>
                    <td className="td">{t.visible_digits && <div>Visible digits · {shirtDescription(t.visible_digits)}</div>}{j ? (
                      <span title={(j.top_k || []).map((k) => `${k.number}: ${k.probability.toFixed(3)}`).join("\n")}>
                        {budgetLabel(budget)} · <Chip tone={j.status === "number" ? "blue" : "slate"}>{j.status}</Chip> {j.candidate_number != null && <span className="text-slate-500">cand. {j.candidate_number} · {fmt(j.confidence, 2)}</span>}
                      </span>) : MISSING}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
      <div>
        <h3 className="mb-1">Detections ({record.detections.length}), including below the tracking thresholds</h3>
        <div className="flex flex-wrap gap-1.5 text-xs">
          {record.detections.map((d, i) => <Chip key={i} title={d.xyxy.join(", ")}>{d.cls} {d.conf.toFixed(2)}</Chip>)}
        </div>
      </div>
    </div>
  );
}

function Movement({ jobId }) {
  const [offset, setOffset] = useState(0);
  const [track, setTrack] = useState("");
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { setOffset(0); }, [track]);
  useEffect(() => { api.rawMovement(jobId, offset, 50, track || undefined).then((d) => { setData(d); setError(null); }).catch(setError); }, [jobId, offset, track]);
  return (
    <Card title="Raw movement observations" subtitle="Trusted projected samples with their speed estimate. Untrusted samples are not listed; their reasons are in the track table above."
      right={<div className="flex items-center gap-3"><input className="input !w-28" placeholder="Track ID" value={track} onChange={(e) => setTrack(e.target.value.replace(/\D/g, ""))} aria-label="Track ID filter" />{data && <Pager offset={offset} total={data.total} limit={50} onChange={setOffset} />}</div>}>
      <ErrorBox error={error} />
      {!data ? <Spinner label="Loading" /> : data.total === 0 ? <p className="text-sm text-slate-500">No trusted movement observations. The analysis is uncalibrated or no sample was trusted.</p> : (
        <div className="overflow-x-auto"><table className="w-full text-xs">
          <thead><tr className="border-b border-slate-200 dark:border-slate-700">{["Track", "Frame", "t (s)", "Pitch x (m)", "Pitch y (m)", "Speed (km/h)"].map((h) => <th key={h} className="th">{h}</th>)}</tr></thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">{data.items.map((r) => (
            <tr key={`${r.track_id}-${r.frame}`}><td className="td">#{r.track_id}</td><td className="td">{r.frame}</td><td className="td">{r.t.toFixed(2)}</td><td className="td">{r.pitch_x_m.toFixed(2)}</td><td className="td">{r.pitch_y_m.toFixed(2)}</td>
              <td className="td">{r.speed_kmh === null ? <span title="Speed unavailable: window not fully observed">{MISSING}</span> : r.speed_kmh.toFixed(1)}</td></tr>))}</tbody>
        </table></div>
      )}
    </Card>
  );
}

export default function Inspector({ embedded }) {
  const { activeJobId, active, provenance, manifest } = useLab();
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState(null);
  const [frame, setFrame] = useState(0);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!activeJobId || active?.status !== "succeeded") return;
    api.rawFrames(activeJobId, offset, PAGE).then((p) => { setPage(p); setError(null); }).catch(setError);
  }, [activeJobId, active?.status, offset]);
  if (!activeJobId || active?.status !== "succeeded") return (<>{!embedded && <PageHeader title="Raw inference inspector" />}<NeedAnalysis /></>);
  const record = page?.items.find((r) => r.frame === frame);
  const go = (f) => { const n = Math.max(0, Math.min((page?.total ?? 1) - 1, f)); setFrame(n); setOffset(Math.floor(n / PAGE) * PAGE); };

  return (
    <>
      <PageHeader title={embedded ? null : "Raw inference inspector"} subtitle="Frame-level records exactly as the pipeline wrote them, joined with team, projection and jersey data. Nothing is recomputed here."
        actions={<>
          <a className="btn" href={api.urls.artifact(activeJobId, "raw-frames.jsonl")}><Download size={13} />raw frames (JSONL)</a>
          <a className="btn" href={api.urls.artifact(activeJobId, "tracks.csv")}><Download size={13} />tracks.csv</a>
        </>} />
      <ProvenanceBanner provenance={provenance} />
      <div className="mb-4"><ErrorBox error={error} /></div>
      {manifest && (
        <Card title="Stage provenance" className="mb-4">
          <div className="grid gap-x-8 gap-y-1 text-xs md:grid-cols-2">
            <div><span className="text-slate-500">Detector: </span>{provenance?.detector?.kind === "scripted_synthetic" ? <Chip tone="violet">scripted synthetic — not a model</Chip> : <Chip tone="green">model inference</Chip>} {provenance?.detector?.name}</div>
            <div><span className="text-slate-500">Appearance: </span>{provenance?.appearance?.name} <span className="font-mono text-slate-400">{provenance?.appearance?.weights_sha256?.slice(0, 12)}</span></div>
            <div><span className="text-slate-500">Tracker: </span>{provenance?.tracker}</div>
            <div><span className="text-slate-500">Camera: </span>{provenance?.camera}</div>
            <div><span className="text-slate-500">Jersey: </span>{provenance?.jersey ? `${provenance.jersey.recipe}${provenance.jersey.fold ? ` / fold ${provenance.jersey.fold}` : ""} · ${provenance.jersey.precision} · ${provenance.jersey.checkpoint_sha256.slice(0, 12)}` : "not run"}</div>
            <div><span className="text-slate-500">Input: </span>{provenance?.input?.frames} frames · {provenance?.input?.width}×{provenance?.input?.height} · sha256 {provenance?.input?.sha256?.slice(0, 12)}</div>
            <div><span className="text-slate-500">Files: </span>{Object.values(provenance?.files || {}).join(", ")}</div>
            <div><span className="text-slate-500">Processing: </span>{manifest.processing?.total_seconds} s · peak {manifest.processing?.peak_process_memory_mb} MB RAM{manifest.processing?.peak_gpu_allocated_mb ? ` · ${manifest.processing.peak_gpu_allocated_mb} MB GPU` : ""}</div>
          </div>
        </Card>
      )}
      <div className="grid gap-4 xl:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <Card title="Frame" right={<div className="flex items-center gap-2">
          <button className="btn !px-2 !py-1" onClick={() => go(frame - 1)} aria-label="Previous frame"><ChevronLeft size={13} /></button>
          <input type="number" className="input !w-20 !py-1" min={0} max={(page?.total ?? 1) - 1} value={frame} onChange={(e) => go(Number(e.target.value))} aria-label="Frame number" />
          <button className="btn !px-2 !py-1" onClick={() => go(frame + 1)} aria-label="Next frame"><ChevronRight size={13} /></button></div>}>
          <FrameView jobId={activeJobId} frame={frame} record={record} />
          <p className="mt-2 text-xs text-slate-500">Dashed yellow: raw detections. Solid: tracker outputs coloured by team.</p>
        </Card>
        <Card title="Frame records" right={page && <Pager offset={offset} total={page.total} limit={PAGE} onChange={(o) => { setOffset(o); setFrame(o); }} />}>
          {!page ? <Spinner label="Loading" /> : (
            <>
              <div className="mb-3 max-h-60 overflow-y-auto">
                <table className="w-full text-xs">
                  <thead><tr className="border-b border-slate-200 dark:border-slate-700">{["Frame", "t (s)", "Det.", "Tracks", "Camera", "Shot"].map((h) => <th key={h} className="th">{h}</th>)}</tr></thead>
                  <tbody>{page.items.map((r) => (
                    <tr key={r.frame} onClick={() => setFrame(r.frame)} className={`cursor-pointer ${r.frame === frame ? "bg-blue-50 dark:bg-blue-950/40" : "hover:bg-slate-50 dark:hover:bg-slate-700/50"}`}>
                      <td className="td">{r.frame}</td><td className="td">{r.t.toFixed(2)}</td><td className="td">{r.detections.length}</td><td className="td">{r.tracks.length}</td><td className="td">{r.camera.state}</td><td className="td">{r.camera.segment + 1}</td></tr>))}</tbody>
                </table>
              </div>
              <FrameDetail record={record} />
            </>
          )}
        </Card>
      </div>
      <div className="mt-4"><Movement jobId={activeJobId} /></div>
      <div className="mt-4"><Notice tone="info">Jersey candidates and abstentions come from the tracklet-level readers and are advisory. They never replace a tracker ID.</Notice></div>
    </>
  );
}
