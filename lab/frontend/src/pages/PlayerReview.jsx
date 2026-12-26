import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ChevronLeft, ChevronRight, Download, Flag, Pause, Play } from "lucide-react";
import { useLab } from "../context/LabContext.jsx";
import { Card, NeedAnalysis, Notice, PageHeader, ProvenanceBanner } from "../components/ui.jsx";
import { PitchSvg } from "../components/pitch.jsx";
import TrackCorrections from "../components/TrackCorrections.jsx";
import { api } from "../lib/api.js";
import { fmt, fmtFraction, reasonLabel, TEAM } from "../lib/format.js";
import { shirtDescription } from "../lib/jersey.js";
import { assignment, frameAt, gaps, splitObservations, WINDOW } from "../lib/playerReview.js";

function useWindow(job, start, revision) {
  const [page, setPage] = useState(null);
  const [error, setError] = useState(null);
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError(null);
    api.review(job, start, revision, controller.signal)
      .then((data) => { if (!controller.signal.aborted) setPage(data); })
      .catch((e) => { if (!controller.signal.aborted) setError(e); });
    return () => controller.abort();
  }, [job, start, revision, attempt]);
  return { frames: page?.start === start ? page.frames : null, error, retry: () => retry((n) => n + 1) };
}

function Timeline({ rows, index, times, seek }) {
  const [metric, setMetric] = useState("speed");
  const paths = useMemo(() => splitObservations(rows, metric), [rows, metric]);
  const missing = useMemo(() => gaps(rows), [rows]);
  const max = Math.max(1, ...rows.map((p) => p?.[metric] ?? 0));
  const span = times.at(-1) - times[0] || 1;
  const x = (i) => (times[i] - times[0]) / span * 1000;
  const y = (p) => 94 - 84 * p[metric] / max;
  const speed = metric === "speed";
  return <Card title="Movement over time" className="min-w-0 !p-4"
    right={<div className="flex gap-1">{["speed", "distance"].map((k) => (
      <button key={k} className={`btn btn-sm ${metric === k ? "btn-on" : ""}`} aria-pressed={k === metric} onClick={() => setMetric(k)}>
        {k === "speed" ? "Speed" : "Distance"}
      </button>))}</div>}>
    <div className="flex items-center gap-3">
      <div className="flex h-24 shrink-0 flex-col justify-between text-right text-xs tabular-nums text-slate-500">
        <span>{fmt(max, 1)} {speed ? "km/h" : "m"}</span><span>0</span>
      </div>
      <div className="relative min-w-0 flex-1">
        <svg viewBox="0 0 1000 100" preserveAspectRatio="none" className="h-24 w-full rounded-md bg-slate-50 dark:bg-slate-900" aria-hidden="true">
          {[10, 52, 94].map((v) => <path key={v} d={`M0 ${v} H1000`} stroke="currentColor" opacity=".12" />)}
          {paths.map((line) => <polyline key={line[0].i}
            points={line.map((p) => `${x(p.i)},${y(p)}`).join(" ") + (line.length === 1 ? ` ${x(line[0].i)+1},${y(line[0])}` : "")}
            fill="none" stroke={speed ? "#2563eb" : "#059669"} strokeWidth="2.5" vectorEffect="non-scaling-stroke" />)}
          <path d={`M${x(index)} 0 V100`} stroke="currentColor" strokeWidth="2" vectorEffect="non-scaling-stroke" />
        </svg>
        <input type="range" aria-label="Seek in movement chart" className="absolute inset-0 h-full w-full cursor-crosshair opacity-0"
          min={times[0]} max={times.at(-1)} step="any" value={times[index]}
          onChange={(e) => seek(frameAt(times, Number(e.target.value)))} />
      </div>
    </div>
    <div className="mt-1 flex justify-between text-xs tabular-nums text-slate-500">
      <span>{fmt(times[0], 2, "s")}</span><span>Seek within this window</span><span>{fmt(times.at(-1), 2, "s")}</span>
    </div>
    {missing.length > 0 && <details className="mt-3 text-sm">
      <summary className="cursor-pointer font-medium">Measurement gaps ({missing.length})</summary>
      <div className="mt-2 max-h-44 overflow-y-auto">{missing.map((g) => (
        <button key={g.start} className="block w-full rounded px-2 py-1 text-left text-xs hover:bg-blue-50 dark:hover:bg-slate-700" onClick={() => seek(g.start)}>
          <span className="font-mono">{fmt(times[g.start], 2)}–{fmt(times[g.end], 2)} s</span> · {reasonLabel(g.reason)}
        </button>))}</div>
    </details>}
  </Card>;
}

export function ShirtCrop({ videoId, frame, box, width, height }) {
  if (!box) return null;
  const [x, y, right, bottom] = box;
  const w = right - x, h = (bottom - y) * 0.55;
  if (!(w > 0 && h > 0)) return null;
  return <figure className="my-2">
    <svg role="img" aria-label={`Magnified original shirt area at frame ${frame}`}
      className="mx-auto block max-h-48 max-w-full overflow-hidden rounded-lg"
      viewBox={`${x} ${y} ${w} ${h}`} style={{ aspectRatio: `${w} / ${h}` }}>
      <image key={frame} href={api.urls.videoFrame(videoId, frame)} width={width} height={height} />
    </svg>
    <figcaption className="hint mt-1 text-center">F{frame} · enlarged source crop</figcaption>
  </figure>;
}

function metric(label, value, unit) {
  return <div className="min-w-0">
    <dt className="text-xs text-slate-500 dark:text-slate-400">{label}</dt>
    <dd className="text-lg font-semibold tabular-nums">{unit === "%" ? fmtFraction(value, 1) : fmt(value, 2, unit)}</dd>
  </div>;
}

export function MovementSummary({ player }) {
  return <>
    <dl className="mt-3 grid grid-cols-2 gap-3">
      {metric("Measured", player.observed_seconds, "s")}{metric("In view", player.visible_seconds, "s")}
      {metric("Observed distance", player.observed_distance_m, "m")}{metric("Peak speed", player.max_speed_kmh, "km/h")}
      {metric("Average speed", player.avg_speed_kmh, "km/h")}{metric("Clip measured", player.coverage_of_clip, "%")}
    </dl>
    <p className="hint mt-3">Average speed uses only measured time. A player can be in view while their feet are hidden.</p>
  </>;
}

function Review({ job, report, manifest, revision }) {
  const [params, setParams] = useSearchParams();
  const players = report.players;
  const times = manifest.timeline.t;
  const { width, height } = manifest.input;
  const id = Object.hasOwn(players, params.get("track")) ? params.get("track") : report.player_table[0].player_id;
  const player = players[id];
  const requested = Number(params.get("frame") ?? player.first_frame ?? 0);
  const initial = Number.isInteger(requested) && requested >= 0 && requested < times.length ? requested : 0;
  const [frame, setFrame] = useState(initial);
  const video = useRef(null);
  const [playing, setPlaying] = useState(false);
  const [log, updateLog] = useState(null);
  const [logError, setLogError] = useState(null);
  useEffect(() => {
    let live = true;
    api.corrections(job.id).then((data) => { if (live) updateLog(data); }).catch((e) => { if (live) setLogError(e.message); });
    return () => { live = false; };
  }, [job.id]);
  const [playbackError, setPlaybackError] = useState(null);
  const start = Math.floor(frame / WINDOW) * WINDOW;
  const { frames, error, retry } = useWindow(job.id, start, revision);
  const index = frame - start;
  const boxes = frames?.[index] ?? [];
  const rows = useMemo(() => frames?.map((items) => items.find((p) => p.id === id) ?? null) ?? [], [frames, id]);
  const sample = rows[index];
  const trail = useMemo(() => splitObservations(rows, "distance"), [rows]);
  const [length, pitchWidth] = report.pitch;
  const reason = !frames ? null : !sample ? "absent" : sample.reason || (sample.speed == null ? "unavailable" : null);
  const correction = assignment(log, id, frame);
  const teamColour = (p) => TEAM[assignment(log, p.id, frame)?.team ?? p.team]?.color;
  const colour = TEAM[correction?.team ?? player.team]?.color ?? TEAM[0].color;
  const select = (track) => setParams({ track, frame: String(frame) }, { replace: true });
  function seek(i) {
    const target = Math.min(times.length - 1, Math.max(0, i));
    video.current.pause();
    video.current.currentTime = times[target];
    setFrame(target);
  }
  useEffect(() => {
    const el = video.current;
    if (!playing) return;
    let handle;
    function update(_, metadata) {
      setFrame(frameAt(times, metadata?.mediaTime ?? el.currentTime));
      handle = el.requestVideoFrameCallback ? el.requestVideoFrameCallback(update) : requestAnimationFrame(update);
    }
    update();
    return () => el.cancelVideoFrameCallback ? el.cancelVideoFrameCallback(handle) : cancelAnimationFrame(handle);
  }, [playing, times]);
  return <div className="grid items-start gap-4 xl:grid-cols-[minmax(0,1fr)_19rem]">
    <div className="min-w-0 space-y-4">
      <Card className="overflow-hidden !p-0">
        <div className="relative overflow-hidden bg-black" style={{ aspectRatio: width / height }}>
          <video ref={video} src={api.urls.videoFile(job.video_id)} muted playsInline preload="auto" className="h-full w-full object-fill"
            onLoadedMetadata={() => seek(initial)} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
            onError={() => setPlaybackError("The local video preview could not be opened.")} onEnded={() => setFrame(times.length - 1)} />
          {boxes.map((p) => {
            const [x, y, right, bottom] = p.box;
            const selected = p.id === id;
            return <button key={p.id} type="button" aria-label={`Select track ${p.id} in video`} aria-pressed={selected}
              className={`absolute border-2 hover:bg-white/20 ${selected ? "z-10 bg-white/10" : "opacity-70 hover:opacity-100"}`}
              onClick={() => select(p.id)} style={{ left: x / width * 100 + "%", top: y / height * 100 + "%",
                width: (right - x) / width * 100 + "%", height: (bottom - y) / height * 100 + "%",
                borderColor: selected ? "white" : teamColour(p) }}>
              {selected && <span className="absolute left-0 top-0 rounded-sm bg-slate-950 px-1 text-xs font-semibold text-white">T{id}</span>}
            </button>;
          })}
        </div>
        <div className="flex items-center gap-2 p-3">
          <button className="btn btn-sm" aria-label={playing ? "Pause video" : "Play video"} onClick={() => {
            if (playing) video.current.pause();
            else video.current.play().catch((e) => setPlaybackError(e.message));
          }}>{playing ? <Pause size={15}/> : <Play size={15}/>}</button>
          <button className="btn btn-sm" aria-label="Previous frame" disabled={frame === 0} onClick={() => seek(frame - 1)}><ChevronLeft size={14}/></button>
          <button className="btn btn-sm" aria-label="Next frame" disabled={frame === times.length - 1} onClick={() => seek(frame + 1)}><ChevronRight size={14}/></button>
          <input className="min-w-0 flex-1" type="range" aria-label="Video frame" min="0" max={times.length - 1} value={frame} onChange={(e) => seek(+e.target.value)} />
          <span className="text-xs tabular-nums">{fmt(times[frame], 2, "s")} · F{frame}</span>
        </div>
        <div className="px-3 pb-3">
          <Link className="btn btn-sm" to={`/fouls?video=${job.video_id}&frame=${frame}`}><Flag size={14}/>Review incident around frame {frame}</Link>
        </div>
        {playbackError && <Notice>{playbackError}</Notice>}
      </Card>
      {error ? <Notice>{error.message} <button className="btn" onClick={retry}>Retry</button></Notice> : !frames ?
        <p role="status">Loading track observations…</p> :
        <Timeline rows={rows} index={index} times={times.slice(start, start + frames.length)} seek={(i) => seek(start + i)} />}
      {logError && <Notice>{logError}</Notice>}
      {log && <TrackCorrections key={id} job={job.id} id={id} frame={frame} team={player.team} first={player.first_frame}
        log={log} update={updateLog} seek={(track, i) => { seek(i); setParams({ track, frame: String(i) }, { replace: true }); }} />}
    </div>
    <Card className="min-w-0 !p-4">
      <label className="label" htmlFor="selected-track">Selected player</label>
      <select className="input" id="selected-track" value={id} onChange={(e) => select(e.target.value)}>
        {Object.entries(players).map(([key, p]) => <option key={key} value={key}>Track {key} · {TEAM[p.team]?.name}</option>)}
      </select>
      {correction && <p className="mt-2 text-sm font-medium">Reviewed · {correction.identity} · {TEAM[correction.team].name}</p>}
      {player.jersey_advisory && <p className="hint mt-2">{shirtDescription(player.jersey_advisory, report.jersey?.thresholds)}</p>}
      {!playing && player.jersey_advisory?.mode === "visible_digits" &&
        <ShirtCrop videoId={job.video_id} frame={frame} box={sample?.box} width={width} height={height} />}
      {player.jersey_advisory?.evidence_frames?.length > 0 && <div className="mt-2">
        <p className="hint">Review supporting frames · suggestions can be wrong</p>
        <div className="mt-1 flex max-h-28 flex-wrap gap-1 overflow-y-auto">
          {player.jersey_advisory.evidence_frames.map((i) => <button key={i} type="button"
            aria-pressed={i === frame} className={`btn btn-sm ${i === frame ? "btn-on" : ""}`} onClick={() => seek(i)}>F{i}</button>)}
        </div>
      </div>}
      {player.jersey_reference && <p className="hint mt-2">Classifier reference · {shirtDescription(player.jersey_reference, report.jersey?.thresholds)}</p>}
      <dl className="my-4 grid grid-cols-2 gap-3 rounded-xl bg-blue-50 p-3 text-blue-950 dark:bg-blue-950/40 dark:text-blue-100">
        {metric("Speed now", sample?.speed, "km/h")}{metric("Distance so far", sample?.distance, "m")}
      </dl>
      {reason && <p className="mb-3 text-xs text-amber-700 dark:text-amber-300">Gap · {reasonLabel(reason)}</p>}
      <PitchSvg length={length} width={pitchWidth}>
        {trail.map((line) => <polyline key={line[0].i} points={line.filter((p) => p.i <= index).map((p) => `${p.x},${p.y}`).join(" ")} fill="none" stroke="white" strokeWidth=".7" />)}
        {boxes.filter((p) => p.x != null && p.y != null).map((p) =>
          <circle key={p.id} cx={p.x} cy={p.y} r={id === p.id ? 2.1 : 1.5} stroke="white" strokeWidth=".45"
            fill={teamColour(p)} className="cursor-pointer" onClick={() => select(p.id)}><title>Track {p.id}</title></circle>)}
      </PitchSvg>
      <p className="hint mt-2">Pick a player on the video or pitch. The white trail covers the current chart window.</p>
      <h3 className="mt-4 border-t pt-3 dark:border-slate-700" style={{ borderTopColor: colour }}>Track {id} · whole clip</h3>
      <MovementSummary player={player} />
      {player.first_frame != null && <button className="btn btn-sm mt-3" onClick={() => seek(player.first_frame)}>Jump to first appearance</button>}
    </Card>
  </div>;
}

export default function PlayerReview() {
  const { active, report, manifest, freshness, provenance } = useLab();
  if (!report) return <NeedAnalysis />;
  if (!freshness.report_matches_calibration) return <Notice>Calibration changed. <Link to="/" className="underline">Recalculate on Overview</Link></Notice>;
  return <>
    <PageHeader title="Player review" subtitle="Follow one track across the video, pitch and movement chart."
      actions={<a className="btn" href={api.urls.artifact(active.id, "tracks.csv")}><Download size={14}/>Frame data</a>} />
    <ProvenanceBanner provenance={provenance} />
    {!report.player_table.length ? <Notice>No player tracks were recorded.</Notice> :
      <Review key={active.id + freshness.report_revision} job={active} report={report} manifest={manifest} revision={freshness.report_revision} />}
  </>;
}
