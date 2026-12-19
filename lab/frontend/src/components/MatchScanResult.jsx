import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ArrowRight, ChevronLeft, ChevronRight, Download } from "lucide-react";
import { api } from "../lib/api.js";
import { displayScore } from "../lib/incidents.js";
import { matchClock, orderedRows, REASONS, reviewUrl, scanSelection, timelineBins } from "../lib/scans.js";
import { Card, Chip, ErrorBox, Notice, Spinner } from "./ui.jsx";

function Timeline({ scan, current, onChoose }) {
  const { duration_s: duration } = scan.coverage;
  const bins = useMemo(() => timelineBins(scan.windows, duration), [scan, duration]);
  const x = (seconds) => seconds / duration * 1000;
  const choose = (event) => {
    const box = event.currentTarget.getBoundingClientRect();
    const row = bins[Math.floor((event.clientX - box.left) / box.width * bins.length)];
    if (row) onChoose(row.index);
  };
  return <div className="space-y-2">
    <div className="flex flex-wrap items-center justify-between gap-1">
      <h3>Match timeline</h3>
      <div className="hint flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-amber-500"/>Candidate
        <span className="ml-2 h-2 w-2 rounded-full bg-blue-500"/>Foul score</div>
    </div>
    <svg role="img" aria-label="Peak score by video time, with amber candidate markers" viewBox="0 0 1000 110"
      preserveAspectRatio="none" className="h-24 w-full cursor-pointer rounded-lg bg-slate-50 dark:bg-slate-900" onClick={choose}>
      {bins.map((r, i) => r && <rect key={i} x={1000 * i / bins.length} y={105 - 95 * r.foul_score}
        width={Math.max(1, 1000 / bins.length - 1)} height={95 * r.foul_score + 1} className="fill-blue-400/75">
        <title>{`${matchClock(r.time_s)} · ${displayScore(r.foul_score)}`}</title>
      </rect>)}
      <line x1="0" x2="1000" y1="57.5" y2="57.5" stroke="currentColor" strokeDasharray="5 5" opacity=".55"/>
      {scan.candidate_indices.map((i) => <rect key={i} x={x(scan.windows[i].time_s) - 2} y={1} width={4} height={10} className="fill-amber-500"
        onClick={(event) => { event.stopPropagation(); onChoose(i); }}><title>{`Candidate #${scan.windows[i].rank}`}</title></rect>)}
      <line x1={x(current.time_s)} x2={x(current.time_s)} y1="0" y2="110" strokeWidth="3" className="pointer-events-none stroke-slate-900 dark:stroke-white"/>
    </svg>
    <div className="hint flex justify-between"><span>00:00:00</span><span>Reference 0.50</span><span>{matchClock(duration)}</span></div>
    <p className="hint">Choose a bar to inspect its highest score, or scrub through every window below. Times start at the beginning of the file.</p>
    <input type="range" min={0} max={scan.windows.length - 1} value={current.index} className="w-full" aria-label="Browse every window"
      aria-valuetext={matchClock(current.time_s)} onChange={(e) => onChoose(+e.target.value)}/>
  </div>;
}

function WindowReview({ scan, row }) {
  const [failed, setFailed] = useState(false);
  return <div className="space-y-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <span className="text-lg font-bold tabular-nums">{matchClock(row.time_s)}</span>
      <Chip tone={row.rank ? "amber" : "slate"}>{row.rank ? `Candidate #${row.rank}` : REASONS[row.reason]}</Chip>
    </div>
    {failed ? <Notice>Video preview unavailable. Check the recording in the library.</Notice> :
      <video className="aspect-video w-full rounded-xl bg-black" controls playsInline muted preload="metadata"
        aria-label={`Review at ${matchClock(row.time_s)}`} src={api.urls.scanPreview(scan.scan_id, row.index)} onError={() => setFailed(true)}/>}
    <p className="hint">Scored frames {row.start}–{row.end} · {matchClock(row.start_s)} to {matchClock(row.end_s)}. Preview includes up to 2 s on each side.</p>
    <dl className="grid grid-cols-2 gap-3 rounded-xl bg-slate-50 p-3 sm:grid-cols-4 dark:bg-slate-900">
      {[
        ["Foul score", displayScore(row.foul_score)], ["Nearby median", row.baseline == null ? "—" : displayScore(row.baseline)],
        ["Difference", row.lift == null ? "—" : `${row.lift > 0 ? "+" : ""}${row.lift.toFixed(3)}`],
        ["Heads ≥ 0.50", row.foul_votes == null ? "—" : `${row.foul_votes} / 4`],
      ].map(([name, value]) => <div key={name}><dt className="hint">{name}</dt><dd className="font-semibold tabular-nums">{value}</dd></div>)}
    </dl>
    <details className="text-sm"><summary className="font-semibold">Head scores and sampled frames</summary>
      <div className="my-2 flex flex-wrap gap-2">{row.heads.map((h) => <Chip key={h.seed}>Seed {h.seed} · {displayScore(h.score)}</Chip>)}</div>
      <p className="hint">{row.samples.join(", ")}</p>
    </details>
    {!scan.synthetic && <Link className="btn btn-primary" to={reviewUrl(scan.video_id, row)}>Review incident and add angles <ArrowRight size={15}/></Link>}
  </div>;
}

export function ScanReport({ scan, video }) {
  const count = scan.candidate_indices.length;
  const [params, setParams] = useSearchParams();
  const { mode, index } = scanSelection(scan, params);
  const ordered = useMemo(() => orderedRows(scan, mode), [scan, mode]);
  const pos = ordered.findIndex((row) => row.index === index);
  const current = scan.windows[index];
  const page = Math.floor(pos / 8) * 8;
  const { coverage, scan_id: id, synthetic } = scan;
  // Replace in place so Back returns from manual review to this exact window, without a history entry per slider step.
  const setIndex = (i, order = mode) => setParams({ scan: id, window: String(i), order }, { replace: true });
  const inspect = (i) => setIndex(i, "all");
  const changeMode = (next) => {
    setIndex(next !== "all" && !current.rank ? orderedRows(scan, next)[0].index : index, next);
  };
  return <>
    <Card title={<span className="break-all">{scan.title || video?.name || "Match scan"}</span>}
      subtitle={`${matchClock(coverage.duration_s)} · ${scan.windows.length.toLocaleString()} windows · ${scan.elapsed_s.toFixed(1)} s processing`}
      right={<Chip tone={synthetic ? "violet" : "amber"}>{synthetic ? "Synthetic" : `${count} review candidate${count === 1 ? "" : "s"}`}</Chip>}>
      <div className="space-y-4">
        <Notice tone={synthetic ? "info" : "note"}>{scan.notice}
          {!synthetic && (!count ? " No peak met the review rule. Fouls could still be present." : " A peak can be a replay, cut or unrelated action.")}</Notice>
        <p className="hint">{coverage.covered_frames.toLocaleString()} of {coverage.frames.toLocaleString()} frames fall inside scored windows. V7c samples 16 frames per window.</p>
        {(coverage.skipped.length > 0 || coverage.gaps.length > 0 || coverage.irregular) &&
          <Notice>Irregular timing · {coverage.gaps.length} gaps over {scan.rule.gap_s} s · {coverage.skipped.length} unscored ranges. See the JSON for details.</Notice>}
        <Timeline scan={scan} current={current} onChoose={inspect}/>
        <div className="flex flex-wrap gap-2">
          <a className="btn btn-sm" href={api.urls.scan(id)} download><Download size={14}/>Full JSON</a>
          <a className="btn btn-sm" href={api.urls.scanExport(id, "candidates")} download>Candidate CSV</a>
          <a className="btn btn-sm" href={api.urls.scanExport(id, "windows")} download>Window CSV</a>
        </div>
      </div>
    </Card>
    <Card title="Review windows" right={<select className="input !w-auto" value={mode} aria-label="Window order" onChange={(e) => changeMode(e.target.value)}>
      <option value="rank" disabled={!count}>Highest score first</option><option value="time" disabled={!count}>Candidates by time</option>
      <option value="all">Every window</option>
    </select>}>
      <div className="mb-4 flex items-center justify-between gap-1">
        <button className="btn btn-sm" disabled={pos <= 0} onClick={() => setIndex(ordered[pos - 1].index)}><ChevronLeft size={14}/>Previous</button>
        <span className="text-xs tabular-nums">{pos + 1} of {ordered.length}</span>
        <button className="btn btn-sm" disabled={pos >= ordered.length - 1} onClick={() => setIndex(ordered[pos + 1].index)}>Next<ChevronRight size={14}/></button>
      </div>
      <WindowReview key={index} scan={scan} row={current}/>
      <div className="mt-4 grid gap-1 sm:grid-cols-2">{ordered.slice(page, page + 8).map((w) =>
        <button key={w.index} aria-pressed={index === w.index} onClick={() => setIndex(w.index)}
          className={`btn btn-sm !justify-between tabular-nums ${index === w.index ? "btn-on" : ""}`}>
          <span>{w.rank ? `#${w.rank} · ` : ""}{matchClock(w.time_s)}</span><span>{displayScore(w.foul_score)}</span>
        </button>)}</div>
    </Card>
  </>;
}

export default function MatchScanResult({ job, video }) {
  const [scan, setScan] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    const controller = new AbortController();
    api.scan(job.id, controller.signal).then(setScan).catch((e) => { if (!controller.signal.aborted) setError(e); });
    return () => controller.abort();
  }, [job.id]);
  if (error) return <ErrorBox error={error}/>;
  if (!scan || scan.scan_id !== job.id) return <Spinner label="Loading windows…"/>;
  return <ScanReport scan={scan} video={video}/>;
}
