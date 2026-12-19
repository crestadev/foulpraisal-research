import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Map as MapIcon, Pause, Play } from "lucide-react";
import { useLab } from "../context/LabContext.jsx";
import { Advanced, Card, Empty, NeedAnalysis, PageHeader, ProvenanceBanner, Tabs } from "../components/ui.jsx";
import { HeatmapPitch, TrajectoryMap } from "../components/pitch.jsx";
import { heatmapFromTrajectories } from "../lib/adapters.js";
import { TEAM } from "../lib/format.js";
import { fmtClock } from "../lib/workflow.js";

const TRAILS = [["5", "Short trail"], ["15", "Medium"], ["all", "Full path"]];

export default function Tactical() {
  const { report, provenance, freshness } = useLab();
  const [team, setTeam] = useState("0");
  const [hidden, setHidden] = useState([]);
  const [trail, setTrail] = useState("15");
  const [at, setAt] = useState(null);
  const [playing, setPlaying] = useState(false);
  const trajectories = report?.trajectories;
  const all = useMemo(() => Object.entries(trajectories?.players || {}), [trajectories]);
  // The clip may hold shots without calibration, so the time axis covers only the stretch that has positions.
  const [t0, t1] = useMemo(() => {
    const ts = all.flatMap(([, tr]) => [tr.points[0].t, tr.points[tr.points.length - 1].t]);
    return ts.length ? [Math.floor(Math.min(...ts) * 10) / 10, Math.ceil(Math.max(...ts) * 10) / 10] : [0, 0];
  }, [all]);
  const now = at ?? t1;
  useEffect(() => { setAt(null); setPlaying(false); setHidden([]); }, [report]);
  useEffect(() => {
    if (!playing) return undefined;
    const timer = setInterval(() => setAt((a) => { const n = (a ?? t0) + 0.1; if (n >= t1) { setPlaying(false); return t1; } return n; }), 100);
    return () => clearInterval(timer);
  }, [playing, t0, t1]);

  const teamNo = Number(team);
  const filter = (id, tr) => (!teamNo || tr.team === teamNo) && !hidden.includes(id);
  const ids = all.filter(([, tr]) => !teamNo || tr.team === teamNo).map(([id]) => id);
  const shown = hidden.length ? ids.filter((id) => !hidden.includes(id)) : null;
  const heat = useMemo(() => report && ({ 1: heatmapFromTrajectories(report, { team: 1, tRange: [t0, t1], players: shown }), 2: heatmapFromTrajectories(report, { team: 2, tRange: [t0, t1], players: shown }) }),
    [report, t0, t1, hidden.join(","), team]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!report) return (<><PageHeader title="Tactical Analysis" /><NeedAnalysis /></>);
  if (freshness?.report_matches_calibration === false) return <Empty title="Positions are out of date"><Link className="underline" to="/">Recalculate measurements on Overview</Link></Empty>;
  if (!all.length) {
    const uncalibrated = report.calibration?.mode === "uncalibrated";
    return (
      <>
        <PageHeader title="Tactical Analysis" />
        <Empty icon={MapIcon} title={uncalibrated ? "Calibrate the pitch to see the tactical view" : "No player position could be placed on the pitch"}
          action={<Link className="btn btn-primary" to="/calibration">{uncalibrated ? "Calibrate pitch" : "Check the calibration"}<ArrowRight size={15} /></Link>}>
          {uncalibrated ? "Player positions, movement paths and team heatmaps need to know where the pitch is in the video."
            : "The calibrated shots hold no trusted player position. Calibrate a wide shot, or re-mark the landmarks."}
        </Empty>
      </>
    );
  }
  const shots = report.camera?.segments || [];
  const calibrated = shots.filter((s) => s.calibrated).length;

  return (
    <>
      <PageHeader title="Tactical Analysis" subtitle="Where the players were, seen from above." />
      <ProvenanceBanner provenance={provenance} />
      <Card className="mb-5 !p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <Tabs value={team} onChange={(v) => { setTeam(v); setHidden([]); }} options={[["0", "Both teams"], ["1", "Team 1"], ["2", "Team 2"]]} />
          <Tabs value={trail} onChange={setTrail} options={TRAILS} />
        </div>
        <TrajectoryMap trajectories={trajectories} pitch={report.pitch} filter={filter} tRange={[t0, t1]} atTime={now} trail={trail === "all" ? null : Number(trail)} />
        <div className="mt-3 flex items-center gap-3">
          <button className="btn btn-sm" onClick={() => { if (!playing && now >= t1) setAt(t0); setPlaying(!playing); }} aria-label={playing ? "Pause" : "Play"}>{playing ? <Pause size={14} /> : <Play size={14} />}</button>
          <input type="range" className="min-w-0 flex-1" min={t0} max={t1} step={0.1} value={now} onChange={(e) => { setPlaying(false); setAt(Number(e.target.value)); }} aria-label="Time" />
          <span className="w-28 text-right text-sm tabular-nums text-slate-600 dark:text-slate-300">{fmtClock(now)} / {fmtClock(t1)}</span>
        </div>
        <p className="hint mt-2">Select a dot to review that track at its displayed frame. A path stops where a player could not be measured.
          {calibrated < shots.length && ` ${calibrated} of ${shots.length} camera shots are calibrated, so other parts of the video show nothing here.`}</p>
        <Advanced title={`Choose players (${shown ? shown.length : ids.length} of ${ids.length} shown)`} className="mt-3">
          <div className="flex flex-wrap gap-1.5">
            {ids.map((id) => {
              const on = !hidden.includes(id);
              const suggestion = report.players?.[id]?.jersey_advisory;
              return (
                <button key={id} aria-pressed={on} className={`chip border ${on ? "border-slate-400 bg-white dark:bg-slate-700" : "border-slate-200 text-slate-400 dark:border-slate-700"}`}
                  onClick={() => setHidden((h) => (h.includes(id) ? h.filter((x) => x !== id) : [...h, id]))} title={`Track ${id}`}>
                  <span className="h-2 w-2 rounded-full" style={{ background: TEAM[trajectories.players[id].team]?.color }} />Track {id}
                  {suggestion?.status === "number" && <span>· shirt ~{suggestion.number}</span>}
                </button>
              );
            })}
            {hidden.length > 0 && <button className="chip border border-blue-300 text-blue-700 dark:border-blue-700 dark:text-blue-300" onClick={() => setHidden([])}>Show all</button>}
          </div>
          <p className="hint mt-2">The map always shows track IDs. Shirt numbers marked ~ are suggestions.</p>
        </Advanced>
      </Card>

      <div className="grid gap-5 lg:grid-cols-2">
        {[1, 2].filter((t) => !teamNo || t === teamNo).map((t) => (
          <Card key={t} className="!p-4" title={<span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: TEAM[t].color }} />{TEAM[t].name} heatmap</span>}>
            {heat?.[t] ? <HeatmapPitch heat={heat[t]} color={TEAM[t].color} pitch={report.pitch} /> : <Empty title="No measured positions for this team" />}
            <p className="hint mt-2">Brighter means more time spent there. Built from measured positions only{heat?.[t] ? `, ${heat[t].samples} samples` : ""}.</p>
          </Card>
        ))}
      </div>
    </>
  );
}
