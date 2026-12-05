import { useMemo, useState } from "react";
import { useLab } from "../context/LabContext.jsx";
import { Card, Chip, Empty, NeedAnalysis, Notice, PageHeader, ProvenanceBanner } from "../components/ui.jsx";
import { HeatmapPitch, TrajectoryMap } from "../components/pitch.jsx";
import { heatmapFromTrajectories } from "../lib/adapters.js";
import { TEAM, fmt, fmtSeconds } from "../lib/format.js";

export default function Tactical() {
  const { report, provenance } = useLab();
  const [team, setTeam] = useState(0);
  const [players, setPlayers] = useState(null);
  const duration = Math.round((report?.timing?.duration_s || 0) * 100) / 100;
  const [range, setRange] = useState(null);
  const [at, setAt] = useState(null);
  const tRange = range || [0, duration];

  const trajectories = report?.trajectories;
  const ids = useMemo(() => Object.entries(trajectories?.players || {}).filter(([, t]) => !team || t.team === team).map(([id]) => id), [trajectories, team]);
  const filter = (id, tr) => (!team || tr.team === team) && (!players || players.includes(id));
  const heat = useMemo(() => report && ({
    1: heatmapFromTrajectories(report, { team: 1, tRange, players }), 2: heatmapFromTrajectories(report, { team: 2, tRange, players }),
  }), [report, tRange[0], tRange[1], players]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!report) return (<><PageHeader title="Tactical intelligence" /><NeedAnalysis /></>);
  const segments = report.calibration?.segments || {};
  const calibrated = Object.entries(segments).filter(([, v]) => v.status === "calibrated").map(([k]) => k);
  const hasTraj = ids.length > 0 || Object.keys(trajectories?.players || {}).length > 0;
  const measured = (report.player_table || []).filter((p) => p.status === "measured");

  return (
    <>
      <PageHeader title="Tactical intelligence" subtitle="Bird's-eye positions, trajectories and heatmaps from trusted projected samples. Sampling is about five points per second." />
      <ProvenanceBanner provenance={provenance} />
      <div className="mb-4 flex flex-wrap items-center gap-2 text-xs">
        <Chip tone={calibrated.length ? "green" : "amber"}>{calibrated.length ? `calibrated segment ids: ${calibrated.join(", ")}` : "no calibrated segment"}</Chip>
        <Chip>{measured.length} of {(report.player_table || []).length} tracks have measured movement</Chip>
        <Chip title="Samples in uncalibrated segments, outside the pitch, extrapolated or with unreliable camera are never drawn">untrusted samples are not drawn</Chip>
      </div>
      {!hasTraj ? (
        <Empty title="No trusted positions to draw">
          {report.calibration?.mode === "uncalibrated"
            ? "This analysis has no calibration, so no pitch coordinates exist. Calibrate a camera segment and reanalyse."
            : "No sample was trusted: check the projection warnings on the calibration page."}
        </Empty>
      ) : (
        <div className="grid gap-4 xl:grid-cols-[1fr_320px]">
          <Card title="Bird's-eye view and trajectories" subtitle={`${fmtSeconds(tRange[0])} to ${fmtSeconds(tRange[1])}${at !== null ? ` · positions at ${fmt(at, 1)} s` : " · positions at the end of the range"}`}>
            <TrajectoryMap trajectories={trajectories} pitch={report.pitch} filter={filter} tRange={tRange} atTime={at} />
            <div className="mt-4 grid gap-3 md:grid-cols-2">
              <div>
                <label className="label">Time range (s)</label>
                <div className="flex items-center gap-2 text-xs">
                  <input type="number" className="input !w-20" min={0} max={duration} step={0.5} value={tRange[0]} onChange={(e) => setRange([Number(e.target.value), tRange[1]])} />
                  <span>to</span>
                  <input type="number" className="input !w-20" min={0} max={duration} step={0.5} value={tRange[1]} onChange={(e) => setRange([tRange[0], Number(e.target.value)])} />
                  <button className="btn !py-1" onClick={() => { setRange(null); setAt(null); }}>Full clip</button>
                </div>
              </div>
              <div>
                <label className="label" htmlFor="at">Position at time</label>
                <input id="at" type="range" className="w-full" min={tRange[0]} max={Math.max(tRange[1], tRange[0] + 0.1)} step={0.1} value={at ?? tRange[1]} onChange={(e) => setAt(Number(e.target.value))} />
              </div>
            </div>
          </Card>
          <Card title="Filters">
            <div className="space-y-3 text-sm">
              <div>
                <span className="label">Team</span>
                <div className="flex gap-1">
                  {[[0, "Both"], [1, "Team 1"], [2, "Team 2"]].map(([v, l]) => <button key={v} className={`btn !py-1 ${team === v ? "!border-sky-600 !bg-sky-50 dark:!bg-sky-950/40" : ""}`} onClick={() => { setTeam(v); setPlayers(null); }}>{l}</button>)}
                </div>
              </div>
              <div>
                <span className="label">Players</span>
                <div className="flex flex-wrap gap-1.5">
                  {ids.map((id) => {
                    const on = !players || players.includes(id);
                    return (
                      <button key={id} className={`chip border ${on ? "border-slate-500" : "border-slate-200 text-slate-400 dark:border-slate-700"}`} onClick={() => setPlayers((p) => { const cur = p || ids; return cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]; })}>
                        <span className="h-2 w-2 rounded-full" style={{ background: TEAM[trajectories.players[id].team]?.color }} />#{id}
                      </button>
                    );
                  })}
                </div>
              </div>
              <Notice tone="info">Trajectories draw trusted samples only. Where a player has gaps the line is drawn straight across them, so read gaps from the coverage figures on the analytics page.</Notice>
            </div>
          </Card>
          <Card title="Team heatmaps" subtitle="Built from the sampled trusted positions in the selected time range and players. Each map is normalised to its own densest cell." className="xl:col-span-2">
            <div className="grid gap-4 md:grid-cols-2">
              {[1, 2].map((t) => (
                <div key={t}>
                  <h3 className="mb-1"><span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: TEAM[t].color }} />{TEAM[t].name}{heat?.[t] ? <span className="ml-2 text-xs font-normal text-slate-500">{heat[t].samples} samples</span> : null}</h3>
                  {heat?.[t] ? <HeatmapPitch heat={heat[t]} color={TEAM[t].color} pitch={report.pitch} /> : <Empty title="No trusted samples">None for this team in the current selection.</Empty>}
                </div>
              ))}
            </div>
          </Card>
        </div>
      )}
    </>
  );
}
