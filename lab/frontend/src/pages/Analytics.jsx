import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Download, Ruler } from "lucide-react";
import { useLab } from "../context/LabContext.jsx";
import { api } from "../lib/api.js";
import { BallControl, MissingDataPanel, PlayerTable, SummaryCards, TeamComparison } from "../components/analytics.jsx";
import { LeaderboardChart, SpeedDistanceScatter, SpeedOverTime } from "../components/charts.jsx";
import { Advanced, NeedAnalysis, Notice, PageHeader, ProvenanceBanner } from "../components/ui.jsx";
import { leaderboard, missingSummary, playerRows, scatterRows, speedSeries } from "../lib/adapters.js";

export default function Analytics() {
  const { report, provenance, activeJobId, bundleError, freshness } = useLab();
  const [selected, setSelected] = useState([]);
  const series = useMemo(() => speedSeries(report, null), [report]);
  useEffect(() => { setSelected(series.keys.map((k) => k.id)); }, [series]);

  if (!report) return (<><PageHeader title="Match Analytics" />{bundleError ? <Notice>{bundleError}</Notice> : <NeedAnalysis />}</>);
  if (freshness?.report_matches_calibration === false) return <Notice>Measurements are out of date. <Link className="underline" to="/">Recalculate on Overview</Link></Notice>;
  const rows = playerRows(report);
  const uncalibrated = report.calibration?.mode === "uncalibrated";
  const measured = report.has_movement_data;
  const shots = report.camera?.segments || [];
  const calibrated = shots.filter((s) => s.calibrated).length;
  return (
    <>
      <PageHeader title="Match Analytics" subtitle="Distance, speed and ball control for the players the lab could measure."
        actions={<a className="btn" href={api.urls.artifact(activeJobId, "players.csv")}><Download size={15} />Download table</a>} />
      <ProvenanceBanner provenance={provenance} />
      {report.movement_limits && <p className="mb-4 text-sm text-slate-600 dark:text-slate-300">
        {report.movement_limits.estimator === "robust_spline_v1"
          ? "Speed and distance follow the same smoothed path through turns. Each break starts a new path."
          : `Speed uses a ${report.movement_limits.speed_window_s} s window.`}{" "}
        A track needs {report.movement_limits.min_observed_s} s of valid observation.
        Gaps and intervals above {report.movement_limits.max_speed_kmh} km/h add no distance or time.
      </p>}
      {!measured && (
        <div className="mb-5 flex flex-wrap items-center gap-4 rounded-2xl border border-blue-200 bg-blue-50 px-5 py-4 dark:border-blue-900 dark:bg-blue-950/30">
          <Ruler size={26} className="shrink-0 text-blue-600" />
          <div className="min-w-0 flex-1">
            <p className="font-semibold text-slate-900 dark:text-white">{uncalibrated ? "Distance and speed need a calibrated pitch" : "The calibrated shots hold too little data to measure anyone"}</p>
            <p className="text-sm text-slate-600 dark:text-slate-300">{uncalibrated ? "Players are tracked, but the lab does not yet know how pixels relate to metres. Mark a few pitch landmarks to unlock the measurements."
              : "Calibrate another camera shot, preferably a long wide one, or check the existing calibration."}</p>
          </div>
          <Link to="/calibration" className="btn btn-primary">{uncalibrated ? "Calibrate pitch" : "Open calibration"}<ArrowRight size={15} /></Link>
        </div>
      )}
      <div className="space-y-5">
        {measured && <SummaryCards report={report} />}
        {measured && <div className="grid gap-5 xl:grid-cols-2"><BallControl control={report.ball_control} /><TeamComparison teams={report.team_comparison} /></div>}
        <PlayerTable rows={rows} hasMovement={measured} />
        {measured && (
          <>
            <div className="grid gap-5 xl:grid-cols-3">
              <LeaderboardChart title="Distance" unit="m" entries={leaderboard(report, "distance")} subtitle="Covered while measured" />
              <LeaderboardChart title="Top speed" unit="km/h" digits={1} entries={leaderboard(report, "speed")} subtitle="Held over one second" />
              <LeaderboardChart title="Sprints" entries={leaderboard(report, "sprints")} subtitle="Above 21 km/h for a second or more" />
            </div>
            <div className="grid gap-5 xl:grid-cols-2">
              <SpeedDistanceScatter rows={scatterRows(report)} />
              <SpeedOverTime series={series} selected={selected} onToggle={(id) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]))} />
            </div>
          </>
        )}
        {!uncalibrated && (
          <Advanced title="Why are some values missing?" hint={calibrated < shots.length ? `${calibrated} of ${shots.length} camera shots are calibrated` : undefined} className="bg-white dark:bg-slate-800">
            <MissingDataPanel rows={rows} totals={missingSummary(report)} />
            <p className="hint mt-3 max-w-3xl">{report.scope}</p>
          </Advanced>
        )}
      </div>
    </>
  );
}
