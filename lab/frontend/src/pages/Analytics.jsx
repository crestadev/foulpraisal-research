import { useEffect, useMemo, useState } from "react";
import { Download } from "lucide-react";
import { useLab } from "../context/LabContext.jsx";
import { api } from "../lib/api.js";
import { BallControl, MissingDataPanel, PlayerTable, SummaryCards, TeamComparison } from "../components/analytics.jsx";
import { LeaderboardChart, SpeedDistanceScatter, SpeedOverTime } from "../components/charts.jsx";
import { NeedAnalysis, Notice, PageHeader, ProvenanceBanner, Card } from "../components/ui.jsx";
import { leaderboard, missingSummary, playerRows, scatterRows, speedSeries } from "../lib/adapters.js";

export default function Analytics() {
  const { report, provenance, activeJobId, bundleError } = useLab();
  const [selected, setSelected] = useState([]);
  const series = useMemo(() => speedSeries(report, null), [report]);
  useEffect(() => { setSelected(series.keys.map((k) => k.id)); }, [series.keys.length]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!report) return (<><PageHeader title="Player and team analytics" />{bundleError ? <Notice>{bundleError}</Notice> : <NeedAnalysis />}</>);
  const rows = playerRows(report);
  const uncalibrated = report.calibration?.mode === "uncalibrated";
  return (
    <>
      <PageHeader title="Player and team analytics" subtitle="Statistics computed from trusted, calibrated observations only."
        actions={<a className="btn" href={api.urls.artifact(activeJobId, "players.csv")}><Download size={13} />players.csv</a>} />
      <ProvenanceBanner provenance={provenance} />
      {uncalibrated && <div className="mb-4"><Notice><b>Uncalibrated analysis.</b> Physical measurements are unavailable and shown as blanks. Calibrate a camera segment, then reanalyse, to obtain distance, speed and sprints.</Notice></div>}
      <div className="space-y-4">
        <SummaryCards report={report} />
        <div className="grid gap-4 xl:grid-cols-2"><BallControl control={report.ball_control} /><TeamComparison teams={report.team_comparison} /></div>
        <PlayerTable rows={rows} hasMovement={report.has_movement_data} />
        <div className="grid gap-4 xl:grid-cols-3">
          <LeaderboardChart title="Observed distance" unit="m" entries={leaderboard(report, "distance")} subtitle="Observed valid distance, not full-match distance" />
          <LeaderboardChart title="Maximum speed" unit="km/h" digits={1} entries={leaderboard(report, "speed")} subtitle="Highest one-second window speed" />
          <LeaderboardChart title="Sprints" entries={leaderboard(report, "sprints")} subtitle="Hysteresis 21 / 17 km/h, at least 1 s" />
        </div>
        <div className="grid gap-4 xl:grid-cols-2">
          <SpeedDistanceScatter rows={scatterRows(report)} />
          <SpeedOverTime series={series} selected={selected} onToggle={(id) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]))} />
        </div>
        <MissingDataPanel rows={rows} totals={missingSummary(report)} />
        <Card title="Scope"><p className="text-xs text-slate-500">{report.scope}</p></Card>
      </div>
    </>
  );
}
