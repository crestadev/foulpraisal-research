import { useState } from "react";
import { Link } from "react-router-dom";
import { reviewLink } from "../lib/playerReview.js";
import { ChevronDown, ChevronUp, Gauge, Route, Target, Users } from "lucide-react";
import { Card, Chip, CoverageBar, Stat } from "./ui.jsx";
import { fmt, fmtPct, isNum, reasonLabel, sortByNullable, TEAM, MISSING } from "../lib/format.js";

export function SummaryCards({ report }) {
  const rows = report.player_table || [];
  const measured = rows.filter((r) => r.status === "measured");
  const top = measured.reduce((b, r) => (isNum(r.max_speed_kmh) && (!b || r.max_speed_kmh > b.max_speed_kmh) ? r : b), null);
  const far = measured.reduce((b, r) => (isNum(r.observed_distance_m) && (!b || r.observed_distance_m > b.observed_distance_m) ? r : b), null);
  const bc = report.ball_control;
  return (
    <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,13rem),1fr))] gap-3">
      <Stat icon={Users} label="Players measured" value={`${measured.length} of ${rows.length}`} hint="Tracked players with enough trusted positions for distance and speed" />
      <Stat icon={Gauge} tone="amber" label={top ? `Top speed · player ${top.player_id}` : "Top speed"} value={top ? `${top.max_speed_kmh.toFixed(1)} km/h` : MISSING} hint="Highest speed held over one second" />
      <Stat icon={Route} tone="green" label={far ? `Longest distance · player ${far.player_id}` : "Longest distance"} value={far ? `${far.observed_distance_m.toFixed(0)} m` : MISSING} hint="Distance covered while the player was measured, not a full-match total" />
      <Stat icon={Target} tone="violet" label="Ball control known" value={isNum(bc?.unknown) ? fmtPct(100 - bc.unknown, 0) : MISSING} hint="Share of frames in which a team could be given the ball" />
    </div>
  );
}

const COLUMNS = [
  { key: "distance", label: "Distance (m)", digits: 2 },
  { key: "avg_speed", label: "Avg speed (km/h)", digits: 1 },
  { key: "max_speed", label: "Top speed (km/h)", digits: 1 },
  { key: "sprints", label: "Sprints", digits: 0 },
  { key: "coverage", label: "Measured for", cov: true },
];

const reasonText = (missing) => Object.entries(missing || {}).map(([k, v]) => `${v} frames: ${reasonLabel(k)}`).join("\n") || "Too few trusted positions";

function Shirt({ jersey }) {
  if (!jersey) return null;
  return jersey.status === "number" ? <Chip tone="blue" title="Shirt number read by the model. A suggestion, not a confirmed identity.">no. {jersey.number}</Chip> : null;
}

function TeamTable({ team, rows, measuredOnly }) {
  const [sortKey, setSortKey] = useState(measuredOnly ? "distance" : "seen");
  const [desc, setDesc] = useState(true);
  const sorted = sortByNullable(rows, sortKey, desc);
  const toggle = (k) => (sortKey === k ? setDesc((d) => !d) : (setSortKey(k), setDesc(true)));
  const Head = ({ k, children }) => (
    <th className="th cursor-pointer select-none hover:text-slate-800 dark:hover:text-slate-200" onClick={() => toggle(k)}>
      {children}{sortKey === k && (desc ? <ChevronDown size={12} className="ml-0.5 inline" /> : <ChevronUp size={12} className="ml-0.5 inline" />)}
    </th>
  );
  return (
    <Card title={<span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: TEAM[team]?.color }} />{TEAM[team]?.name ?? `Team ${team}`}</span>}
      right={<span className="text-xs text-slate-500">{rows.length} tracked</span>} className="min-w-0">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-slate-200 dark:border-slate-700">
              <th className="th">Player</th>
              {measuredOnly ? COLUMNS.map((c) => <Head key={c.key} k={c.key}>{c.label}</Head>) : <Head k="seen">Time in view (s)</Head>}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-700/60">
            {sorted.map((p) => (
              <tr key={p.id} className="hover:bg-slate-50 dark:hover:bg-slate-700/40">
                <td className="td whitespace-nowrap font-medium"><Link className="mr-2 text-blue-600 underline dark:text-blue-400" to={reviewLink(p.id)} aria-label={`Review track ${p.id}`}>#{p.id}</Link><Shirt jersey={p.jersey} /></td>
                {measuredOnly ? COLUMNS.map((c) => (
                  <td key={c.key} className="td" title={p.status === "measured" ? undefined : reasonText(p.missing)}>
                    {c.cov ? <CoverageBar fraction={p.coverage} /> : isNum(p[c.key]) ? p[c.key].toFixed(c.digits) : <span className="text-slate-300 dark:text-slate-600">{MISSING}</span>}
                  </td>
                )) : <td className="td">{fmt(p.seen, 1)}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

export function PlayerTable({ rows, hasMovement }) {
  if (!rows.length) return null;
  return (
    <div>
      <div className="grid gap-5 xl:grid-cols-2">
        {[1, 2, 0].map((t) => {
          const list = rows.filter((r) => (r.team || 0) === t);
          return list.length ? <TeamTable key={t} team={t} rows={list} measuredOnly={hasMovement} /> : null;
        })}
      </div>
      <p className="hint mt-2">
        Select a track number to review its movement. A player who leaves and returns may have another track ID.
        {hasMovement && " A dash means too little trusted data for that player. Hover it for the reason. Distance counts only the time a player was measured."}
      </p>
    </div>
  );
}

export function BallControl({ control }) {
  if (!control) return null;
  const parts = [["team_1", TEAM[1].color, "Team 1"], ["team_2", TEAM[2].color, "Team 2"]];
  return (
    <Card title="Ball control" subtitle="Estimated from which player is closest to the ball. Not official possession.">
      <div className="flex h-8 w-full overflow-hidden rounded-lg" role="img" aria-label="Estimated ball control">
        {parts.map(([k, color]) => isNum(control[k]) && control[k] > 0 && (
          <div key={k} style={{ width: `${control[k]}%`, background: color }} className="flex items-center justify-center text-xs font-semibold text-white">{control[k] >= 8 ? `${control[k].toFixed(0)}%` : ""}</div>
        ))}
        <div style={{ width: `${control.unknown}%` }} className="stripes flex items-center justify-center text-xs font-semibold text-slate-700 dark:text-slate-200">{control.unknown >= 8 ? `${control.unknown.toFixed(0)}%` : ""}</div>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-4 text-sm text-slate-600 dark:text-slate-300">
        {parts.map(([k, color, name]) => <span key={k}><span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: color }} />{name} {fmtPct(control[k], 0)}</span>)}
        <span><span className="stripes mr-1.5 inline-block h-2.5 w-3.5 rounded-sm" />Unknown {fmtPct(control.unknown, 0)}</span>
      </div>
      {control.unknown > 0 && <ul className="hint mt-2">
        {Object.entries(control.unknown_reasons ?? {}).map(([key, count]) => <li key={key}>{count} frames · {reasonLabel(key)}</li>)}
      </ul>}
    </Card>
  );
}

export function TeamComparison({ teams }) {
  if (!teams?.team_1 || !teams?.team_2) return null;
  const rows = [
    ["Players measured", "players_measured", 0], ["Distance per player (m)", "mean_observed_distance_m", 0], ["Average speed (km/h)", "mean_avg_speed_kmh", 1],
    ["Top speed (km/h)", "max_speed_kmh", 1], ["Sprints", "sprints", 0],
  ];
  return (
    <Card title="Team comparison" subtitle="Measured players only. Totals are not comparable when one team has fewer measured players.">
      <div className="mb-2 flex justify-between text-sm font-semibold"><span style={{ color: TEAM[1].color }}>Team 1</span><span style={{ color: TEAM[2].color }}>Team 2</span></div>
      <div className="space-y-3">
        {rows.map(([label, key, digits]) => {
          const a = teams.team_1[key]; const b = teams.team_2[key];
          const max = Math.max(isNum(a) ? a : 0, isNum(b) ? b : 0, 1e-9);
          return (
            <div key={key}>
              <div className="flex items-baseline justify-between text-sm"><span className="w-16 tabular-nums font-semibold">{fmt(a, digits)}</span><span className="text-xs text-slate-500">{label}</span><span className="w-16 text-right tabular-nums font-semibold">{fmt(b, digits)}</span></div>
              <div className="mt-1 flex gap-1">
                <div className="flex h-2 flex-1 justify-end overflow-hidden rounded-l-full bg-slate-100 dark:bg-slate-700">{isNum(a) && <div style={{ width: `${(100 * a) / max}%`, background: TEAM[1].color }} />}</div>
                <div className="flex h-2 flex-1 overflow-hidden rounded-r-full bg-slate-100 dark:bg-slate-700">{isNum(b) && <div style={{ width: `${(100 * b) / max}%`, background: TEAM[2].color }} />}</div>
              </div>
            </div>
          );
        })}
      </div>
    </Card>
  );
}

export function MissingDataPanel({ rows, totals }) {
  const entries = Object.entries(totals || {}).sort((a, b) => b[1] - a[1]);
  const worst = rows.filter((r) => r.status !== "measured");
  return (
    <div className="text-sm">
      {entries.length === 0 ? <p className="hint">Every tracked position could be used.</p> : (
        <ul className="max-w-xl space-y-1.5">
          {entries.map(([k, v]) => <li key={k} className="flex items-center justify-between gap-3"><span>{reasonLabel(k)}</span><span className="tabular-nums text-slate-500">{v} player-frames</span></li>)}
        </ul>
      )}
      {worst.length > 0 && <p className="hint mt-3">{worst.length} of {rows.length} tracked players have too little trusted data to be measured.</p>}
    </div>
  );
}
