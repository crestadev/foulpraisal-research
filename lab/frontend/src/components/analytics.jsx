import { useState } from "react";
import { ChevronDown, ChevronUp, AlertTriangle } from "lucide-react";
import { Card, Chip, CoverageBar, Notice } from "./ui.jsx";
import { fmt, fmtPct, fmtSeconds, isNum, reasonLabel, sortByNullable, TEAM, MISSING } from "../lib/format.js";

export function SummaryCards({ report }) {
  const rows = report.player_table || [];
  const measured = rows.filter((r) => r.status === "measured");
  const bc = report.ball_control;
  const cards = [
    ["Tracked people", rows.length, `${measured.length} with measured movement`],
    ["Observed valid time", measured.length ? fmtSeconds(Math.max(...measured.map((r) => r.observed_seconds || 0))) : MISSING, "longest trusted run set, not match time"],
    ["Camera usable", fmtPct((report.camera?.usable_fraction ?? null) === null ? null : report.camera.usable_fraction * 100, 0), `${report.camera?.segments?.length ?? 0} segment(s)`],
    ["Ball control unknown", fmtPct(bc?.unknown), "share of frames with no assignable control"],
  ];
  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      {cards.map(([label, value, hint]) => (
        <div key={label} className="card !p-4">
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">{label}</p>
          <p className="mt-1 text-2xl font-semibold tabular-nums">{value}</p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{hint}</p>
        </div>
      ))}
    </div>
  );
}

const COLUMNS = [
  { key: "distance", label: "Observed distance (m)", digits: 0 },
  { key: "avg_speed", label: "Avg speed (km/h)", digits: 1 },
  { key: "max_speed", label: "Max speed (km/h)", digits: 1 },
  { key: "sprints", label: "Sprints", digits: 0 },
  { key: "coverage", label: "Coverage", cov: true },
];

function reasonText(missing) {
  const entries = Object.entries(missing || {});
  return entries.length ? entries.map(([k, v]) => `${v} × ${reasonLabel(k)}`).join("\n") : "No missing samples recorded";
}

function TeamTable({ team, rows }) {
  const [sortKey, setSortKey] = useState("distance");
  const [desc, setDesc] = useState(true);
  const sorted = sortByNullable(rows, sortKey, desc);
  const toggle = (k) => (sortKey === k ? setDesc((d) => !d) : (setSortKey(k), setDesc(true)));
  return (
    <Card title={`${TEAM[team]?.name ?? `Team ${team}`} players`} right={<span className="text-xs text-slate-500">{rows.length} tracked</span>}>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-slate-200 dark:border-slate-700">
              <th className="th">Track</th>
              <th className="th">Jersey (advisory)</th>
              {COLUMNS.map((c) => (
                <th key={c.key} className="th cursor-pointer select-none hover:text-slate-800 dark:hover:text-slate-200" onClick={() => toggle(c.key)}>
                  {c.label}{sortKey === c.key && (desc ? <ChevronDown size={12} className="ml-0.5 inline" /> : <ChevronUp size={12} className="ml-0.5 inline" />)}
                </th>
              ))}
              <th className="th">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {sorted.map((p) => (
              <tr key={p.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                <td className="td font-medium"><span className="mr-2 inline-block h-2 w-2 rounded-full" style={{ background: TEAM[p.team]?.color }} />#{p.id}</td>
                <td className="td">
                  {p.jersey ? (p.jersey.status === "number" ? <Chip tone="blue" title="Predicted, advisory">~{p.jersey.number}</Chip>
                    : <Chip title={`candidate ${p.jersey.candidate_number}, confidence ${fmt(p.jersey.confidence, 2)}`}>{p.jersey.status}</Chip>) : MISSING}
                </td>
                {COLUMNS.map((c) => (
                  <td key={c.key} className="td" title={isNum(p[c.key]) ? undefined : "Unavailable: too little trusted, calibrated observation"}>
                    {c.cov ? <CoverageBar fraction={p.coverage} /> : isNum(p[c.key]) ? p[c.key].toFixed(c.digits) : <span className="text-slate-400">{MISSING}</span>}
                  </td>
                ))}
                <td className="td">
                  {p.status === "measured" ? <Chip tone="green">measured</Chip> : <Chip tone="amber" title={reasonText(p.missing)}>insufficient observation</Chip>}
                </td>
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
    <div className="space-y-4">
      {!hasMovement && (
        <Notice>
          <b>No physical measurements are available.</b> Distance, speed and sprints need a calibrated camera segment with enough trusted observation. Detection,
          tracking, team assignment and jersey advisories are still shown. Unavailable values are blank, never zero.
        </Notice>
      )}
      {[1, 2, 0].map((t) => {
        const list = rows.filter((r) => (r.team || 0) === t);
        return list.length ? <TeamTable key={t} team={t} rows={list} /> : null;
      })}
      <p className="text-xs text-slate-500">
        Distance is observed valid distance: the sum over trusted, continuous runs. Gaps, discontinuities, untrusted and extrapolated samples contribute nothing, so it is
        not a full-match total. Hover an &ldquo;insufficient observation&rdquo; status for the reasons.
      </p>
    </div>
  );
}

export function BallControl({ control }) {
  if (!control) return null;
  const parts = [["team_1", TEAM[1].color, "Team 1"], ["team_2", TEAM[2].color, "Team 2"]];
  return (
    <Card title="Estimated ball control" subtitle={control.basis}>
      <div className="flex h-7 w-full overflow-hidden rounded-md border border-slate-200 dark:border-slate-700" role="img" aria-label="Estimated ball control distribution">
        {parts.map(([k, color]) => isNum(control[k]) && control[k] > 0 && (
          <div key={k} style={{ width: `${control[k]}%`, background: color }} className="flex items-center justify-center text-xs font-medium text-white">{control[k] >= 6 ? `${control[k]}%` : ""}</div>
        ))}
        <div style={{ width: `${control.unknown}%` }} className="stripes flex items-center justify-center text-xs font-medium text-slate-700 dark:text-slate-200">{control.unknown >= 6 ? `${control.unknown}%` : ""}</div>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-4 text-xs text-slate-600 dark:text-slate-300">
        {parts.map(([k, color, name]) => <span key={k}><span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: color }} />{name} {fmtPct(control[k])}</span>)}
        <span><span className="stripes mr-1 inline-block h-2 w-3 rounded-sm" />Unknown {fmtPct(control.unknown)}</span>
      </div>
      {control.unknown_reasons && Object.keys(control.unknown_reasons).length > 0 && (
        <p className="mt-2 text-xs text-slate-500">Unknown frames: {Object.entries(control.unknown_reasons).map(([k, v]) => `${v} × ${k.replaceAll("_", " ")}`).join(", ")}.</p>
      )}
      <p className="mt-1 text-xs text-slate-500">
        Ball observations {control.ball_frames_observed ?? 0}, interpolated {control.ball_frames_interpolated ?? 0}, rejected {control.ball_observations_rejected ?? 0}. Interpolation is bounded
        and control is never carried forward from earlier frames.
      </p>
    </Card>
  );
}

export function TeamComparison({ teams }) {
  if (!teams) return null;
  const rows = [
    ["Players measured / tracked", (t) => `${t.players_measured} / ${t.players_total}`],
    ["Observed distance, all measured (m)", (t) => fmt(t.observed_distance_m, 0)],
    ["Observed distance per measured player (m)", (t) => fmt(t.mean_observed_distance_m, 0)],
    ["Mean of players' average speeds (km/h)", (t) => fmt(t.mean_avg_speed_kmh, 1)],
    ["Max speed (km/h)", (t) => fmt(t.max_speed_kmh, 1)],
    ["Sprints", (t) => (isNum(t.sprints) ? t.sprints : MISSING)],
    ["Observed seconds, summed", (t) => fmt(t.observed_seconds, 0)],
  ];
  return (
    <Card title="Team comparison" subtitle="Only measured players contribute. Teams with fewer measured players are not comparable by totals.">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-slate-200 dark:border-slate-700">
            <th className="th" />
            <th className="th"><span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: TEAM[1].color }} />Team 1</th>
            <th className="th"><span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: TEAM[2].color }} />Team 2</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
          {rows.map(([label, f]) => (
            <tr key={label}><td className="td text-slate-600 dark:text-slate-300">{label}</td><td className="td">{teams.team_1 ? f(teams.team_1) : MISSING}</td><td className="td">{teams.team_2 ? f(teams.team_2) : MISSING}</td></tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

export function MissingDataPanel({ rows, totals }) {
  const entries = Object.entries(totals || {}).sort((a, b) => b[1] - a[1]);
  const worst = rows.filter((r) => r.status !== "measured");
  return (
    <Card title="Measurement coverage and missing data" subtitle="Why samples were excluded from trusted statistics">
      {entries.length === 0 ? <p className="text-sm text-slate-500">No excluded samples recorded.</p> : (
        <ul className="space-y-1.5 text-sm">
          {entries.map(([k, v]) => (
            <li key={k} className="flex items-center justify-between gap-3">
              <span className="flex items-center gap-2">
                {["extrapolated", "outside_pitch", "behind_horizon", "non_finite"].includes(k) && <AlertTriangle size={13} className="text-amber-500" />}
                {reasonLabel(k)}
              </span>
              <span className="tabular-nums text-slate-500">{v} samples</span>
            </li>
          ))}
        </ul>
      )}
      {worst.length > 0 && <p className="mt-3 text-xs text-slate-500">{worst.length} of {rows.length} tracks have insufficient observation: {worst.map((w) => `#${w.id}`).join(", ")}.</p>}
    </Card>
  );
}
