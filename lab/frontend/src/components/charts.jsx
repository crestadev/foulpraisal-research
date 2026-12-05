import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, LabelList, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { Card, Empty } from "./ui.jsx";
import { TEAM, fmt } from "../lib/format.js";

const axis = { fontSize: 11, fill: "currentColor", fillOpacity: 0.55 };
const grid = <CartesianGrid strokeDasharray="3 3" stroke="currentColor" strokeOpacity={0.08} />;

function Tip({ active, payload, rows }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className="rounded-md border border-slate-200 bg-white px-3 py-2 text-xs shadow-lg dark:border-slate-600 dark:bg-slate-800">
      {rows(d).map(([k, v]) => <p key={k}><span className="text-slate-500">{k}: </span><span className="font-semibold">{v}</span></p>)}
    </div>
  );
}

export function LeaderboardChart({ title, unit, entries, digits = 0, subtitle }) {
  const data = entries.slice(0, 12).map((e) => ({ name: `#${e.player_id}`, value: e.value, team: e.team }));
  return (
    <Card title={title} subtitle={subtitle}>
      {data.length === 0 ? <Empty title="No measured players">Leaderboards only include players with measured values.</Empty> : (
        <div style={{ height: Math.max(140, data.length * 26 + 40) }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} layout="vertical" margin={{ left: 8, right: 44 }}>
              {grid}
              <XAxis type="number" tick={axis} axisLine={false} tickLine={false} unit={unit ? ` ${unit}` : ""} domain={[0, (max) => Math.max(1, max)]} allowDecimals={digits > 0} />
              <YAxis type="category" dataKey="name" tick={axis} axisLine={false} tickLine={false} width={44} />
              <Tooltip content={<Tip rows={(d) => [["Track", d.name], [title, `${fmt(d.value, digits)} ${unit || ""}`], ["Team", TEAM[d.team]?.name]]} />} cursor={{ fillOpacity: 0.06 }} />
              <Bar dataKey="value" radius={[0, 3, 3, 0]} isAnimationActive={false}>
                {data.map((d, i) => <Cell key={i} fill={TEAM[d.team]?.color || TEAM[0].color} fillOpacity={0.85} />)}
                <LabelList dataKey="value" position="right" formatter={(v) => fmt(v, digits)} style={{ fontSize: 11, fill: "currentColor", fillOpacity: 0.7 }} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
      {data.length > 0 && data.every((d) => d.value === 0) && <p className="mt-1 text-center text-xs text-slate-500">Measured value is 0 for all {data.length} players.</p>}
    </Card>
  );
}

export function SpeedDistanceScatter({ rows }) {
  const t1 = rows.filter((r) => r.team === 1);
  const t2 = rows.filter((r) => r.team === 2);
  const t0 = rows.filter((r) => ![1, 2].includes(r.team));
  return (
    <Card title="Average speed against observed distance" subtitle="One point per measured player. Players without measurements are not plotted, not plotted at zero.">
      {rows.length === 0 ? <Empty title="Nothing to plot" /> : (
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 4, right: 16, bottom: 26, left: 4 }}>
              {grid}
              <XAxis dataKey="x" type="number" name="Observed distance" unit=" m" tick={axis} axisLine={false} tickLine={false}
                label={{ value: "Observed valid distance (m)", position: "insideBottom", offset: -12, fontSize: 11, fill: "currentColor", fillOpacity: 0.6 }} />
              <YAxis dataKey="y" type="number" name="Average speed" unit=" km/h" tick={axis} axisLine={false} tickLine={false}
                label={{ value: "Average speed (km/h)", angle: -90, position: "insideLeft", fontSize: 11, fill: "currentColor", fillOpacity: 0.6 }} />
              <ZAxis range={[90, 90]} />
              <Tooltip content={<Tip rows={(d) => [["Track", `#${d.id}`], ["Distance", `${fmt(d.x, 0)} m`], ["Avg speed", `${fmt(d.y, 1)} km/h`], ["Max speed", `${fmt(d.max, 1)} km/h`]]} />} />
              <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: 12 }} />
              {t1.length > 0 && <Scatter name="Team 1" data={t1} fill={TEAM[1].color} fillOpacity={0.8} />}
              {t2.length > 0 && <Scatter name="Team 2" data={t2} fill={TEAM[2].color} fillOpacity={0.8} />}
              {t0.length > 0 && <Scatter name="Unassigned" data={t0} fill={TEAM[0].color} fillOpacity={0.8} />}
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      )}
    </Card>
  );
}

export function SpeedOverTime({ series, selected, onToggle }) {
  const { rows, keys } = series;
  const teamKeys = ["team_1", "team_2"].filter((k) => rows.some((r) => r[k] !== null && r[k] !== undefined));
  return (
    <Card title="Speed over time" subtitle="Local-regression speed over a one-second window. Gaps stay gaps: the line breaks where no trusted measurement exists.">
      {keys.length === 0 ? <Empty title="No speed series">No player has a measured speed.</Empty> : (
        <>
          <div className="mb-3 flex flex-wrap gap-1.5">
            {keys.map((k) => (
              <button key={k.key} className={`chip border ${selected.includes(k.id) ? "border-slate-500 bg-slate-100 dark:bg-slate-700" : "border-slate-200 text-slate-400 dark:border-slate-700"}`}
                onClick={() => onToggle(k.id)}>
                <span className="h-2 w-2 rounded-full" style={{ background: TEAM[k.team]?.color }} />#{k.id}
              </button>
            ))}
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 18, left: 4 }}>
                {grid}
                <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tick={axis} axisLine={false} tickLine={false} unit=" s"
                  label={{ value: "Time (s)", position: "insideBottom", offset: -10, fontSize: 11, fill: "currentColor", fillOpacity: 0.6 }} />
                <YAxis tick={axis} axisLine={false} tickLine={false} unit=" km/h" width={64} />
                <Tooltip formatter={(v) => (v === null || v === undefined ? "unavailable" : `${Number(v).toFixed(1)} km/h`)} labelFormatter={(t) => `${t} s`} />
                <Legend verticalAlign="top" height={40} wrapperStyle={{ fontSize: 12 }} />
                {keys.filter((k) => selected.includes(k.id)).map((k) => (
                  <Line key={k.key} type="monotone" dataKey={k.key} name={`#${k.id}`} stroke={TEAM[k.team]?.color} strokeOpacity={0.45} dot={false} strokeWidth={1.2} connectNulls={false} isAnimationActive={false} />
                ))}
                {teamKeys.map((k) => (
                  <Line key={k} type="monotone" dataKey={k} name={`${TEAM[k === "team_1" ? 1 : 2].name} mean`} stroke={TEAM[k === "team_1" ? 1 : 2].color} strokeWidth={2.5} dot={false} connectNulls={false} isAnimationActive={false} />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </>
      )}
    </Card>
  );
}
