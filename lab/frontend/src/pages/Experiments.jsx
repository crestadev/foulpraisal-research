import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Loader2, Play } from "lucide-react";
import { api } from "../lib/api.js";
import { useLab } from "../context/LabContext.jsx";
import { Card, Chip, Empty, ErrorBox, JobChip, NeedAnalysis, Notice, PageHeader, ProgressBar, ProvenanceBanner } from "../components/ui.jsx";
import { MISSING, fmt, shortHash } from "../lib/format.js";
import { budgetLabel, comparisonSummary } from "../lib/jersey.js";

const RECIPES = [["historical", "Historical EfficientNet-B0"], ["whole_number", "Whole-number classifier"], ["digit_head", "Digit-compositional classifier"], ["colour_augmented_digit_head", "Colour-augmented digit classifier"]];
const GROUPS = { kit_and_number_in_fit_together: "Kit and number seen together", kit_present_number_in_fit: "Kit seen, number seen elsewhere", kit_absent_number_in_fit: "Kit unseen, number seen", kit_absent_number_absent: "Kit and number unseen" };

function Benchmark({ rows, choices }) {
  const picked = rows.filter((r) => choices.some((c) => c.recipe === r.recipe && c.fold === r.held_out_match));
  const groups = [...new Set(picked.map((r) => r.exposure_group))];
  const data = groups.map((g) => {
    const row = { group: GROUPS[g] || g.replaceAll("_", " ") };
    choices.forEach((c) => { const m = picked.find((r) => r.exposure_group === g && r.recipe === c.recipe && r.held_out_match === c.fold); row[`${c.recipe}/${c.fold}`] = m ? Math.round(m.top1_fraction * 1000) / 10 : null; row[`n_${c.recipe}/${c.fold}`] = m?.tracklets; });
    return row;
  });
  const colours = ["#0369a1", "#b45309", "#15803d", "#7c3aed"];
  return (
    <Card title="Published benchmark (development evidence)" subtitle="Five-frame top-1 on known-number tracklets of the held-out match, from the committed result summaries. Not measured on your video.">
      {data.length === 0 ? <p className="text-sm text-slate-500">No published counts for the selected research models. The historical model has no per-fold exposure breakdown.</p> : (
        <div className="h-80"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} layout="vertical" margin={{ left: 10, right: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="currentColor" strokeOpacity={0.08} />
          <XAxis type="number" unit="%" domain={[0, 100]} tick={{ fontSize: 11, fill: "currentColor", fillOpacity: 0.6 }} />
          <YAxis type="category" dataKey="group" width={190} tick={{ fontSize: 11, fill: "currentColor", fillOpacity: 0.7 }} />
          <Tooltip formatter={(v, n, p) => [`${v}% of ${p.payload[`n_${n}`]} tracklets`, n]} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {choices.map((c, i) => <Bar key={`${c.recipe}/${c.fold}`} dataKey={`${c.recipe}/${c.fold}`} fill={colours[i % 4]} />)}
        </BarChart></ResponsiveContainer></div>
      )}
      <p className="mt-2 text-xs text-slate-500">These matches belong to the release the historical classifier was fitted on. They are not independent validation, and they are unrelated to any observation below.</p>
    </Card>
  );
}

function Results({ result }) {
  const budgets = [...result.arms.map(String), ...(result.full ? ["full"] : [])];
  const [primary, select] = useState(result.frame_budget_for_comparison || budgets[0]);
  const { pairs, disagreements, message } = comparisonSummary(result, primary);
  const labels = result.models.map((m) => m.label);
  const tracks = useMemo(() => [...new Set(result.models.flatMap((m) => Object.keys(m.tracks)))].sort((a, b) => a - b), [result]);
  const disagree = new Set(disagreements.map((d) => String(d.track_id)));
  return (
    <div className="space-y-4">
      <Notice tone="info"><b>Demonstration observation, not accuracy.</b> {result.accuracy_note} Source: {result.data_source?.detector?.kind === "scripted_synthetic" ? "scripted synthetic detections (not a model)" : "model detections"}.</Notice>
      <Card title="Models compared">
        <div className="overflow-x-auto"><table className="w-full text-xs">
          <thead><tr className="border-b border-slate-200 dark:border-slate-700">{["Model", "Checkpoint (sha256)", "Fitting exposure", "Frame budgets", "Inference time", "ms per scored crop"].map((h) => <th key={h} className="th">{h}</th>)}</tr></thead>
          <tbody className="divide-y divide-slate-100 align-top dark:divide-slate-800">{result.models.map((m) => (
            <tr key={m.label}><td className="td font-medium">{m.label}</td><td className="td font-mono">{shortHash(m.model.checkpoint_sha256)}</td><td className="td max-w-xs">{m.model.fitting_exposure}</td>
              <td className="td">{budgets.join(", ")}</td><td className="td">{fmt(m.model_seconds, 2)} s model · {fmt(m.seconds, 2)} s total</td><td className="td">{m.crops_scored != null ? <>{fmt(m.ms_per_scored_crop, 2)} · {m.crops_scored} crops</> : MISSING}</td></tr>))}</tbody>
        </table></div>
      </Card>
      <Card title="Per-track predictions" subtitle="Amber rows mark disagreements. Only tracks with a candidate from at least two readers can be compared.">
        <div className="mb-3 flex flex-wrap gap-2">{budgets.map((a) => (
          <button key={a} className={`btn btn-sm ${a === primary ? "btn-on" : ""}`} aria-pressed={a === primary} onClick={() => select(a)}>{budgetLabel(a)}</button>
        ))}</div>
        <p className="mb-3 text-sm font-medium">{message}</p>
        <div className="overflow-x-auto"><table className="w-full text-xs">
          <thead><tr className="border-b border-slate-200 dark:border-slate-700"><th className="th">Track</th>{labels.map((l) => <th key={l} className="th">{l}</th>)}</tr></thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">{tracks.map((t) => (
            <tr key={t} className={disagree.has(t) ? "bg-amber-50 dark:bg-amber-950/30" : ""}>
              <td className="td font-medium">#{t}</td>
              {result.models.map((m) => {
                const r = m.tracks[t]?.arms?.[primary];
                return <td key={m.label} className="td">{r ? <><Chip tone={r.status === "number" ? "blue" : "slate"}>{r.status}</Chip> <span className="text-slate-500">cand. {r.candidate_number ?? MISSING} · {fmt(r.confidence, 2)}</span></> : MISSING}</td>;
              })}
            </tr>))}</tbody>
        </table></div>
      </Card>
      <div className="grid gap-4 md:grid-cols-2">
        <Card title={`Disagreements · ${budgetLabel(primary)}`}>
          {disagreements.length === 0 ? <p className="text-sm text-slate-500">{message}</p> : (
            <ul className="space-y-1 text-xs">{disagreements.map((d) => <li key={d.track_id}>Track {d.track_id} · {[d.candidate_differs && "candidates differ", d.status_differs && "decisions differ"].filter(Boolean).join(", ")}</li>)}</ul>)}
        </Card>
        <Card title="Pairwise agreement (descriptive)">
          <ul className="space-y-2 break-words text-xs">{pairs.map(([k, v]) => <li key={k}><b>{k}</b><br />{v.tracks ? <>{v.same_candidate}/{v.tracks} same candidate{v.same_status != null && ` · ${v.same_status}/${v.tracks} same decision`}</> : "No comparison available"}</li>)}</ul>
        </Card>
      </div>
    </div>
  );
}

export default function Experiments({ embedded }) {
  const lab = useLab();
  const { activeJobId, active, jobs, models, provenance } = lab;
  const [chosen, setChosen] = useState({ historical: false, whole_number: true, digit_head: true, colour_augmented_digit_head: true });
  const [folds, setFolds] = useState({ whole_number: "6", digit_head: "6", colour_augmented_digit_head: "6" });
  const [arms, setArms] = useState([1, 5, 25]);
  const [full, setFull] = useState(false);
  const [error, setError] = useState(null);
  const [expId, setExpId] = useState(null);
  const [result, setResult] = useState(null);
  const [bench, setBench] = useState(null);
  useEffect(() => { api.researchBenchmarks().then(setBench).catch(() => {}); }, []);
  const experiments = jobs.filter((j) => j.type === "experiment" && j.parent_job === activeJobId);
  const exp = experiments.find((j) => j.id === expId) || experiments[0];
  useEffect(() => {
    let current = true;
    setResult(null);
    if (exp?.status === "succeeded") {
      api.experimentResult(exp.id).then((r) => { if (current) setResult({ ...r.result, id: exp.id }); })
        .catch((e) => { if (current) setError(e); });
    }
    return () => { current = false; };
  }, [exp?.id, exp?.status]);

  if (!activeJobId || active?.status !== "succeeded") return (<>{!embedded && <PageHeader title="Experiment laboratory" />}<NeedAnalysis /></>);
  const choices = RECIPES.filter(([r]) => chosen[r]).map(([r]) => ({ recipe: r, fold: r === "historical" ? null : folds[r] }));
  const available = (c) => models?.jersey?.find((m) => m.recipe === c.recipe && (m.fold || null) === c.fold)?.available;
  const run = async () => {
    setError(null);
    try { const j = await api.experiment(activeJobId, { models: choices, arms, full }); setExpId(j.id); await lab.refreshJobs(); } catch (e) { setError(e); }
  };
  const running = exp && ["queued", "running"].includes(exp.status);

  return (
    <>
      <PageHeader title={embedded ? null : "Experiment laboratory"} subtitle="Run several shirt-number readers over the players already tracked in the selected analysis and compare what they read. Detection and tracking are not repeated." />
      <ProvenanceBanner provenance={provenance} />
      <div className="mb-4"><ErrorBox error={error} /></div>
      <div className="grid gap-4 xl:grid-cols-[1fr_1fr]">
        <Card title="Models">
          <div className="space-y-2">
            {RECIPES.map(([r, label]) => (
              <div key={r} className="flex flex-wrap items-center gap-3">
                <label className="flex w-72 items-center gap-2 text-sm"><input type="checkbox" checked={chosen[r]} onChange={(e) => setChosen({ ...chosen, [r]: e.target.checked })} />{label}</label>
                {r !== "historical" ? (
                  <div className="flex gap-1" role="radiogroup" aria-label={`${label} fold`}>
                    {["4", "6", "9"].map((f) => <label key={f} className={`btn btn-sm cursor-pointer ${folds[r] === f ? "btn-on" : ""}`}><input className="sr-only" type="radio" checked={folds[r] === f} onChange={() => setFolds({ ...folds, [r]: f })} />Match {f}</label>)}
                  </div>
                ) : <span className="text-xs text-slate-500">no folds</span>}
                {chosen[r] && !available({ recipe: r, fold: r === "historical" ? null : folds[r] }) && <Chip tone="red">checkpoint missing</Chip>}
              </div>
            ))}
          </div>
          <div className="mt-4 flex flex-wrap items-center gap-4 text-sm">
            <span className="label !mb-0">Frame budgets</span>
            {[1, 5, 25].map((a) => <label key={a} className="flex items-center gap-1"><input type="checkbox" checked={arms.includes(a)} onChange={(e) => setArms(e.target.checked ? [...arms, a].sort((x, y) => x - y) : arms.filter((x) => x !== a))} />{a}</label>)}
            <label className="flex items-center gap-1"><input type="checkbox" checked={full} onChange={(e) => setFull(e.target.checked)} />Full tracklet</label>
          </div>
          <div className="mt-4 flex items-center gap-3">
            <button className="btn btn-primary" disabled={choices.length < 2 || (!arms.length && !full) || running || choices.some((c) => !available(c))} onClick={run}>{running ? <Loader2 size={13} className="animate-spin" /> : <Play size={13} />}Run comparison</button>
            {choices.length < 2 && <span className="hint">Choose at least two readers.</span>}
            {exp && <span className="flex items-center gap-2 text-xs"><JobChip status={exp.status} />{running && <span className="w-32"><ProgressBar fraction={exp.progress?.fraction} /></span>}{exp.error && <span className="text-red-600">{exp.error}</span>}</span>}
          </div>
        </Card>
        {bench && <Benchmark rows={bench.rows} choices={choices.filter((c) => c.fold)} />}
      </div>
      <div className="mt-4">
        {result && result.id === exp?.id && result.parent_job === activeJobId ? <Results key={result.id} result={result} /> : <Empty title="No comparison yet">Choose models and run a comparison. Results describe this video only.</Empty>}
      </div>
    </>
  );
}
