import { useEffect, useState } from "react";
import { Download, LockKeyhole } from "lucide-react";
import { useLab } from "../context/LabContext.jsx";
import { api } from "../lib/api.js";
import { availableRecordings, cohortTemplate, readCohort } from "../lib/evaluation.js";
import { fmt, fmtFraction, shortHash } from "../lib/format.js";
import { matchClock } from "../lib/scans.js";
import { RecordingUpload } from "./MatchScanDraft.jsx";
import { Card, Chip, ErrorBox, Notice, Spinner } from "./ui.jsx";

function downloadTemplate(videos) {
  const blob = new Blob([JSON.stringify(cohortTemplate(videos), null, 2)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "private-cohort.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

export function EvaluationDraft({ open }) {
  const { videos, jobs, models, offline, refreshJobs } = useLab();
  const [chosen, setChosen] = useState([]);
  const [cohort, setCohort] = useState(null);
  const [error, setError] = useState(null);
  const [pending, setPending] = useState(false);
  const [progress, setProgress] = useState(null);
  const available = availableRecordings(videos, jobs);
  const selected = available.filter((v) => chosen.includes(v.id));

  async function load(file) {
    if (!file) return;
    setCohort(null);
    setPending(true);
    setError(null);
    try { setCohort(readCohort(await file.text(), available)); }
    catch (e) { setError(e); }
    finally { setPending(false); }
  }

  async function start() {
    setPending(true);
    setError(null);
    try {
      const job = await api.submitEvaluation(cohort);
      await refreshJobs();
      open(job.id);
    } catch (e) { setError(e); }
    finally { setPending(false); }
  }

  return <fieldset disabled={pending || progress != null} className="min-w-0 space-y-4">
    <Card title="1. Choose unseen matches" subtitle="Use one authorised recording per match. Uploading here leaves the scores hidden until evaluation.">
      <div className="space-y-4">
        <RecordingUpload progress={progress} setProgress={setProgress} onUploaded={(id) => setChosen((ids) => [...ids, id])}/>
        {available.length ? <div className="max-h-52 space-y-2 overflow-auto">
          {available.map((v) => <label key={v.id} className="flex items-center gap-3 text-sm">
            <input type="checkbox" checked={chosen.includes(v.id)} onChange={(e) =>
              setChosen(e.target.checked ? [...chosen, v.id] : chosen.filter((id) => id !== v.id))}/>
            <span className="min-w-0 flex-1 truncate">{v.name}</span><span className="hint">{shortHash(v.sha256)}</span>
          </label>)}
        </div> : <Notice tone="info">No unused match recordings available. Demos, short clips and recordings submitted for foul scoring are excluded.</Notice>}
        <button className="btn" disabled={!selected.length} onClick={() => downloadTemplate(selected)}>
          <Download size={16}/> Download private template ({selected.length})</button>
      </div>
    </Card>
    <Card title="2. Register blinded annotations" subtitle="Complete the template offline. Keep footage, annotations and exports private.">
      <div className="space-y-3 text-sm">
        <p>Record both halves and each live infringement in seconds from the first frame. Include stoppage time and exclude half-time. Use an empty list only for a reviewed match with no fouls.</p>
        <details className="hint">
          <summary className="cursor-pointer font-semibold">How to fill in the template</summary>
          <p className="mt-2">Use stable codes for match IDs and references to your permission, source, split audit and annotation records. List known prior match IDs and source hashes. Verify non-overlap externally before setting the three confirmations to true.</p>
          <p className="mt-2">Each half needs start_s and end_s. Each event needs event_id and time_s. For example, one annotated foul at 71.2 seconds would use the following list.</p>
          <pre className="mt-1 overflow-x-auto">{'[{"event_id":"f1","time_s":71.2}]'}</pre>
        </details>
        <label className="block"><span className="label">Completed cohort JSON</span>
          <input className="input" type="file" accept=".json,application/json" onChange={(e) => { load(e.target.files[0]); e.target.value = ""; }}/>
        </label>
        {cohort && <div className="space-y-2">
          <p className="break-all font-semibold">{String(cohort.cohort_id)} · {cohort.matches.length} match(es) in the file</p>
          <ul className="max-h-36 overflow-y-auto">{cohort.matches.map((m, i) => <li key={i} className="break-all">
            {String(m.match_id)} · {m.events.length} reference events · {shortHash(m.sha256)}</li>)}</ul>
          <Notice>Starting locks the complete file. You cannot change reference events or drop failed matches on retry.</Notice>
        </div>}
        <ErrorBox error={error}/>
        <button className="btn btn-primary" disabled={!cohort || offline || !models?.foul?.available} onClick={start}>
          <LockKeyhole size={16}/> Lock cohort and evaluate</button>
      </div>
    </Card>
  </fieldset>;
}

const METRICS = [["precision", "Precision"], ["recall", "Recall"], ["f1", "F1"], ["false_alerts_per_hour", "False alerts / h"]];
const display = (key, value) => key === "false_alerts_per_hour" ? fmt(value, 2) : fmtFraction(value, 1);
const clock = (t) => t == null ? "—" : matchClock(t);
const outcomes = { TP: "Matched", FP: "False alert", FN: "Missed" };

function EventLedger({ report }) {
  const [match, setMatch] = useState("");
  const [outcome, setOutcome] = useState("");
  const [offset, setOffset] = useState(0);
  const rows = report.ledger.filter((r) => (!match || r.match_id === match) && (!outcome || r.outcome === outcome));
  return <Card title="Event review" right={<Chip>{rows.length} events</Chip>}>
    <div className="mb-3 flex flex-wrap gap-2">
      <select className="input !w-auto max-w-full" aria-label="Match" value={match} onChange={(e) => { setMatch(e.target.value); setOffset(0); }}>
        <option value="">All matches</option>
        {report.matches.map((m) => <option key={m.match_id}>{m.match_id}</option>)}
      </select>
      <select className="input !w-auto" aria-label="Event outcome" value={outcome} onChange={(e) => { setOutcome(e.target.value); setOffset(0); }}>
        <option value="">All outcomes</option>
        {Object.entries(outcomes).map(([key, label]) => <option value={key} key={key}>{label}</option>)}
      </select>
    </div>
    <div className="overflow-auto">
      <table className="w-full whitespace-nowrap text-left text-xs tabular-nums">
        <thead><tr>{["Match", "Half", "Outcome", "Reference", "Alert", "Delay"].map((t) => <th key={t} className="p-2">{t}</th>)}</tr></thead>
        <tbody>{rows.slice(offset, offset + 15).map((r, i) => <tr key={i} className="border-t dark:border-slate-700">
          <td className="p-2">{r.match_id}</td><td>{r.half}</td>
          <td><Chip tone={r.outcome === "TP" ? "green" : r.outcome === "FN" ? "red" : "amber"}>{outcomes[r.outcome]}</Chip></td>
          <td className="p-2">{clock(r.reference_s)}</td><td className="p-2">{clock(r.alert_s)}</td><td>{fmt(r.delta_s, 3, "s")}</td>
        </tr>)}</tbody>
      </table>
    </div>
    {!rows.length && <p className="hint">No events for this selection.</p>}
    {rows.length > 15 && <div className="mt-3 flex items-center justify-between">
      <button className="btn btn-sm" disabled={!offset} onClick={() => setOffset(offset - 15)}>Previous</button>
      <span className="hint">{offset + 1}–{Math.min(offset + 15, rows.length)} of {rows.length}</span>
      <button className="btn btn-sm" disabled={offset + 15 >= rows.length} onClick={() => setOffset(offset + 15)}>Next</button>
    </div>}
  </Card>;
}

export function EvaluationReport({ report }) {
  const { evaluation_id: id, primary, protocol, matches, registration, intervals, sensitivity } = report;
  const primaryLabel = `±${protocol.primary_tolerance_s} s`;
  return <>
    <Card title={<span className="break-all">{registration.title}</span>} right={<Chip tone="blue">{protocol.id}</Chip>}
      subtitle={`${matches.length} match(es) · ${fmt(primary.seconds / 3600, 2, "h")} in play · ${primaryLabel} primary tolerance`}>
      <div className="space-y-4">
        <Notice tone="info">{report.notice}</Notice>
        <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
          {METRICS.map(([key, label]) => <div key={key} className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800">
            <p className="hint">{label}</p>
            <p className="text-xl font-bold tabular-nums">{display(key, primary[key])}</p>
            {intervals && <p className="hint">{intervals[key].bounds?.map((v) => display(key, v)).join(" – ") ?? "Unavailable"}
              <br/>{intervals[key].valid_draws.toLocaleString()} valid draws</p>}
          </div>)}
        </div>
        <p className="hint">{intervals ? "95% intervals resample whole matches. Few matches can give unstable estimates." : "One match. Between-match intervals unavailable."} A dash indicates an undefined metric.</p>
        <p className="text-sm">{primary.tp} matched · {primary.fp} false alerts · {primary.fn} missed · {primary.excluded_alerts} outside play · {fmt(primary.mean_abs_error_s, 2, "s")} mean absolute timing error</p>
        <div className="flex flex-wrap gap-2">
          <a className="btn btn-sm" href={api.urls.evaluation(id)} download><Download size={14}/>Full JSON</a>
          <a className="btn btn-sm" href={api.urls.evaluationExport(id, "matches")} download>Match CSV</a>
          <a className="btn btn-sm" href={api.urls.evaluationExport(id, "events")} download>Event CSV</a>
        </div>
        <details className="hint"><summary className="cursor-pointer">Registration and coverage</summary>
          <p className="my-2 break-all">Cohort SHA-256 · {registration.cohort_sha256}</p>
          {report.recordings.map((r) => <p className="break-all" key={r.match_id}>{r.match_id} · {r.windows.toLocaleString()} windows · {r.coverage.covered_frames.toLocaleString()} / {r.coverage.frames.toLocaleString()} recording frames covered</p>)}
        </details>
      </div>
    </Card>
    <Card title="By match and timing tolerance" subtitle="Each match uses the primary tolerance. The last two rows show pooled sensitivity checks.">
      <div className="max-h-72 overflow-auto">
        <table className="w-full whitespace-nowrap text-left text-xs tabular-nums">
          <thead><tr>{["Match", "TP", "FP", "FN", ...METRICS.map(([, label]) => label)].map((label) => <th key={label} className="p-2">{label}</th>)}</tr></thead>
          <tbody>{[...matches, ...sensitivity].map((r, i) => <tr key={i} className="border-t dark:border-slate-700">
            <td className="p-2 font-semibold">{r.match_id ?? `All · ±${r.tolerance_s} s`}</td>
            <td className="p-2">{r.tp}</td><td className="p-2">{r.fp}</td><td className="p-2">{r.fn}</td>
            {METRICS.map(([key]) => <td className="p-2" key={key}>{display(key, r[key])}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
    </Card>
    <EventLedger report={report}/>
  </>;
}

export function EvaluationResult({ id }) {
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    const controller = new AbortController();
    api.evaluation(id, controller.signal).then(setReport).catch((e) => { if (!controller.signal.aborted) setError(e); });
    return () => controller.abort();
  }, [id]);
  if (error) return <ErrorBox error={error}/>;
  return report ? <EvaluationReport report={report}/> : <Spinner label="Loading evaluation…"/>;
}
