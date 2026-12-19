import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Plus, RefreshCw } from "lucide-react";
import { useLab } from "../context/LabContext.jsx";
import { api } from "../lib/api.js";
import { Card, Chip, ErrorBox, JobChip, Notice, PageHeader, ProgressBar } from "../components/ui.jsx";
import IncidentDraft from "../components/IncidentDraft.jsx";
import IncidentResult from "../components/IncidentResult.jsx";
import MatchScanDraft from "../components/MatchScanDraft.jsx";
import MatchScanResult from "../components/MatchScanResult.jsx";
import { EvaluationDraft, EvaluationResult } from "../components/SpottingEvaluation.jsx";
import { reviewWindow } from "../lib/scans.js";

const STAGES = { load_v7c: "Loading V7c", sample_views: "Processing camera views", score_incident: "Combining four head scores",
  verify_cohort: "Checking registration", scan_matches: "Scanning the cohort", match_events: "Matching alerts to events",
  verify_source: "Verifying recording", timeline: "Reading video timestamps", scan_windows: "Scanning windows", select_peaks: "Selecting peaks" };

function Pending({ job, open }) {
  const { refreshJobs, models } = useLab();
  const [error, setError] = useState(null);
  const [pending, setPending] = useState(false);
  const active = ["running", "queued"].includes(job.status);
  async function act() {
    setPending(true);
    try {
      const updated = active ? await api.cancel(job.id) : await api.retry(job.id);
      await refreshJobs();
      open(updated.id);
    } catch (e) { setError(e); }
    finally { setPending(false); }
  }
  const { stage, done, total, fraction } = job.progress;
  const scan = job.type === "foul_scan";
  const evaluation = job.type === "foul_evaluation";
  return <Card title={job.config.title || (scan ? "Full-match scan" : "Incident review")} right={<JobChip status={job.status}/>}>
    <div className="space-y-3">
      {active && <>
        <p role="status" className="text-sm">{job.cancel_requested ? "Stopping…" : STAGES[stage] || "Waiting for the local worker"} {total > 0 && `· ${done}/${total}`}</p>
        <ProgressBar fraction={fraction}/>
      </>}
      {scan && <p className="hint">{active ? "You can leave this page and return to Scan history." : "Retry starts a new scan from the beginning."}</p>}
      {evaluation && <>
        <p className="hint">Retries use the same registered labels and restart the entire cohort. Save this digest separately for verification.</p>
        <p className="break-all font-mono text-xs">SHA-256 · {job.config.cohort_sha256}</p>
      </>}
      {job.config.views?.map((v, i) => <p key={v.video_id} className="hint">View {i + 1} · F{v.start}–{v.end}</p>)}
      <ErrorBox error={error || job.error}/>
      <button className="btn" disabled={pending || (active ? job.cancel_requested : !models?.foul?.available)} onClick={act}>
        {active ? "Cancel" : evaluation ? "Retry evaluation" : scan ? "Retry scan" : "Retry incident"}</button>
    </div>
  </Card>;
}

export default function Fouls() {
  const { videos, jobs, models, refreshModels, offline } = useLab();
  const [params, setParams] = useSearchParams();
  const evaluation = params.has("evaluation") || params.get("mode") === "evaluation";
  const scan = !evaluation && (params.has("scan") || params.get("mode") === "scan");
  const mode = evaluation ? "evaluation" : scan ? "scan" : "incident";
  const history = jobs.filter((j) => j.type === (evaluation ? "foul_evaluation" : scan ? "foul_scan" : "foul"));
  const selected = params.get(mode);
  const job = history.find((j) => j.id === selected);
  const source = (j) => videos.find((v) => v.id === j.video_id);
  const initial = videos.find((v) => v.id === params.get("video"));
  const anchor = params.has("frame") ? Number(params.get("frame")) : null;
  const model = models?.foul;
  const windowView = reviewWindow(initial, params);
  const open = (id) => setParams({ [mode]: id });
  useEffect(() => { window.scrollTo(0, 0); }, [selected, mode]);

  function body() {
    if (!selected && evaluation) return <EvaluationDraft open={open}/>;
    if (!selected) return scan ? <MatchScanDraft key={initial?.id} initial={initial} open={open}/> :
      <IncidentDraft key={`${initial?.id}-${anchor}-${windowView?.start}-${windowView?.end}`} initial={initial} anchor={anchor} windowView={windowView} open={open}/>;
    if (!job) return <Notice tone="info">Looking for this record. If its source was deleted, the result was removed with it.</Notice>;
    if (job.status !== "succeeded") return <Pending key={job.id} job={job} open={open}/>;
    if (evaluation) return <EvaluationResult key={job.id} id={job.id}/>;
    return scan ? <MatchScanResult key={job.id} job={job} video={source(job)}/> : <IncidentResult key={job.id} id={job.id} videos={videos}/>;
  }

  return <>
    <PageHeader title="Foul recognition" subtitle="Find possible incidents in one recording or review a play across cameras. No tracking or pitch calibration is required."
      actions={selected && <button className="btn btn-primary" onClick={() => setParams({ mode })}><Plus size={16}/>New {mode}</button>}/>
    <nav className="mb-5 flex flex-wrap gap-2" aria-label="Foul workflow">
      <Link className={`btn ${scan ? "btn-on" : ""}`} aria-current={scan ? "page" : undefined}
        to={initial ? `/fouls?mode=scan&video=${initial.id}` : "/fouls?mode=scan"}>Full-match scan</Link>
      <Link className={`btn ${mode === "incident" ? "btn-on" : ""}`} aria-current={mode === "incident" ? "page" : undefined}
        to={initial ? `/fouls?video=${initial.id}` : "/fouls"}>Incident review</Link>
      <Link className={`btn ${evaluation ? "btn-on" : ""}`} aria-current={evaluation ? "page" : undefined}
        to="/fouls?mode=evaluation">Independent evaluation</Link>
    </nav>
    <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_18rem] xl:grid-cols-[minmax(0,1fr)_21rem]">
      <div className="min-w-0 space-y-4">
        {offline && <Notice>The local service is offline. Reconnect to submit or retrieve a job.</Notice>}
        {!selected && !model?.available && <Notice>
          <p className="font-semibold">{model ? "Foul recognition unavailable" : "Checking the model…"}</p>
          {model?.issues.map((issue) => <p key={issue} className="mt-1 break-words">{issue}</p>)}
          <button className="btn btn-sm mt-3" onClick={refreshModels}><RefreshCw size={13}/>Check again</button>
        </Notice>}
        {body()}
      </div>
      <div className="min-w-0 space-y-4">
        <Card title={evaluation ? "Evaluation history" : scan ? "Scan history" : "Incident history"} right={<Chip>{history.length}</Chip>}>
          {!history.length && <p className="text-sm text-slate-500 dark:text-slate-400">Your local reviews will appear here. Each run keeps its own record.</p>}
          <div className="max-h-80 space-y-2 overflow-y-auto">
            {history.map((j) => <button key={j.id} aria-pressed={j.id === selected} onClick={() => open(j.id)}
              className={`btn w-full !justify-between text-left ${j.id === selected ? "btn-on" : ""}`}>
              <span className="min-w-0"><span className="block truncate">{j.config.title || source(j)?.name || j.id}</span>
                <span className="hint font-normal">{j.created.slice(5, 16).replace("T", " ")} · {evaluation ? `${j.config.matches.length} match(es)` : scan ? j.id.slice(0, 6) : `${j.config.views.length} view${j.config.views.length > 1 ? "s" : ""}`}</span>
              </span>
              <JobChip status={j.status}/>
            </button>)}
          </div>
        </Card>
        <Card title="Reading the result" right={model?.available && <Chip tone="green">V7c ready</Chip>}>
          {evaluation ? <div className="space-y-3 text-sm">
            <Chip tone="blue">full-match-001</Chip>
            <p>Each alert can match one foul in the same half within ±3 seconds. Repeated alerts count against precision.</p>
            <p>False alerts per hour use the duration of both halves, including stoppage time. Replays never add reference events.</p>
            <p className="hint">The 411-incident replay cannot establish full-match performance.</p>
            <a href="/api/evaluations/protocol" className="btn btn-sm" download="full-match-001.json">Download protocol</a>
          </div> : scan ? <div className="space-y-3 text-sm">
            <Chip tone="amber">Experimental spotting</Chip>
            <p>V7c scores 3-second windows every 1.5 seconds. A candidate needs a local peak of at least 0.50 and a rise of 0.10 above nearby play.</p>
            <p>The scanner keeps the strongest peak within 6 seconds. Nearby events can be missed. Check every window or download the scores for a closer look.</p>
            <p className="hint">A single broadcast view differs from the selected incidents in the validation replay. Full-match accuracy is unknown.</p>
          </div> : <div className="space-y-3 text-sm">
            <p>The model samples 16 frames per angle. Keep the challenge in view and trim unrelated play.</p>
            <p>Four heads score the same incident. Their mean determines the suggestion at a fixed threshold of 0.50.</p>
            <p>Scores are uncalibrated. Review the footage before drawing conclusions.</p>
            <p className="hint">V7c cannot identify an offender or decide a sanction. Use Full-match scan to find moments to review.</p>
          </div>}
        </Card>
      </div>
    </div>
  </>;
}
