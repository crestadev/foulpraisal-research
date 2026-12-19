import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Plus, RefreshCw } from "lucide-react";
import { useLab } from "../context/LabContext.jsx";
import { api } from "../lib/api.js";
import { Card, Chip, ErrorBox, JobChip, Notice, PageHeader, ProgressBar } from "../components/ui.jsx";
import IncidentDraft from "../components/IncidentDraft.jsx";
import IncidentResult from "../components/IncidentResult.jsx";

const STAGES = { load_v7c: "Loading V7c", sample_views: "Processing camera views", score_incident: "Combining four head scores" };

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
  return <Card title={job.config.title || "Incident review"} right={<JobChip status={job.status}/>}>
    <div className="space-y-3">
      {active && <>
        <p role="status" className="text-sm">{job.cancel_requested ? "Stopping…" : STAGES[stage] || "Waiting for the local worker"} {total > 0 && `· ${done}/${total}`}</p>
        <ProgressBar fraction={fraction}/>
      </>}
      {job.config.views.map((v, i) => <p key={v.video_id} className="hint">View {i + 1} · F{v.start}–{v.end}</p>)}
      <ErrorBox error={error || job.error}/>
      <button className="btn" disabled={pending || (active ? job.cancel_requested : !models?.foul?.available)} onClick={act}>
        {active ? "Cancel" : "Retry incident"}</button>
    </div>
  </Card>;
}

export default function Fouls() {
  const { videos, jobs, models, refreshModels, offline } = useLab();
  const [params, setParams] = useSearchParams();
  const incidents = jobs.filter((j) => j.type === "foul");
  const selected = params.get("incident");
  const job = incidents.find((j) => j.id === selected);
  const initial = videos.find((v) => v.id === params.get("video"));
  const anchor = params.has("frame") ? Number(params.get("frame")) : null;
  const model = models?.foul;
  const open = (id) => setParams({ incident: id });
  useEffect(() => { window.scrollTo(0, 0); }, [selected]);

  return <>
    <PageHeader title="Foul recognition" subtitle="Classify a selected play with V7c. You choose the incident and its camera views. No tracking or pitch calibration is required."
      actions={selected && <button className="btn btn-primary" onClick={() => setParams({})}><Plus size={16}/>New incident</button>}/>
    <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_18rem] xl:grid-cols-[minmax(0,1fr)_21rem]">
      <div className="min-w-0 space-y-4">
        {offline && <Notice>The local service is offline. Reconnect to submit or retrieve an incident.</Notice>}
        {!selected && !model?.available && <Notice>
          <p className="font-semibold">{model ? "Foul recognition unavailable" : "Checking the model…"}</p>
          {model?.issues.map((issue) => <p key={issue} className="mt-1 break-words">{issue}</p>)}
          <button className="btn btn-sm mt-3" onClick={refreshModels}><RefreshCw size={13}/>Check again</button>
        </Notice>}
        {selected ? !job ? <Notice tone="info">Looking for the saved incident. If a source was deleted, the result was removed with it.</Notice>
          : job.status === "succeeded" ? <IncidentResult key={job.id} id={job.id} videos={videos}/>
          : <Pending key={job.id} job={job} open={open}/>
          : <IncidentDraft key={`${initial?.id}-${anchor}`} initial={initial} anchor={anchor} open={open}/>}
      </div>
      <div className="min-w-0 space-y-4">
        <Card title="Incident history" right={<Chip>{incidents.length}</Chip>}>
          {!incidents.length && <p className="text-sm text-slate-500 dark:text-slate-400">Your local reviews will appear here. Each run keeps its own record.</p>}
          <div className="max-h-80 space-y-2 overflow-y-auto">
            {incidents.map((j) => <button key={j.id} aria-pressed={j.id === selected} onClick={() => open(j.id)}
              className={`btn w-full !justify-between text-left ${j.id === selected ? "btn-on" : ""}`}>
              <span className="min-w-0"><span className="block truncate">{j.config.title || j.id}</span>
                <span className="hint font-normal">{j.created.slice(5, 16).replace("T", " ")} · {j.config.views.length} view{j.config.views.length > 1 ? "s" : ""}</span>
              </span>
              <JobChip status={j.status}/>
            </button>)}
          </div>
        </Card>
        <Card title="Reading the result" right={model?.available && <Chip tone="green">V7c ready</Chip>}>
          <div className="space-y-3 text-sm">
            <p>The model samples 16 frames per angle. Keep the challenge in view and trim unrelated play.</p>
            <p>Four heads score the same incident. Their mean determines the suggestion at a fixed threshold of 0.50.</p>
            <p>Scores are uncalibrated. Review the footage before drawing conclusions.</p>
            <p className="hint">V7c cannot locate fouls in a full match, identify an offender or decide a sanction.</p>
          </div>
        </Card>
      </div>
    </div>
  </>;
}
