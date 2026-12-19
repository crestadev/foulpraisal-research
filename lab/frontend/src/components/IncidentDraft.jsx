import { useEffect, useRef, useState } from "react";
import { Flag, UploadCloud, X } from "lucide-react";
import { useLab } from "../context/LabContext.jsx";
import { api } from "../lib/api.js";
import { uploadViews, viewError, viewFor } from "../lib/incidents.js";
import { Card, ErrorBox, Notice, ProgressBar } from "./ui.jsx";

function WindowEditor({ video, view, change, anchor }) {
  const [cursor, setCursor] = useState(() => Number.isInteger(anchor) && anchor >= 0 && anchor < video.frames ? anchor : Math.floor((view.start + view.end) / 2));
  const [preview, setPreview] = useState(cursor);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const handle = setTimeout(() => { setPreview(cursor); setFailed(false); }, 120);
    return () => clearTimeout(handle);
  }, [cursor]);
  const last = video.frames - 1;
  const move = (n) => setCursor(Math.min(last, Math.max(0, n)));
  const bound = (field, label) => <div className="flex-1">
    <label className="label" htmlFor={field}>{label} frame</label>
    <div className="flex flex-wrap gap-1">
      <input id={field} type="number" className="input min-w-16 flex-1" min={0} max={last} value={view[field]}
        onChange={(e) => change({ ...view, [field]: e.target.value === "" ? "" : e.target.valueAsNumber })}/>
      <button className="btn btn-sm" onClick={() => change({ ...view, [field]: cursor })}>Set {field}</button>
    </div>
  </div>;
  return <div className="space-y-3">
    <div className="relative flex min-h-32 items-center justify-center overflow-hidden rounded-xl bg-slate-950">
      {failed ? <p role="alert" className="text-sm text-white">Preview unavailable at frame {preview}</p> :
        <img key={preview} className="max-h-72 w-full object-contain" alt={`Preview at frame ${preview}`}
          src={`${api.urls.videoFrame(video.id, preview)}&width=960`} onError={() => setFailed(true)}/>}
      <span className="absolute left-2 top-2 rounded-md bg-black/75 px-2 py-1 text-xs text-white">F{preview}</span>
    </div>
    <div className="flex items-center gap-2">
      <button className="btn btn-sm" disabled={cursor === 0} onClick={() => move(cursor - 1)} aria-label="Previous frame">−1</button>
      <input className="min-w-0 flex-1" type="range" aria-label="Preview frame" min={0} max={last} value={cursor} onChange={(e) => move(+e.target.value)}/>
      <button className="btn btn-sm" disabled={cursor === last} onClick={() => move(cursor + 1)} aria-label="Next frame">+1</button>
      <span className="text-xs tabular-nums">{cursor} / {last}</span>
    </div>
    <div className="flex gap-3">{bound("start", "First")}{bound("end", "Last")}</div>
    <div className="flex flex-wrap items-center justify-between gap-2">
      <p className="hint">Scrub to the action and set both bounds. Frame numbers start at zero.</p>
      <button className="btn btn-sm" onClick={() => change(viewFor(video, cursor))}>Centre 4 s here</button>
    </div>
  </div>;
}

export default function IncidentDraft({ initial, anchor, windowView, open }) {
  const { videos, config, models, refreshVideos, refreshJobs } = useLab();
  const [title, setTitle] = useState("");
  const [views, setViews] = useState(() => initial ? [windowView || viewFor(initial, anchor)] : []);
  const [index, setIndex] = useState(0);
  const [same, setSame] = useState(false);
  const [authorised, setAuthorised] = useState(false);
  const [progress, setProgress] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(null);
  const input = useRef();
  const find = (id) => videos.find((v) => v.id === id);
  const current = views[index];
  const video = find(current?.video_id);
  const model = models?.foul;
  const synthetic = find(views[0]?.video_id)?.source_kind === "synthetic_demo";
  const issue = viewError(views, videos, model);
  const available = videos.filter((v) => (!views.length || v.source_kind !== "synthetic_demo") &&
    !views.some((row) => find(row.video_id)?.sha256 === v.sha256));

  function edit(next, focus) {
    setViews(next);
    setIndex(focus);
    setSame(false);
    setError(null);
  }

  async function upload(files) {
    if (!files.length || !authorised) return;
    setPending(true);
    setError(null);
    try {
      const { added, error } = await uploadViews(files, authorised, views.length, setProgress);
      await refreshVideos();
      if (added.length) edit([...views, ...added], views.length);
      if (error) setError(error);
    } catch (e) { setError(e); }
    finally {
      setProgress(null);
      setPending(false);
    }
  }

  async function submit() {
    setPending(true);
    setError(null);
    try {
      const job = await api.submitIncident({ title: title.trim(), views, same_incident: same });
      await refreshJobs();
      open(job.id);
    } catch (e) { setError(e); }
    finally { setPending(false); }
  }

  return <Card title="New incident" subtitle="Use one to four angles of the same play. Each view needs 16–900 frames.">
    <fieldset disabled={pending} className="min-w-0 space-y-4">
      <label className="block"><span className="label">Incident name (optional)</span>
        <input className="input" placeholder="e.g. Challenge near the penalty area" maxLength={80} value={title} onChange={(e) => setTitle(e.target.value)}/>
      </label>
      {views.length < 4 && !synthetic && <div className="space-y-3">
        {available.length > 0 && <select aria-label="Add a camera view" className="input" value="" onChange={(e) => edit([...views, viewFor(find(e.target.value))], views.length)}>
          <option value="" disabled>Add a view from the video library…</option>
          {available.map((v) => <option key={v.id} value={v.id}>{v.name} · {v.frames} frames · {v.id.slice(0, 6)}</option>)}
        </select>}
        <div className="space-y-2 rounded-xl border border-dashed border-slate-300 p-3 dark:border-slate-600">
          <label className="flex items-start gap-2 text-sm">
            <input type="checkbox" className="mt-1" checked={authorised} onChange={(e) => setAuthorised(e.target.checked)}/>
            I am allowed to process these clips on this computer.
          </label>
          <div className="flex flex-wrap items-center gap-2">
            <button className="btn btn-sm" disabled={!authorised} onClick={() => input.current.click()}><UploadCloud size={15}/>Upload camera clips</button>
            <input ref={input} hidden type="file" multiple accept="video/*,.avi,.mkv" onChange={(e) => { upload([...e.target.files]); e.target.value = ""; }}/>
            <p className="hint">Up to {config?.max_upload_mb ?? "…"} MB each · saved locally</p>
          </div>
          {progress != null && <ProgressBar fraction={progress}/>}
        </div>
      </div>}
      {views.length > 0 && <div className="flex flex-wrap gap-2">
        {views.map((view, i) => <div key={view.video_id} className="flex min-w-0 max-w-full">
          <button aria-pressed={i === index} className={`btn btn-sm min-w-0 !rounded-r-none ${i === index ? "btn-on" : ""}`} onClick={() => setIndex(i)}>
            <span className="truncate">{i + 1} · {find(view.video_id)?.name || "Missing view"} · F{view.start}–{view.end}</span>
          </button>
          <button className="btn btn-sm !rounded-l-none" aria-label={`Remove view ${i + 1}`} onClick={() => edit(views.filter((_, j) => i !== j), 0)}><X size={13}/></button>
        </div>)}
      </div>}
      {video && <WindowEditor key={video.id} view={current} video={video} anchor={initial?.id === video.id ? anchor : null}
        change={(next) => edit(views.map((v, i) => i === index ? next : v), index)}/>}
      {views.length > 1 && <label className="flex items-start gap-2 text-sm"><input className="mt-1" type="checkbox" checked={same} onChange={(e) => setSame(e.target.checked)}/>
        I checked that all selected ranges show the same incident from different cameras.</label>}
      {synthetic && <Notice tone="info">This generated clip can check the inference pipeline. It cannot support a foul decision.</Notice>}
      {views.length > 0 && issue && <Notice>{issue}</Notice>}
      <ErrorBox error={error}/>
      <button className="btn btn-primary" disabled={!model?.available || !!issue || (views.length > 1 && !same)} onClick={submit}>
        <Flag size={15}/>{synthetic ? "Run pipeline check" : "Score incident"}</button>
    </fieldset>
  </Card>;
}
