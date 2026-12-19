import { useRef, useState } from "react";
import { ScanLine, UploadCloud } from "lucide-react";
import { useLab } from "../context/LabContext.jsx";
import { api } from "../lib/api.js";
import { fmtClock } from "../lib/workflow.js";
import { Card, ErrorBox, Notice, ProgressBar } from "./ui.jsx";

export function RecordingUpload({ onUploaded, progress, setProgress }) {
  const { refreshVideos, config, offline } = useLab();
  const [authorised, setAuthorised] = useState(false);
  const [error, setError] = useState(null);
  const input = useRef();
  const limit = config?.max_match_mb;

  async function upload(file) {
    if (!file || !authorised) return;
    if (file.size > limit * 2 ** 20) { setError(`Choose a file up to ${limit} MB or change the local match limit.`); return; }
    setProgress(0);
    setError(null);
    try {
      const saved = await api.upload(file, authorised, setProgress, true);
      await refreshVideos();
      onUploaded(saved.id);
      setAuthorised(false);
    } catch (e) { setError(e); }
    finally { setProgress(null); }
  }

  return <div className="space-y-3 rounded-xl border border-dashed border-slate-300 p-4 dark:border-slate-600">
    <label className="flex items-start gap-2 text-sm">
      <input type="checkbox" className="mt-1" checked={authorised} onChange={(e) => setAuthorised(e.target.checked)}/>
      I am allowed to process this recording locally.
    </label>
    <div className="flex flex-wrap items-center gap-3">
      <button className="btn" disabled={!authorised || !limit || offline} onClick={() => input.current.click()}><UploadCloud size={16}/>Upload match</button>
      <input type="file" ref={input} hidden accept="video/*,.avi,.mkv" onChange={(e) => { upload(e.target.files[0]); e.target.value = ""; }}/>
      <p className="hint">Up to {limit ?? "…"} MB · stays on this computer</p>
    </div>
    {progress != null && <><ProgressBar fraction={progress}/><p className="hint" role="status">{progress === 1 ? "Checking file…" : `Uploading ${Math.floor(100 * progress)}%`}</p></>}
    <ErrorBox error={error}/>
  </div>;
}

export default function MatchScanDraft({ initial, open }) {
  const { videos, refreshJobs, models, offline } = useLab();
  const [id, setId] = useState(initial?.id || "");
  const [title, setTitle] = useState("");
  const [pending, setPending] = useState(false);
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState(null);
  const video = videos.find((v) => v.id === id);
  const demo = video?.source_kind === "synthetic_demo";

  async function start() {
    setPending(true);
    setError(null);
    try {
      const job = await api.submitScan({ video_id: id, title: title.trim() });
      await refreshJobs();
      open(job.id);
    } catch (e) { setError(e); }
    finally { setPending(false); }
  }

  return <Card title="Scan a full match" subtitle="Select one broadcast recording. The scan includes both halves, stoppages and replays in that file.">
    <fieldset disabled={progress != null || pending} className="min-w-0 space-y-4">
      {!!videos.length && <label className="block">
        <span className="label">Video library</span>
        <select className="input" value={id} onChange={(e) => { setId(e.target.value); setError(null); }}>
          <option value="">Choose a recording…</option>
          {videos.map((v) => <option key={v.id} value={v.id}>{v.name} · {fmtClock(v.duration_s)} · {v.id.slice(0, 6)}</option>)}
        </select>
      </label>}
      <RecordingUpload onUploaded={setId} progress={progress} setProgress={setProgress}/>
      {video && <div className="space-y-2">
        <p className="text-sm font-semibold break-all">{video.name}</p>
        <p className="hint">{video.frames.toLocaleString()} frames · {video.width} × {video.height} · {video.fps.toFixed(2)} fps nominal</p>
        {demo ? <Notice tone="info">Generated demo. The scanner checks model outputs and withholds all candidates.</Notice>
          : video.duration_s < 9 && <Notice>A short clip may lack enough context for spotting. Use incident review to score a known play.</Notice>}
      </div>}
      <label className="block"><span className="label">Scan name (optional)</span>
        <input className="input" maxLength={80} value={title} onChange={(e) => setTitle(e.target.value)} placeholder="e.g. League match · first half"/>
      </label>
      <ErrorBox error={error}/>
      <button className="btn btn-primary" disabled={!video || !models?.foul?.available || offline} onClick={start}>
        <ScanLine size={16}/>{demo ? "Check scan pipeline" : "Scan full recording"}</button>
      <p className="hint">The local worker continues if you leave this page. You can cancel a scan from its history entry.</p>
    </fieldset>
  </Card>;
}
