import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { api } from "../lib/api.js";
import { fmtBytes } from "../lib/format.js";
import { Advanced, ErrorBox } from "./ui.jsx";

const keyFiles = {
  "players.csv": "Player totals",
  "tracks.csv": "Track boxes and positions",
  "movement_observations.csv": "Measured speed and distance",
  "trajectories.csv": "Pitch paths",
  "annotated.mp4": "Annotated video",
  "report.json": "Full report",
  "manifest.json": "Processing details",
  "checksums.json": "File checksums",
};

export default function Exports({ job, freshness }) {
  const [files, setFiles] = useState([]);
  const [error, setError] = useState(null);
  useEffect(() => {
    let live = true;
    setError(null);
    setFiles([]);
    api.artifacts(job).then((items) => { if (live) setFiles(items); }).catch((e) => { if (live) setError(e); });
    return () => { live = false; };
  }, [job, freshness]);
  const row = (f) => <li className="flex flex-wrap items-center justify-between gap-2 py-2 text-sm" key={f.name}>
    <div className="min-w-0 break-all">
      <span className="font-medium">{keyFiles[f.name] || f.name}</span>
      <p className="text-xs text-slate-500">{keyFiles[f.name] && f.name + " · "}{fmtBytes(f.size_bytes)}</p>
    </div>
    {f.stale ? <span className="text-xs text-amber-700 dark:text-amber-400">Out of date</span> :
      <a className="btn btn-sm" href={api.urls.artifact(job, f.name)} download={f.name} aria-label={`Download ${f.name}`}><Download size={14}/>Download</a>}
  </li>;
  return <Advanced title="Export analysis" hint={`${files.filter((f) => !f.stale).length} files ready`} className="bg-white dark:bg-slate-800">
    <ErrorBox error={error}/>
    <p className="hint">These local files contain original tracking results. Reviewer assignments are available separately in Player review.</p>
    {files.some((f) => f.stale) && <p className="mt-2 text-sm text-amber-700 dark:text-amber-400">Recalculate measurements or redraw the video to refresh outdated files.</p>}
    <ul className="divide-y dark:divide-slate-700">{files.filter((f) => keyFiles[f.name]).map(row)}</ul>
    <details className="mt-2"><summary className="cursor-pointer text-sm font-medium">Additional files and raw records</summary>
      <ul className="divide-y dark:divide-slate-700">{files.filter((f) => !keyFiles[f.name]).map(row)}</ul>
    </details>
  </Advanced>;
}
