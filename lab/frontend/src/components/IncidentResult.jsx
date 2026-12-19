import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { api } from "../lib/api.js";
import { displayScore } from "../lib/incidents.js";
import { Card, Chip, ErrorBox, Notice, Spinner } from "./ui.jsx";

function Score({ label, score, threshold, primary }) {
  return <div className="flex items-center gap-3">
    <span className={`w-20 shrink-0 text-sm ${primary ? "font-bold" : ""}`}>{label}</span>
    <div className={`relative flex-1 rounded-full bg-slate-100 dark:bg-slate-700 ${primary ? "h-4" : "h-2"}`}>
      <div className={`h-full rounded-full ${primary ? "bg-blue-600" : "bg-blue-400"}`} style={{ width: `${100 * score}%` }}/>
      <div className="absolute -bottom-1 -top-1 w-px bg-slate-700 dark:bg-white" style={{ left: `${100 * threshold}%` }}/>
    </div>
    <span className={`w-16 text-right tabular-nums ${primary ? "text-lg font-bold" : "text-sm"}`}>{displayScore(score)}</span>
  </div>;
}

export default function IncidentResult({ id, videos }) {
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    api.incident(id, controller.signal).then(setResult).catch((e) => { if (!controller.signal.aborted) setError(e); });
    return () => controller.abort();
  }, [id]);
  if (error) return <ErrorBox error={error}/>;
  if (!result || result.incident_id !== id) return <Spinner label="Loading incident…"/>;
  const { heads, views, threshold, foul_score, synthetic, label, foul_votes, provenance } = result;
  const view = views[selected];
  const name = videos.find((v) => v.id === view.video_id)?.name;
  return <>
    <Card title={<span className="break-all">{result.title || "Incident review"}</span>} subtitle={`${views.length} camera view${views.length === 1 ? "" : "s"} · ${result.elapsed_s.toFixed(2)} s processing · ${provenance.backbone_device.toUpperCase()}`}
      right={<a className="btn btn-sm" href={api.urls.incident(id)} download><Download size={14}/>Download JSON</a>}>
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <span className="text-2xl font-bold">{synthetic ? "Pipeline check" : label === "foul" ? "Foul" : "No foul"}</span>
        {synthetic ? <Chip tone="violet">Synthetic · no decision</Chip> : <>
          <Chip tone="blue">Model suggestion</Chip>
          <Chip tone={foul_votes > 0 && foul_votes < 4 ? "amber" : "slate"}>{foul_votes} of 4 heads favour foul</Chip>
        </>}
      </div>
      <Notice tone={synthetic ? "info" : "note"}>{result.notice} {!synthetic && views.length === 1 && "Single-view performance was not measured in the validation replay."}</Notice>
      <div className="my-5 space-y-3">
        <h3>{synthetic ? "Diagnostic outputs" : "Foul scores"}</h3>
        <Score label="Mean" score={foul_score} threshold={threshold} primary/>
        {heads.map((head) => <Score key={head.seed} label={`Seed ${head.seed}`} score={head.score} threshold={threshold}/>)}
      </div>
      <p className="hint">The vertical line marks {threshold.toFixed(2)}. V7c uses the mean of all four scores before rounding. A mean at or above the line favours foul.</p>
    </Card>
    <Card title="Sampled frames" subtitle="The 16 resized frames used for this view, in reading order.">
      {views.length > 1 && <div className="mb-3 flex flex-wrap gap-2">
        {views.map((v, i) => <button key={v.video_id} aria-pressed={selected === i} className={`btn btn-sm ${selected === i ? "btn-on" : ""}`}
          onClick={() => setSelected(i)}>View {i + 1}</button>)}
      </div>}
      <p className="mb-2 break-all text-sm font-medium">{name || view.video_id} · F{view.start}–{view.end}</p>
      <img key={selected} src={api.urls.samples(id, selected)} alt={`Sampled frames for view ${selected + 1}`} className="w-full rounded-xl"/>
      <p className="hint mt-2">Source frames {view.samples.join(", ")}</p>
    </Card>
  </>;
}
