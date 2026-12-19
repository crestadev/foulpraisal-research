import { useState } from "react";
import { api } from "../lib/api.js";
import { TEAM } from "../lib/format.js";
import { Advanced, ErrorBox } from "./ui.jsx";

export default function TrackCorrections({ job, id, frame, team, first, log, update, seek }) {
  const [start, setStart] = useState(first ?? frame);
  const [end, setEnd] = useState(frame);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  async function change(run) {
    setError(null);
    setBusy(true);
    try { update(await run()); } catch (e) { setError(e); } finally { setBusy(false); }
  }
  function submit(event) {
    event.preventDefault();
    const fields = Object.fromEntries(new FormData(event.currentTarget));
    change(() => api.correct(job, { ...fields, start, end, track_id: Number(id), team: Number(fields.team), version: log.version }));
  }
  return <Advanced title="Review identity and team" hint={`${log.active.length} active assignments`} className="card">
    <p className="hint mb-3">Assign a local player code to part of track {id}. Reuse it across separate sightings or use different codes to split a track.
      Changes appear in this review and the downloadable log. Original measurements and team totals stay unchanged.</p>
    <form onSubmit={submit} className="grid gap-3 sm:grid-cols-2">
      <label className="label">Player code<input name="identity" required className="input" placeholder="P12" maxLength={32} pattern="(\w|-)+" /></label>
      <label className="label">Reviewed team<select name="team" className="input" defaultValue={team}>
        {Object.entries(TEAM).map(([value, t]) => <option key={value} value={value}>{t.name}</option>)}
      </select></label>
      {[[start, setStart, "Start"], [end, setEnd, "End"]].map(([value, set, label]) => <div key={label}>
        <label className="label">{label} frame<input type="number" className="input" value={value} min={0} required onChange={(e) => set(Number(e.target.value))} /></label>
        <button type="button" className="text-xs text-blue-600 dark:text-blue-400" onClick={() => set(frame)}>Use current frame</button>
      </div>)}
      <label className="label sm:col-span-2">Reason<input name="reason" required maxLength={240} className="input" placeholder="What did you verify?" /></label>
      <button type="submit" className="btn btn-primary" disabled={busy || start > end}>Save assignment</button>
      <a className="btn" download={`review-${job}.json`} href={`/api/jobs/${job}/corrections`}>Download review log</a>
    </form>
    <ErrorBox error={error} />
    {log.active.map((a) => <div key={a.id} className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t pt-3 text-xs dark:border-slate-700">
      <button className="text-left" onClick={() => seek(String(a.track_id), a.start)}>Track {a.track_id} · F{a.start}–{a.end} · {a.identity} · {TEAM[a.team].name}
        <span className="block break-words text-slate-500">{a.reason}</span></button>
      <button className="btn btn-sm" disabled={busy} onClick={() => change(() => api.undoCorrection(job, a.id))}>Undo</button>
    </div>)}
  </Advanced>;
}
