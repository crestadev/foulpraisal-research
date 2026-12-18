import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api.js";
import { selectedAnalysis } from "../lib/workflow.js";

const Ctx = createContext(null);
export const useLab = () => useContext(Ctx);

const RUNNING = ["queued", "running"];

export function LabProvider({ children }) {
  const [health, setHealth] = useState(null);
  const [config, setConfig] = useState(null);
  const [models, setModels] = useState(null);
  const [videos, setVideos] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [activeJobId, setActiveJobIdState] = useState(() => localStorage.getItem("lab.activeJob"));
  const [activeVideoId, setActiveVideoId] = useState(() => localStorage.getItem("lab.activeVideo"));
  const [bundle, setBundle] = useState(null); // {report, manifest, freshness, provenance}
  const [bundleError, setBundleError] = useState(null);
  const [offline, setOffline] = useState(false);
  const [version, setVersion] = useState(0);

  const selectVideo = useCallback((id) => {
    setActiveVideoId(id);
    id ? localStorage.setItem("lab.activeVideo", id) : localStorage.removeItem("lab.activeVideo");
  }, []);
  const setActiveJobId = useCallback((id) => {
    const job = jobs.find((j) => j.id === id);
    if (job) selectVideo(job.video_id);
    setActiveJobIdState(id);
    id ? localStorage.setItem("lab.activeJob", id) : localStorage.removeItem("lab.activeJob");
  }, [jobs, selectVideo]);

  const refreshJobs = useCallback(async () => {
    try {
      setJobs(await api.jobs());
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);
  const refreshVideos = useCallback(async () => {
    try { setVideos(await api.videos()); } catch { setOffline(true); }
  }, []);
  const refreshModels = useCallback(async () => {
    try { setModels(await api.models()); } catch { /* shown as unavailable */ }
  }, []);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setOffline(true));
    api.config().then(setConfig).catch(() => {});
    refreshModels();
    refreshVideos();
    refreshJobs();
  }, [refreshJobs, refreshVideos, refreshModels]);

  const busy = jobs.some((j) => RUNNING.includes(j.status));
  const busyRef = useRef(busy);
  busyRef.current = busy;
  useEffect(() => {
    const timer = setInterval(refreshJobs, busy ? 1200 : 8000);
    return () => clearInterval(timer);
  }, [busy, refreshJobs]);

  const reloadReport = useCallback(() => setVersion((v) => v + 1), []);
  const active = selectedAnalysis(jobs, activeVideoId, activeJobId);
  const activeSucceeded = active?.status === "succeeded" && active.type === "analysis";
  const succeededCount = jobs.filter((j) => j.status === "succeeded").length;

  // An unanalysed video must not inherit the previous video's results.
  useEffect(() => {
    if (!jobs.length) return;
    if ((active?.id ?? null) !== activeJobId || (active && !activeVideoId)) setActiveJobId(active?.id ?? null);
  }, [jobs, active, activeJobId, activeVideoId, setActiveJobId]);

  useEffect(() => {
    if (!activeJobId || !activeSucceeded || active?.id !== activeJobId) {
      setBundle(null);
      setBundleError(null);
      return;
    }
    let cancelled = false;
    api.report(activeJobId)
      .then((b) => { if (!cancelled) { setBundle({ ...b, jobId: activeJobId }); setBundleError(null); } })
      .catch((e) => { if (!cancelled) { setBundle(null); setBundleError(e.message); } });
    return () => { cancelled = true; };
  }, [activeJobId, active?.id, activeSucceeded, version, succeededCount]);

  // Results are exposed only while they belong to the analysis that is selected now.
  const current = active && bundle?.jobId === active.id ? bundle : null;
  const value = useMemo(() => ({
    health, config, models, videos, jobs, active, activeJobId: active?.id ?? null, setActiveJobId, activeVideoId, selectVideo, bundle: current, bundleError, offline, busy,
    report: current?.report || null, freshness: current?.freshness || null, provenance: current?.provenance || null, manifest: current?.manifest || null,
    refreshJobs, refreshVideos, refreshModels, reloadReport,
  }), [health, config, models, videos, jobs, active, activeJobId, setActiveJobId, activeVideoId, selectVideo, current, bundleError, offline, busy,
    refreshJobs, refreshVideos, refreshModels, reloadReport]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
