import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api.js";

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

  const setActiveJobId = useCallback((id) => {
    setActiveJobIdState(id);
    id ? localStorage.setItem("lab.activeJob", id) : localStorage.removeItem("lab.activeJob");
  }, []);
  const selectVideo = useCallback((id) => {
    setActiveVideoId(id);
    id ? localStorage.setItem("lab.activeVideo", id) : localStorage.removeItem("lab.activeVideo");
  }, []);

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
  const active = jobs.find((j) => j.id === activeJobId) || null;
  const activeSucceeded = active?.status === "succeeded" && active.type === "analysis";
  const succeededCount = jobs.filter((j) => j.status === "succeeded").length;

  // The analysis shown must exist and still have its video. Otherwise fall back to the newest finished analysis.
  useEffect(() => {
    if (!jobs.length) return;
    const usable = (j) => j.type === "analysis" && j.status === "succeeded" && !j.video_missing;
    const current = jobs.find((j) => j.id === activeJobId);
    if (current && usable(current)) return;
    const fallback = jobs.find((j) => usable(j) && j.video_id === activeVideoId) || jobs.find(usable);
    if ((fallback?.id || null) !== activeJobId) setActiveJobId(fallback?.id || null);
  }, [jobs, activeJobId, activeVideoId, setActiveJobId]);

  useEffect(() => {
    if (!activeJobId || !activeSucceeded) {
      setBundle(null);
      setBundleError(null);
      return;
    }
    let cancelled = false;
    api.report(activeJobId)
      .then((b) => { if (!cancelled) { setBundle({ ...b, jobId: activeJobId }); setBundleError(null); } })
      .catch((e) => { if (!cancelled) { setBundle(null); setBundleError(e.message); } });
    return () => { cancelled = true; };
  }, [activeJobId, activeSucceeded, version, succeededCount]);

  // Results are exposed only while they belong to the analysis that is selected now.
  const current = bundle?.jobId === activeJobId ? bundle : null;
  const value = useMemo(() => ({
    health, config, models, videos, jobs, active, activeJobId, setActiveJobId, activeVideoId, selectVideo, bundle: current, bundleError, offline, busy,
    report: current?.report || null, freshness: current?.freshness || null, provenance: current?.provenance || null, manifest: current?.manifest || null,
    refreshJobs, refreshVideos, refreshModels, reloadReport,
  }), [health, config, models, videos, jobs, active, activeJobId, setActiveJobId, activeVideoId, selectVideo, current, bundleError, offline, busy,
    refreshJobs, refreshVideos, refreshModels, reloadReport]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
