import { lazy, Suspense, useEffect, useState } from "react";
import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import { BarChart3, Crosshair, Flag, FlaskConical, LayoutDashboard, Map, Moon, Sun, ScanLine } from "lucide-react";
import { LabProvider, useLab } from "./context/LabContext.jsx";
import logo from "./assets/foulpraisal-logo.svg";
import Overview from "./pages/Overview.jsx";
import { analysisKind } from "./lib/format.js";
const Calibration = lazy(() => import("./pages/Calibration.jsx"));
const Analytics = lazy(() => import("./pages/Analytics.jsx"));
const Tactical = lazy(() => import("./pages/Tactical.jsx"));
const ResearchLab = lazy(() => import("./pages/ResearchLab.jsx"));
const PlayerReview = lazy(() => import("./pages/PlayerReview.jsx"));
const Fouls = lazy(() => import("./pages/Fouls.jsx"));

const NAV = [
  ["/", "Overview and Analysis", LayoutDashboard], ["/calibration", "Pitch Calibration", Crosshair], ["/analytics", "Match Analytics", BarChart3],
  ["/review", "Player review", ScanLine], ["/tactical", "Tactical Analysis", Map], ["/fouls", "Foul recognition", Flag], ["/research", "Research Lab", FlaskConical],
];

function Sidebar({ dark, setDark }) {
  const { health, offline, jobs, activeJobId, setActiveJobId, videos, busy } = useLab();
  const done = jobs.filter((j) => j.type === "analysis" && j.status === "succeeded" && !j.video_missing);
  const name = (j) => videos.find((v) => v.id === j.video_id)?.name || "video";
  return (
    <aside className="sticky top-0 flex h-screen w-16 shrink-0 flex-col overflow-y-auto border-r border-slate-800/70 bg-slate-900 text-slate-100 sm:w-20 lg:w-56 2xl:w-64">
      <div className="flex items-center gap-3 px-5 py-5">
        <img src={logo} alt="" className="h-9 w-9 shrink-0" />
        <div className="hidden leading-tight lg:block"><p className="text-base font-bold">Foulpraisal</p><p className="text-xs text-slate-400">Research Lab</p></div>
      </div>
      <nav className="flex-1 space-y-1 px-3" aria-label="Sections">
        {NAV.map(([to, label, Icon]) => (
          <NavLink key={to} to={to} end={to === "/"} title={label}
            aria-label={label} className={({ isActive }) => `flex items-center justify-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition lg:justify-start ${isActive ? "bg-blue-600 text-white shadow-lg shadow-blue-900/30" : "text-slate-300 hover:bg-slate-800 hover:text-white"}`}>
            <Icon size={18} className="shrink-0" /><span className="hidden lg:inline">{label}</span>
          </NavLink>
        ))}
      </nav>
      <div className="space-y-3 border-t border-slate-800 px-3 py-4 text-xs">
        {done.length > 1 && (
          <div className="hidden lg:block">
            <label className="mb-1 block text-slate-400" htmlFor="active-analysis">Analysis shown</label>
            <select id="active-analysis" className="w-full rounded-lg border border-slate-700 bg-slate-800 px-2 py-1.5 text-xs text-slate-100" value={activeJobId || ""} onChange={(e) => setActiveJobId(e.target.value || null)}>
              {!activeJobId && <option value="">Choose an analysis</option>}
              {done.map((j) => <option key={j.id} value={j.id}>{name(j).slice(0, 20)}{analysisKind(j) && ` · ${analysisKind(j)}`} · {(j.finished || "").slice(5, 16).replace("T", " ")}</option>)}
            </select>
          </div>
        )}
        <div className="flex items-center justify-center gap-2 lg:justify-between">
          <span className="hidden items-center gap-2 text-slate-300 lg:flex" title={health?.gpu?.name || ""}>
            <span className={`h-2 w-2 rounded-full ${offline ? "bg-red-500" : busy ? "animate-pulse bg-blue-400" : "bg-green-500"}`} />
            {offline ? "Service offline" : busy ? "Working" : !health ? "Connecting" : health.gpu?.available ? "GPU available" : "Ready · CPU only"}
          </span>
          <button className="rounded-lg p-2 text-slate-300 hover:bg-slate-800 hover:text-white" onClick={() => setDark(!dark)} aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}>
            {dark ? <Sun size={16} /> : <Moon size={16} />}
          </button>
        </div>
      </div>
    </aside>
  );
}

export default function App() {
  const [dark, setDark] = useState(() => localStorage.getItem("lab.theme") === "dark");
  useEffect(() => { document.documentElement.classList.toggle("dark", dark); localStorage.setItem("lab.theme", dark ? "dark" : "light"); }, [dark]);
  return (
    <LabProvider>
      <div className="flex min-h-screen">
        <Sidebar dark={dark} setDark={setDark} />
        <main className="min-w-0 flex-1 overflow-x-hidden">
          <div className="mx-auto w-full max-w-[1500px] px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
            <Suspense fallback={<p role="status">Loading section…</p>}>
            <Routes>
              <Route path="/" element={<Overview />} />
              <Route path="/calibration" element={<Calibration />} />
              <Route path="/analytics" element={<Analytics />} />
              <Route path="/review" element={<PlayerReview />} />
              <Route path="/fouls" element={<Fouls />} />
              <Route path="/tactical" element={<Tactical />} />
              <Route path="/research" element={<ResearchLab />} />
              <Route path="/research/:tab" element={<ResearchLab />} />
              <Route path="/inspector" element={<Navigate to="/research/inference" replace />} />
              <Route path="/experiments" element={<Navigate to="/research/models" replace />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
            </Suspense>
          </div>
        </main>
      </div>
    </LabProvider>
  );
}
