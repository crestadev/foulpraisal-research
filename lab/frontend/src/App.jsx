import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { BarChart3, BookOpen, Crosshair, FlaskConical, LayoutDashboard, Map, Moon, ScanSearch, Sun } from "lucide-react";
import { LabProvider, useLab } from "./context/LabContext.jsx";
import logo from "./assets/foulpraisal-logo.svg";
import Workspace from "./pages/Workspace.jsx";
import Calibration from "./pages/Calibration.jsx";
import Analytics from "./pages/Analytics.jsx";
import Tactical from "./pages/Tactical.jsx";
import Inspector from "./pages/Inspector.jsx";
import Experiments from "./pages/Experiments.jsx";
import Research from "./pages/Research.jsx";
import { Chip } from "./components/ui.jsx";

const NAV = [
  ["/", "Workspace", LayoutDashboard], ["/calibration", "Pitch calibration", Crosshair], ["/analytics", "Player & team analytics", BarChart3], ["/tactical", "Tactical intelligence", Map],
  ["/inspector", "Raw inference", ScanSearch], ["/experiments", "Experiment laboratory", FlaskConical], ["/research", "Research findings", BookOpen],
];

function Sidebar({ dark, setDark }) {
  const { health, offline, jobs, activeJobId, setActiveJobId, videos } = useLab();
  const done = jobs.filter((j) => j.type === "analysis" && j.status === "succeeded");
  const running = jobs.filter((j) => ["queued", "running"].includes(j.status)).length;
  return (
    <aside className="flex w-64 shrink-0 flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-ink-900">
      <div className="flex items-center gap-2 px-5 py-5">
        <img src={logo} alt="" className="h-8 w-8" />
        <div className="leading-tight"><p className="text-sm font-semibold">Foulpraisal</p><p className="text-xs text-slate-500">Research Lab</p></div>
      </div>
      <nav className="flex-1 space-y-0.5 px-3" aria-label="Sections">
        {NAV.map(([to, label, Icon]) => (
          <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) => `flex items-center gap-2.5 rounded-md px-3 py-2 text-sm ${isActive ? "bg-sky-50 font-medium text-sky-800 dark:bg-sky-950/50 dark:text-sky-300" : "text-slate-600 hover:bg-slate-50 dark:text-slate-300 dark:hover:bg-slate-800"}`}>
            <Icon size={16} />{label}
          </NavLink>
        ))}
      </nav>
      <div className="space-y-3 border-t border-slate-200 px-4 py-4 text-xs dark:border-slate-800">
        <div>
          <label className="label" htmlFor="active-analysis">Selected analysis</label>
          <select id="active-analysis" className="input !py-1 text-xs" value={activeJobId || ""} onChange={(e) => setActiveJobId(e.target.value || null)}>
            <option value="">None</option>
            {done.map((j) => <option key={j.id} value={j.id}>{(videos.find((v) => v.id === j.video_id)?.name || j.video_id).slice(0, 24)} · {j.id.slice(0, 6)}</option>)}
          </select>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <Chip tone={offline ? "red" : "green"}>{offline ? "service offline" : "service online"}</Chip>
          {health?.gpu && <Chip tone={health.gpu.available ? "blue" : "amber"} title={health.gpu.name || "no GPU"}>{health.gpu.available ? "GPU" : "CPU only"}</Chip>}
          {running > 0 && <Chip tone="blue">{running} job{running > 1 ? "s" : ""}</Chip>}
        </div>
        <button className="btn w-full justify-center" onClick={() => setDark(!dark)}>{dark ? <Sun size={14} /> : <Moon size={14} />}{dark ? "Light" : "Dark"} theme</button>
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
        <main className="min-w-0 flex-1 overflow-x-hidden px-8 py-6">
          <div className="mx-auto max-w-[1500px]">
            <Routes>
              <Route path="/" element={<Workspace />} />
              <Route path="/calibration" element={<Calibration />} />
              <Route path="/analytics" element={<Analytics />} />
              <Route path="/tactical" element={<Tactical />} />
              <Route path="/inspector" element={<Inspector />} />
              <Route path="/experiments" element={<Experiments />} />
              <Route path="/research" element={<Research />} />
              <Route path="*" element={<Workspace />} />
            </Routes>
          </div>
        </main>
      </div>
    </LabProvider>
  );
}
