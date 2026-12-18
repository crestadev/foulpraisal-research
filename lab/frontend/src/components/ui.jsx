import { Link } from "react-router-dom";
import { AlertTriangle, CheckCircle2, ChevronRight, Circle, Info, Loader2, MinusCircle, XCircle } from "lucide-react";
import { fmtFraction } from "../lib/format.js";

export function PageHeader({ title, subtitle, actions }) {
  return (
    <div className={`${title ? "mb-6" : "mb-4"} flex flex-wrap items-end justify-between gap-3`}>
      <div>
        {title && <h1>{title}</h1>}
        {subtitle && <p className={`${title ? "mt-1 " : ""}max-w-3xl text-sm text-slate-500 dark:text-slate-400`}>{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Card({ title, subtitle, right, children, className = "" }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && (
        <header className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div>
            {title && <h2>{title}</h2>}
            {subtitle && <p className="mt-0.5 text-sm text-slate-500 dark:text-slate-400">{subtitle}</p>}
          </div>
          {right}
        </header>
      )}
      {children}
    </section>
  );
}

export function Chip({ tone = "slate", children, title }) {
  const tones = {
    slate: "bg-slate-100 text-slate-700 dark:bg-slate-700 dark:text-slate-200",
    green: "bg-green-100 text-green-800 dark:bg-green-900/40 dark:text-green-300",
    amber: "bg-amber-100 text-amber-800 dark:bg-amber-900/40 dark:text-amber-300",
    red: "bg-red-100 text-red-800 dark:bg-red-900/40 dark:text-red-300",
    blue: "bg-blue-100 text-blue-800 dark:bg-blue-900/40 dark:text-blue-300",
    violet: "bg-violet-100 text-violet-800 dark:bg-violet-900/40 dark:text-violet-300",
  };
  return <span title={title} className={`chip ${tones[tone]}`}>{children}</span>;
}

export const Notice = ({ children, tone = "note", icon = true }) => (
  <div className={tone === "info" ? "info" : "note"}>
    <div className="flex gap-2.5">
      {icon && (tone === "info" ? <Info size={16} className="mt-0.5 shrink-0" /> : <AlertTriangle size={16} className="mt-0.5 shrink-0" />)}
      <div className="min-w-0">{children}</div>
    </div>
  </div>
);

export function Empty({ icon: Icon, title, children, action }) {
  return (
    <div className="flex flex-col items-center gap-2 rounded-2xl border border-dashed border-slate-300 bg-white px-6 py-14 text-center dark:border-slate-600 dark:bg-slate-800">
      {Icon && <Icon size={30} className="text-slate-300 dark:text-slate-600" />}
      <p className="text-sm font-semibold text-slate-700 dark:text-slate-200">{title}</p>
      {children && <div className="max-w-md text-sm text-slate-500 dark:text-slate-400">{children}</div>}
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}

export const Spinner = ({ label }) => (
  <span className="inline-flex items-center gap-2 text-sm text-slate-500"><Loader2 size={14} className="animate-spin" />{label}</span>
);

export const ErrorBox = ({ error }) => error ? (
  <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-800 dark:bg-red-950/40 dark:text-red-200" role="alert">
    {String(error.message || error)}
  </div>
) : null;

export function ProgressBar({ fraction, tone = "blue" }) {
  const pct = Math.max(0, Math.min(1, fraction || 0)) * 100;
  return (
    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700" role="progressbar" aria-valuenow={Math.round(pct)} aria-valuemin={0} aria-valuemax={100}>
      <div className={`h-full rounded-full ${tone === "green" ? "bg-green-600" : "bg-blue-600"} transition-all`} style={{ width: `${pct}%` }} />
    </div>
  );
}

export function Stat({ icon: Icon, label, value, hint, tone = "blue" }) {
  const tones = { blue: "bg-blue-50 text-blue-600 dark:bg-blue-950/50 dark:text-blue-400", green: "bg-green-50 text-green-600 dark:bg-green-950/50 dark:text-green-400",
    amber: "bg-amber-50 text-amber-600 dark:bg-amber-950/50 dark:text-amber-400", violet: "bg-violet-50 text-violet-600 dark:bg-violet-950/50 dark:text-violet-400",
    slate: "bg-slate-100 text-slate-600 dark:bg-slate-700 dark:text-slate-300" };
  return (
    <div className="card flex min-w-0 items-center gap-3 !p-3">
      {Icon && <span className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${tones[tone]}`}><Icon size={18} /></span>}
      <div className="min-w-0">
        <p className="break-words text-xl font-bold tabular-nums leading-tight text-slate-900 dark:text-white">{value}</p>
        <p className="mt-0.5 break-words text-xs text-slate-500 dark:text-slate-400" title={hint}>{label}</p>
      </div>
    </div>
  );
}

export function CoverageBar({ fraction }) {
  if (fraction === null || fraction === undefined) return <span className="text-slate-400">—</span>;
  return (
    <div className="flex items-center gap-2" title={`Measured for ${fmtFraction(fraction)} of the clip`}>
      <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
        <div className="h-full bg-blue-600" style={{ width: `${Math.min(100, fraction * 100)}%` }} />
      </div>
      <span className="text-xs tabular-nums text-slate-500">{fmtFraction(fraction)}</span>
    </div>
  );
}

const STATUS = {
  pending: [Circle, "text-slate-300 dark:text-slate-600"], running: [Loader2, "text-blue-600 animate-spin"], done: [CheckCircle2, "text-green-600"],
  skipped: [MinusCircle, "text-slate-300 dark:text-slate-600"], failed: [XCircle, "text-red-600"], cancelled: [XCircle, "text-amber-600"],
};
export function StageIcon({ status }) {
  const [Icon, cls] = STATUS[status] || STATUS.pending;
  return <Icon size={18} className={`shrink-0 ${cls}`} />;
}

const JOB_WORDS = { succeeded: "Complete", running: "Running", queued: "Waiting", failed: "Failed", cancelled: "Cancelled" };
export function JobChip({ status }) {
  const tone = { succeeded: "green", running: "blue", queued: "slate", failed: "red", cancelled: "amber" }[status] || "slate";
  return <Chip tone={tone}>{JOB_WORDS[status] || status}</Chip>;
}

// Collapsed by default: settings and diagnostics most users never need.
export function Advanced({ title = "Advanced settings", hint, children, defaultOpen = false, className = "" }) {
  return (
    <details className={`group rounded-xl border border-slate-200 dark:border-slate-700 ${className}`} open={defaultOpen}>
      <summary className="flex items-center gap-2 px-4 py-3 text-sm font-semibold text-slate-600 hover:text-slate-900 dark:text-slate-300 dark:hover:text-white">
        <ChevronRight size={16} className="transition group-open:rotate-90" />{title}
        {hint && <span className="font-normal text-slate-400">{hint}</span>}
      </summary>
      <div className="border-t border-slate-200 px-4 py-4 dark:border-slate-700">{children}</div>
    </details>
  );
}

export function Tabs({ value, onChange, options, className = "" }) {
  return (
    <div className={`tabs ${className}`} role="tablist">
      {options.map(([key, label]) => (
        <button key={key} role="tab" aria-selected={value === key} className={`tab ${value === key ? "tab-on" : ""}`} onClick={() => onChange(key)}>{label}</button>
      ))}
    </div>
  );
}

export function Toggle({ checked, onChange, label, hint, disabled }) {
  return (
    <label className={`flex items-start gap-3 ${disabled ? "opacity-50" : "cursor-pointer"}`}>
      <span className="relative mt-0.5 inline-flex shrink-0">
        <input type="checkbox" className="peer sr-only" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
        <span className="h-5 w-9 rounded-full bg-slate-300 transition peer-checked:bg-blue-600 peer-focus-visible:ring-4 peer-focus-visible:ring-blue-200 dark:bg-slate-600" />
        <span className="absolute left-0.5 top-0.5 h-4 w-4 rounded-full bg-white shadow transition peer-checked:translate-x-4" />
      </span>
      <span className="min-w-0">
        <span className="block text-sm font-medium text-slate-800 dark:text-slate-100">{label}</span>
        {hint && <span className="hint block">{hint}</span>}
      </span>
    </label>
  );
}

// Says where the numbers on a page come from. Scripted demonstration data is always called out.
export function ProvenanceBanner({ provenance }) {
  if (!provenance) return null;
  if (provenance.detector?.kind === "scripted_synthetic") {
    return (
      <div className="mb-4 rounded-xl border border-violet-300 bg-violet-50 px-4 py-2.5 text-sm text-violet-900 dark:border-violet-800 dark:bg-violet-950/40 dark:text-violet-200" data-testid="provenance">
        <b>Synthetic demonstration.</b> Player positions come from the generated scene.
        {provenance.tracker === "scripted_synthetic" && " Track IDs also come from the scene. Tracking and appearance models were skipped."}
      </div>
    );
  }
  const jersey = provenance.jersey ? `${provenance.jersey.recipe.replaceAll("_", " ")}${provenance.jersey.fold ? ` (held-out match ${provenance.jersey.fold})` : ""}` : "not read";
  return (
    <p className="mb-4 text-xs text-slate-500 dark:text-slate-400" data-testid="provenance">
      Model output from your video · detector {provenance.detector?.name || "unknown"} · jersey numbers {jersey} · pitch {provenance.calibration === "calibrated" ? "calibrated" : "not calibrated"}
    </p>
  );
}

export function NeedAnalysis() {
  return (
    <Empty icon={Info} title="No analysed video selected" action={<Link className="btn btn-primary" to="/">Go to Overview and Analysis</Link>}>
      Upload a video and analyse it first. Every page reads the results of the analysis you select there.
    </Empty>
  );
}
