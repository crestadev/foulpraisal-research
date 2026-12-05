import { AlertTriangle, CheckCircle2, Info, Loader2, XCircle, Circle, MinusCircle } from "lucide-react";
import { fmtFraction } from "../lib/format.js";

export function PageHeader({ title, subtitle, actions }) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1>{title}</h1>
        {subtitle && <p className="mt-1 max-w-3xl text-sm text-slate-500 dark:text-slate-400">{subtitle}</p>}
      </div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Card({ title, subtitle, right, children, className = "" }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && (
        <header className="mb-3 flex items-start justify-between gap-3">
          <div>
            {title && <h2>{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">{subtitle}</p>}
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
    slate: "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300",
    green: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/40 dark:text-emerald-300",
    amber: "bg-amber-100 text-amber-800 dark:bg-amber-900/40 dark:text-amber-300",
    red: "bg-red-100 text-red-800 dark:bg-red-900/40 dark:text-red-300",
    blue: "bg-sky-100 text-sky-800 dark:bg-sky-900/40 dark:text-sky-300",
    violet: "bg-violet-100 text-violet-800 dark:bg-violet-900/40 dark:text-violet-300",
  };
  return <span title={title} className={`chip ${tones[tone]}`}>{children}</span>;
}

export const Notice = ({ children, tone = "note", icon = true }) => (
  <div className={tone === "info" ? "info" : "note"}>
    <div className="flex gap-2">
      {icon && (tone === "info" ? <Info size={14} className="mt-0.5 shrink-0" /> : <AlertTriangle size={14} className="mt-0.5 shrink-0" />)}
      <div>{children}</div>
    </div>
  </div>
);

export function Empty({ title, children }) {
  return (
    <div className="rounded-lg border border-dashed border-slate-300 p-8 text-center dark:border-slate-700">
      <p className="text-sm font-medium text-slate-700 dark:text-slate-200">{title}</p>
      {children && <div className="mx-auto mt-1 max-w-xl text-xs text-slate-500 dark:text-slate-400">{children}</div>}
    </div>
  );
}

export const Spinner = ({ label }) => (
  <span className="inline-flex items-center gap-2 text-sm text-slate-500"><Loader2 size={14} className="animate-spin" />{label}</span>
);

export const ErrorBox = ({ error }) => error ? (
  <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800 dark:border-red-800 dark:bg-red-950/40 dark:text-red-200" role="alert">
    {String(error.message || error)}
  </div>
) : null;

export function ProgressBar({ fraction, tone = "sky" }) {
  const pct = Math.max(0, Math.min(1, fraction || 0)) * 100;
  return (
    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700" role="progressbar" aria-valuenow={Math.round(pct)} aria-valuemin={0} aria-valuemax={100}>
      <div className={`h-full rounded-full ${tone === "sky" ? "bg-sky-600" : "bg-emerald-600"} transition-all`} style={{ width: `${pct}%` }} />
    </div>
  );
}

export function Stat({ label, value, hint, tone }) {
  return (
    <div className="card !p-4">
      <p className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">{label}</p>
      <p className={`mt-1 text-2xl font-semibold tabular-nums ${tone === "warn" ? "text-amber-600 dark:text-amber-400" : "text-slate-900 dark:text-slate-50"}`}>{value}</p>
      {hint && <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{hint}</p>}
    </div>
  );
}

export function CoverageBar({ fraction }) {
  if (fraction === null || fraction === undefined) return <span className="text-slate-400">—</span>;
  return (
    <div className="flex items-center gap-2" title={`${fmtFraction(fraction)} of the clip has trusted observations`}>
      <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
        <div className="h-full bg-sky-600" style={{ width: `${Math.min(100, fraction * 100)}%` }} />
      </div>
      <span className="text-xs tabular-nums text-slate-500">{fmtFraction(fraction)}</span>
    </div>
  );
}

const STATUS = {
  pending: [Circle, "text-slate-400"], running: [Loader2, "text-sky-600 animate-spin"], done: [CheckCircle2, "text-emerald-600"],
  skipped: [MinusCircle, "text-slate-400"], failed: [XCircle, "text-red-600"], cancelled: [XCircle, "text-amber-600"],
};
export function StageIcon({ status }) {
  const [Icon, cls] = STATUS[status] || STATUS.pending;
  return <Icon size={16} className={cls} />;
}

export function JobChip({ status }) {
  const tone = { succeeded: "green", running: "blue", queued: "slate", failed: "red", cancelled: "amber" }[status] || "slate";
  return <Chip tone={tone}>{status}</Chip>;
}

// Names the real data source on every analytical view.
export function ProvenanceBanner({ provenance }) {
  if (!provenance) return null;
  const scripted = provenance.detector?.kind === "scripted_synthetic";
  return (
    <div className={`mb-4 rounded-md border px-3 py-2 text-xs ${scripted ? "border-violet-300 bg-violet-50 text-violet-900 dark:border-violet-800 dark:bg-violet-950/40 dark:text-violet-200"
      : "border-slate-200 bg-white text-slate-600 dark:border-slate-700 dark:bg-ink-900 dark:text-slate-300"}`} data-testid="provenance">
      <span className="font-semibold">{provenance.label}</span>
      <span className="mx-2 opacity-50">|</span>
      appearance: {provenance.appearance?.kind === "model" ? `${provenance.appearance.backbone} (model inference)` : provenance.appearance?.name}
      <span className="mx-2 opacity-50">|</span>
      jersey: {provenance.jersey ? `${provenance.jersey.recipe}${provenance.jersey.fold ? ` / fold ${provenance.jersey.fold}` : ""} (model inference)` : "not run"}
      <span className="mx-2 opacity-50">|</span>
      calibration: {provenance.calibration}
    </div>
  );
}

export function NeedAnalysis() {
  return (
    <Empty title="No completed analysis selected">
      Run an analysis in the Workspace (the synthetic demonstration needs no footage) and select it. Every view here reads that analysis&apos;s saved records.
    </Empty>
  );
}
