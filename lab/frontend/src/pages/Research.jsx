import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/api.js";
import { Card, Chip, Empty, ErrorBox, Notice, PageHeader, Spinner } from "../components/ui.jsx";
import { Markdown } from "../lib/markdown.jsx";
import { useLab } from "../context/LabContext.jsx";

const TABS = [["overview", "Overview"], ["figures", "Figures"], ["experiments", "Experiments"], ["manuscript", "Manuscript"], ["limitations", "Limitations"]];

function DocViewer({ docs, filter, initial }) {
  const list = docs.filter(filter);
  const [id, setId] = useState(initial || list[0]?.id);
  const [text, setText] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { if (list.length && !list.some((d) => d.id === id)) setId(initial || list[0].id); }, [list.length]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (!id) return; setText(null); api.researchDocument(id).then((d) => setText(d.text)).catch(setError); }, [id]);
  if (!list.length) return <Empty title="No documents found" />;
  return (
    <div className="grid gap-4 lg:grid-cols-[260px_minmax(0,1fr)]">
      <Card className="!p-3 h-fit min-w-0 overflow-hidden">
        <ul className="space-y-0.5 text-sm">
          {list.map((d) => (
            <li key={d.id}><button onClick={() => setId(d.id)} className={`block w-full min-w-0 rounded px-2 py-1.5 text-left ${id === d.id ? "bg-sky-50 font-medium dark:bg-sky-950/40" : "hover:bg-slate-50 dark:hover:bg-slate-800"}`}>
              <span className="block truncate">{d.title}</span><span className="block truncate font-mono text-[10px] text-slate-400">{d.id}</span></button></li>
          ))}
        </ul>
      </Card>
      <Card className="min-w-0"><ErrorBox error={error} />{text === null ? <Spinner label="Loading" /> : <Markdown text={text} />}</Card>
    </div>
  );
}

function Figures() {
  const [figs, setFigs] = useState(null);
  const [open, setOpen] = useState(null);
  useEffect(() => { api.researchFigures().then(setFigs); }, []);
  if (!figs) return <Spinner label="Loading figures" />;
  return (
    <>
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {figs.map((f) => (
          <Card key={f.id} className="!p-3">
            <button className="block w-full" onClick={() => setOpen(f)}><img src={api.urls.figure(f.id)} alt={f.title} loading="lazy" className="w-full rounded border border-slate-200 bg-white object-contain dark:border-slate-700" /></button>
            <p className="mt-2 text-xs font-medium">{f.title}</p><p className="font-mono text-[10px] text-slate-400">{f.id}</p>
          </Card>
        ))}
      </div>
      {open && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-6" onClick={() => setOpen(null)} role="dialog" aria-label={open.title}>
          <img src={api.urls.figure(open.id)} alt={open.title} className="max-h-full max-w-full rounded bg-white" />
        </div>
      )}
    </>
  );
}

export default function Research() {
  const [tab, setTab] = useState("overview");
  const [docs, setDocs] = useState(null);
  const [error, setError] = useState(null);
  const { config } = useLab();
  useEffect(() => { api.researchDocuments().then(setDocs).catch(setError); }, []);
  const byKind = useMemo(() => ({
    overview: (d) => d.id === "README.md" || d.id === "ROADMAP.md" || (d.kind === "document" && d.id.startsWith("docs/")),
    experiments: (d) => d.kind === "protocol" || d.kind === "results",
    manuscript: (d) => d.kind === "manuscript",
    limitations: (d) => d.kind === "limitations",
  }), []);
  return (
    <>
      <PageHeader title="Research findings" subtitle="The repository's research records, shown as written and read-only: figures, experiment protocols and results, methodology and the preliminary manuscript." />
      <ErrorBox error={error} />
      <div className="mb-4 flex flex-wrap gap-1.5 border-b border-slate-200 pb-3 dark:border-slate-700">
        {TABS.map(([k, l]) => <button key={k} className={`btn ${tab === k ? "!border-sky-600 !bg-sky-50 dark:!bg-sky-950/40" : ""}`} onClick={() => setTab(k)}>{l}</button>)}
      </div>
      {tab === "limitations" && <div className="mb-4"><Notice>{config?.notice}</Notice></div>}
      {tab === "manuscript" && <div className="mb-4"><Notice tone="info">A preliminary working draft. It has not been peer reviewed.</Notice></div>}
      {tab === "figures" ? <Figures /> : !docs ? <Spinner label="Loading" /> : (
        <DocViewer key={tab} docs={docs} filter={byKind[tab]} initial={tab === "overview" ? "README.md" : tab === "limitations" ? "lab/LIMITATIONS.md" : undefined} />
      )}
      <p className="mt-6 text-xs text-slate-500"><Chip>read-only</Chip> No view on this page can modify the research records.</p>
    </>
  );
}
