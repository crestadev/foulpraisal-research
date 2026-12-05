import { useNavigate, useParams } from "react-router-dom";
import { useLab } from "../context/LabContext.jsx";
import { PageHeader, Tabs } from "../components/ui.jsx";
import Inspector from "./Inspector.jsx";
import Experiments from "./Experiments.jsx";
import Research from "./Research.jsx";

const TABS = [["inference", "Raw inference"], ["models", "Shirt-number models"], ["findings", "Findings and documents"]];

export default function ResearchLab() {
  const { tab } = useParams();
  const navigate = useNavigate();
  const { active } = useLab();
  const current = TABS.some(([k]) => k === tab) ? tab : active?.status === "succeeded" ? "inference" : "findings";
  return (
    <>
      <PageHeader title="Research Lab" subtitle="The records behind the results: what the models produced on every frame, how the shirt-number models compare, and the written research." />
      <Tabs value={current} onChange={(t) => navigate(`/research/${t}`)} options={TABS} className="mb-5" />
      {current === "inference" && <Inspector embedded />}
      {current === "models" && <Experiments embedded />}
      {current === "findings" && <Research embedded />}
    </>
  );
}
