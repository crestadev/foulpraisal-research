import { useId } from "react";
import { Link } from "react-router-dom";
import { reviewLink } from "../lib/playerReview.js";
import { TEAM } from "../lib/format.js";
import { splitRuns } from "../lib/adapters.js";

// Pitch seen from above, in metres. `under` is drawn below the white markings (heatmaps), children above them (players, markers).
export function PitchSvg({ length = 105, width = 68, children, under, className = "", onClick, svgRef, markings = true }) {
  const line = { stroke: "rgba(255,255,255,0.8)", strokeWidth: 0.3, fill: "none" };
  const pa = (width - 40.32) / 2;
  const ga = (width - 18.32) / 2;
  const mid = width / 2;
  const bands = 14;
  const arc = Math.sqrt(9.15 ** 2 - 5.5 ** 2);
  const full = pa > 0 && length > 33;
  return (
    <svg ref={svgRef} viewBox={`-1.5 -1.5 ${length + 3} ${width + 3}`} className={`block w-full rounded-xl ${className}`} style={{ background: "#15803d" }} onClick={onClick} role="img" aria-label="Pitch seen from above">
      {Array.from({ length: bands }, (_, i) => (i % 2 ? null : <rect key={i} x={(i * length) / bands} y="0" width={length / bands} height={width} fill="rgba(255,255,255,0.045)" />))}
      {under}
      {markings && (
        <g pointerEvents="none">
          <rect x="0" y="0" width={length} height={width} {...line} />
          <line x1={length / 2} y1="0" x2={length / 2} y2={width} {...line} />
          {Math.min(length, width) > 18.3 && <circle cx={length / 2} cy={mid} r="9.15" {...line} />}
          <circle cx={length / 2} cy={mid} r="0.4" fill="rgba(255,255,255,0.8)" />
          {full && [[0, 1], [length, -1]].map(([x0, d]) => (
            <g key={x0}>
              <rect x={Math.min(x0, x0 + d * 16.5)} y={pa} width="16.5" height="40.32" {...line} />
              <rect x={Math.min(x0, x0 + d * 5.5)} y={ga} width="5.5" height="18.32" {...line} />
              <circle cx={x0 + d * 11} cy={mid} r="0.4" fill="rgba(255,255,255,0.8)" />
              <path d={`M${x0 + d * 16.5},${mid - arc} A9.15,9.15 0 0 ${d > 0 ? 1 : 0} ${x0 + d * 16.5},${mid + arc}`} {...line} />
              <line x1={x0} y1={mid - 3.66} x2={x0} y2={mid + 3.66} stroke="white" strokeWidth="0.7" />
            </g>
          ))}
        </g>
      )}
      {children}
    </svg>
  );
}

export function TrajectoryMap({ trajectories, pitch, filter, tRange, atTime, trail = null, labels = {} }) {
  const [length, width] = pitch || [105, 68];
  const entries = Object.entries(trajectories?.players || {}).filter(([id, tr]) => filter(id, tr));
  const end = atTime ?? tRange[1];
  const from = trail === null ? tRange[0] : Math.max(tRange[0], end - trail);
  const dense = entries.length > 12;
  return (
    <PitchSvg length={length} width={width}>
      {entries.map(([id, tr]) => {
        const pts = tr.points.filter((p) => p.t >= from && p.t <= end);
        if (!pts.length) return null;
        const color = TEAM[tr.team]?.color || TEAM[0].color;
        const now = pts[pts.length - 1];
        const present = end - now.t <= 0.5;
        return (
          <g key={id}>
            {splitRuns(pts).map((run, i) => run.length > 1 && (
              <polyline key={i} points={run.map((p) => `${p.x},${p.y}`).join(" ")} fill="none" stroke={color} strokeWidth="0.5" strokeOpacity={dense ? 0.55 : 0.85} strokeLinejoin="round" strokeLinecap="round" />))}
            {present && <Link to={reviewLink(id, now.frame)} aria-label={`Review track ${id} at frame ${now.frame}`}>
              <circle cx={now.x} cy={now.y} r="1.5" fill={color} stroke="white" strokeWidth="0.3" />
              <text x={now.x} y={now.y - 2.1} fontSize="2.3" textAnchor="middle" fill="white" fontWeight="600" fontFamily="sans-serif" stroke="rgba(0,0,0,0.5)" strokeWidth="0.5" paintOrder="stroke">{labels[id] ?? id}</text>
            </Link>}
          </g>
        );
      })}
    </PitchSvg>
  );
}

export function HeatmapPitch({ heat, color, pitch }) {
  const [length, width] = pitch || [105, 68];
  const id = useId().replaceAll(":", "");
  return (
    <PitchSvg length={length} width={width} under={heat && (
      <g>
        <defs>
          <filter id={`blur${id}`} x="-5%" y="-5%" width="110%" height="110%"><feGaussianBlur stdDeviation={heat.cell * 0.7} /></filter>
          <clipPath id={`clip${id}`}><rect x="0" y="0" width={length} height={width} /></clipPath>
        </defs>
        <g clipPath={`url(#clip${id})`}>
          <g filter={`url(#blur${id})`}>
            {heat.grid.flatMap((row, r) => row.map((v, c) => (v > 0 ? <rect key={`${r}-${c}`} x={c * heat.cell} y={r * heat.cell} width={heat.cell} height={heat.cell} fill={color} fillOpacity={Math.min(0.95, 0.25 + 0.75 * v)} /> : null)))}
          </g>
        </g>
      </g>
    )} />
  );
}
