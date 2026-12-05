import { TEAM } from "../lib/format.js";

// Pitch template in metres, drawn like the original calibration page's pitch canvas.
export function PitchSvg({ length = 105, width = 68, children, className = "", onClick, svgRef, markings = true }) {
  const line = { stroke: "rgba(255,255,255,0.75)", strokeWidth: 0.35, fill: "none" };
  const pa = (width - 40.32) / 2;
  const ga = (width - 18.32) / 2;
  return (
    <svg ref={svgRef} viewBox={`-1.5 -1.5 ${length + 3} ${width + 3}`} className={`w-full rounded-md ${className}`} style={{ background: "#166534" }} onClick={onClick} role="img" aria-label="Pitch">
      {markings && (
        <g>
          <rect x="0" y="0" width={length} height={width} {...line} />
          <line x1={length / 2} y1="0" x2={length / 2} y2={width} {...line} />
          <circle cx={length / 2} cy={width / 2} r="9.15" {...line} />
          <rect x="0" y={pa} width="16.5" height="40.32" {...line} />
          <rect x={length - 16.5} y={pa} width="16.5" height="40.32" {...line} />
          <rect x="0" y={ga} width="5.5" height="18.32" {...line} />
          <rect x={length - 5.5} y={ga} width="5.5" height="18.32" {...line} />
          {[11, length - 11, length / 2].map((x) => <circle key={x} cx={x} cy={width / 2} r="0.45" fill="rgba(255,255,255,0.8)" />)}
        </g>
      )}
      {children}
    </svg>
  );
}

export function TrajectoryMap({ trajectories, pitch, filter, tRange, atTime }) {
  const [length, width] = pitch || [105, 68];
  const entries = Object.entries(trajectories?.players || {}).filter(([id, tr]) => filter(id, tr));
  return (
    <PitchSvg length={length} width={width}>
      {entries.map(([id, tr]) => {
        const pts = tr.points.filter((p) => p.t >= tRange[0] && p.t <= tRange[1]);
        if (!pts.length) return null;
        const color = TEAM[tr.team]?.color || TEAM[0].color;
        const now = atTime === null ? pts[pts.length - 1] : pts.reduce((b, p) => (Math.abs(p.t - atTime) < Math.abs(b.t - atTime) ? p : b), pts[0]);
        const near = atTime === null || Math.abs(now.t - atTime) <= 0.5;
        return (
          <g key={id}>
            <polyline points={pts.map((p) => `${p.x},${p.y}`).join(" ")} fill="none" stroke={color} strokeWidth="0.45" strokeOpacity="0.8" strokeLinejoin="round" />
            {near && <circle cx={now.x} cy={now.y} r="1.1" fill={color} stroke="white" strokeWidth="0.25" />}
            {near && <text x={now.x + 1.5} y={now.y - 1.4} fontSize="2.2" fill="white" fontFamily="sans-serif">#{id}</text>}
          </g>
        );
      })}
    </PitchSvg>
  );
}

export function HeatmapPitch({ heat, color, pitch }) {
  const [length, width] = pitch || [105, 68];
  return (
    <PitchSvg length={length} width={width}>
      {heat && heat.grid.flatMap((row, r) => row.map((v, c) => (v > 0 ? (
        <rect key={`${r}-${c}`} x={c * heat.cell} y={r * heat.cell} width={heat.cell} height={heat.cell} fill={color} fillOpacity={0.12 + 0.78 * v} />
      ) : null)))}
    </PitchSvg>
  );
}
