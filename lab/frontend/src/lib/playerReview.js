export const WINDOW = 600;

export function assignment(log, track, frame) {
  return log?.active.find((item) => String(item.track_id) === track && item.start <= frame && frame <= item.end);
}

// Presentation times may be irregular. A frame lasts until the following timestamp.
export function frameAt(times, time) {
  let lo = 0, hi = times.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid] <= time + 0.00001) lo = mid + 1;
    else hi = mid;
  }
  return Math.max(0, lo - 1);
}

export function reviewLink(id, frame) {
  const query = new URLSearchParams({ track: id });
  if (Number.isInteger(frame)) query.set("frame", frame);
  return `/review?${query}`;
}

export function splitObservations(rows, metric) {
  const paths = [];
  let prev = null;
  rows.forEach((row, i) => {
    if (!Number.isFinite(row?.[metric])) {
      prev = null;
      return;
    }
    if (!prev || row.run !== prev.run || row.shot !== prev.shot) paths.push([]);
    paths.at(-1).push({ ...row, i });
    prev = row;
  });
  return paths;
}

export function gaps(rows) {
  const result = [];
  rows.forEach((row, i) => {
    const reason = row == null ? "absent" : row.reason || (row.speed == null ? "unavailable" : null);
    if (!reason) return;
    const last = result.at(-1);
    if (last && last.reason === reason && last.end === i - 1) last.end = i;
    else result.push({ start: i, end: i, reason });
  });
  return result;
}
