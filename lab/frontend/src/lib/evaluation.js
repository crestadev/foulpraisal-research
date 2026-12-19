// Template generation never attests to the provenance or completeness of a recording.
export function cohortTemplate(videos) {
  return {
    protocol: "full-match-001", cohort_id: "", split_audit_ref: "",
    authorised: false, match_disjoint_verified: false, blinded_complete_annotations: false,
    prior_match_ids: [], prior_video_sha256: [],
    matches: videos.map(({ id, sha256 }) => ({
      match_id: "", video_id: id, sha256, source_ref: "", permission_ref: "", annotation_ref: "",
      halves: [{ start_s: null, end_s: null }, { start_s: null, end_s: null }], events: null,
    })),
  };
}

export function availableRecordings(videos, jobs) {
  const hashes = new Map(videos.map((v) => [v.id, v.sha256]));
  const used = new Set();
  for (const job of jobs) {
    if (job.type === "foul_scan") used.add(hashes.get(job.video_id));
    if (job.type === "foul") job.config.views.forEach((v) => used.add(hashes.get(v.video_id)));
    if (job.type === "foul_evaluation") job.config.matches.forEach((m) => used.add(m.sha256));
  }
  return videos.filter((v) => {
    if (v.source_kind !== "user_upload" || !v.authorisation_acknowledged || v.frames < 10800 || !v.sha256 || used.has(v.sha256)) return false;
    used.add(v.sha256);
    return true;
  });
}

export function readCohort(text, videos) {
  let data;
  try { data = JSON.parse(text); } catch { throw new Error("Choose a valid JSON file."); }
  if (data?.protocol !== "full-match-001" || !Array.isArray(data.matches) || !data.matches.length || !data.cohort_id)
    throw new Error("Complete the full-match-001 template with a cohort ID and at least one match.");
  if (!data.split_audit_ref || data.authorised !== true || data.match_disjoint_verified !== true || data.blinded_complete_annotations !== true)
    throw new Error("Check the split audit, permissions and blind annotation records before registration.");
  for (const m of data.matches) {
    if (!m?.match_id || !m.source_ref || !m.annotation_ref || !m.permission_ref || !Array.isArray(m.events)
        || m.halves?.length !== 2 || !m.halves.every?.((h) => Number.isFinite(h?.start_s) && Number.isFinite(h?.end_s)))
      throw new Error("Complete the match IDs, evidence references, half times and event lists.");
    if (!videos.some((v) => v.id === m.video_id && v.sha256 === m.sha256))
      throw new Error("A recording is missing, previously submitted or different from the registered source.");
  }
  return data;
}
