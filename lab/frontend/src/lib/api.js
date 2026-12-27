export class ApiError extends Error {
  constructor(status, detail) {
    super(typeof detail === "string" ? detail : detail?.message || JSON.stringify(detail));
    this.status = status;
    this.detail = detail;
  }
}

async function request(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = Array.isArray(body.detail) ? body.detail.map((d) => `${d.loc?.slice(1).join(".")}: ${d.msg}`).join("; ") : body.detail ?? detail;
    } catch { /* body was not JSON */ }
    throw new ApiError(res.status, detail);
  }
  return res.json();
}

const json = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });
const q = (params) => {
  const s = new URLSearchParams(Object.entries(params || {}).filter(([, v]) => v !== undefined && v !== null && v !== ""));
  return s.toString() ? `?${s}` : "";
};

export const api = {
  health: () => request("/api/health"),
  config: () => request("/api/config"),
  models: (verify = false) => request(`/api/models${q({ verify: verify || undefined })}`),
  videos: () => request("/api/videos"),
  deleteVideo: (id) => request(`/api/videos/${id}`, { method: "DELETE" }),
  demo: (body = {}) => request("/api/demo/synthetic", json("POST", body)),
  upload(file, authorised, onProgress, match = false) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open(match ? "PUT" : "POST", match ? "/api/videos/match" : "/api/videos");
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
      xhr.onload = () => {
        let body = {};
        try { body = JSON.parse(xhr.responseText); } catch { /* ignore */ }
        xhr.status >= 200 && xhr.status < 300 ? resolve(body) : reject(new ApiError(xhr.status, body.detail ?? xhr.statusText));
      };
      xhr.onerror = () => reject(new ApiError(0, "The local service could not be reached"));
      if (match) {
        xhr.setRequestHeader("X-Video-Name", encodeURIComponent(file.name));
        xhr.setRequestHeader("X-Authorised", authorised ? "true" : "false");
        xhr.send(file);
        return;
      }
      const form = new FormData();
      form.append("file", file);
      form.append("authorised", authorised ? "true" : "false");
      xhr.send(form);
    });
  },
  createJob: (body) => request("/api/jobs", json("POST", body)),
  submitIncident: (body) => request("/api/incidents", json("POST", body)),
  submitScan: (body) => request("/api/scans", json("POST", body)),
  submitEvaluation: (cohort) => request("/api/evaluations", json("POST", cohort)),
  evaluation: (id, signal) => request(`/api/evaluations/${id}`, { signal }),
  scan: (id, signal) => request(`/api/scans/${id}`, { signal }),
  incident: (id, signal) => request(`/api/incidents/${id}`, { signal }),
  jobs: () => request("/api/jobs"),
  job: (id) => request(`/api/jobs/${id}`),
  cancel: (id) => request(`/api/jobs/${id}/cancel`, json("POST")),
  retry: (id) => request(`/api/jobs/${id}/retry`, json("POST")),
  report: (id) => request(`/api/jobs/${id}/report`),
  corrections: (id) => request(`/api/jobs/${id}/corrections`),
  correct: (id, body) => request(`/api/jobs/${id}/corrections`, json("POST", body)),
  undoCorrection: (id, event) => request(`/api/jobs/${id}/corrections/${event}/undo`, json("POST")),
  review: (id, start, revision, signal) => request(`/api/jobs/${id}/review${q({ start, revision })}`, { signal }),
  rawFrames: (id, offset, limit) => request(`/api/jobs/${id}/raw/frames${q({ offset, limit })}`),
  rawMovement: (id, offset, limit, trackId) => request(`/api/jobs/${id}/raw/movement${q({ offset, limit, track_id: trackId })}`),
  jersey: (id) => request(`/api/jobs/${id}/jersey`),
  calibration: (id) => request(`/api/jobs/${id}/calibration`),
  videoCalibration: (id) => request(`/api/videos/${id}/calibration`),
  previewVideoCalibration: (id, body) => request(`/api/videos/${id}/calibration/preview`, json("POST", body)),
  saveVideoCalibration: (id, body) => request(`/api/videos/${id}/calibration`, json("PUT", body)),
  deleteVideoCalibration: (id) => request(`/api/videos/${id}/calibration`, { method: "DELETE" }),
  previewCalibration: (body) => request("/api/calibration/preview", json("POST", body)),
  previewShotCalibration: (id, segment, body) => request(`/api/jobs/${id}/calibration/${segment}/preview`, json("POST", body)),
  saveCalibration: (id, segment, body) => request(`/api/jobs/${id}/calibration/${segment}`, json("PUT", body)),
  deleteCalibration: (id, segment) => request(`/api/jobs/${id}/calibration/${segment}`, { method: "DELETE" }),
  reanalyse: (id) => request(`/api/jobs/${id}/reanalyse`, json("POST")),
  refineGeometry: (id) => request(`/api/jobs/${id}/refine-geometry`, json("POST")),
  correctPan: (id) => request(`/api/jobs/${id}/correct-pan`, json("POST")),
  refineTouchline: (id) => request(`/api/jobs/${id}/refine-touchline`, json("POST")),
  annotate: (id, layers) => request(`/api/jobs/${id}/annotate`, json("POST", { layers })),
  experiment: (id, body) => request(`/api/jobs/${id}/experiments`, json("POST", body)),
  experimentResult: (id) => request(`/api/experiments/${id}`),
  artifacts: (id) => request(`/api/jobs/${id}/artifacts`),
  researchDocuments: () => request("/api/research/documents"),
  researchDocument: (id) => request(`/api/research/document${q({ id })}`),
  researchFigures: () => request("/api/research/figures"),
  researchBenchmarks: () => request("/api/research/benchmarks"),
  urls: {
    evaluation: (id) => `/api/evaluations/${id}?download=true`,
    evaluationExport: (id, table) => `/api/evaluations/${id}/export/${table}`,
    scan: (id) => `/api/scans/${id}?download=true`,
    scanExport: (id, table) => `/api/scans/${id}/export/${table}`,
    scanPreview: (id, index) => `/api/scans/${id}/windows/${index}/preview`,
    incident: (id) => `/api/incidents/${id}?download=true`,
    samples: (id, index) => `/api/incidents/${id}/samples/${index}`,
    videoFile: (id) => `/api/videos/${id}/file`,
    videoFrame: (id, index) => `/api/videos/${id}/frame?index=${index}`,
    jobFrame: (id, params) => `/api/jobs/${id}/frame${q(params)}`,
    annotated: (id, version) => `/api/jobs/${id}/annotated${q({ v: version })}`,
    artifact: (id, name) => `/api/jobs/${id}/artifacts/${encodeURIComponent(name)}`,
    figure: (id) => `/api/research/figure${q({ id })}`,
  },
};
