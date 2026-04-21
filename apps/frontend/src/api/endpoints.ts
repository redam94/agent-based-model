import { api } from "./client";
import type {
  CalibrationInfo,
  CalibrationSubmit,
  CalibrationSubmitResponse,
  CalibrationSummary,
  ConfigInfo,
  ConfigSummary,
  DatasetInfo,
  DatasetSummary,
  OptimizationInfo,
  OptimizationSubmit,
  OptimizationSubmitResponse,
  OptimizationSummary,
  RunInfo,
  RunSubmit,
  RunSubmitResponse,
  RunSummary,
  ScenarioInfo,
  ScenarioSubmit,
  ScenarioSummary,
  StudyInfo,
  StudySubmit,
  StudySummary,
} from "./types";

export const datasetsApi = {
  list: () => api.get<DatasetSummary[]>("/datasets"),
  get: (id: string) => api.get<DatasetInfo>(`/datasets/${id}`),
  upload: (files: File[], name?: string) => {
    const fd = new FormData();
    for (const f of files) fd.append("files", f, f.name);
    const qs = name ? `?name=${encodeURIComponent(name)}` : "";
    return api.postForm<DatasetInfo>(`/datasets${qs}`, fd);
  },
};

export const configsApi = {
  list: () => api.get<ConfigSummary[]>("/configs"),
  get: (id: string) => api.get<ConfigInfo>(`/configs/${id}`),
  upload: (files: File[], name?: string) => {
    const fd = new FormData();
    for (const f of files) fd.append("files", f, f.name);
    const qs = name ? `?name=${encodeURIComponent(name)}` : "";
    return api.postForm<ConfigInfo>(`/configs${qs}`, fd);
  },
};

export const calibrationsApi = {
  list: () => api.get<CalibrationSummary[]>("/calibrations"),
  get: (id: string) => api.get<CalibrationInfo>(`/calibrations/${id}`),
  create: (body: CalibrationSubmit) =>
    api.post<CalibrationSubmitResponse>("/calibrations", body),
};

export const scenariosApi = {
  list: () => api.get<ScenarioSummary[]>("/scenarios"),
  get: (id: string) => api.get<ScenarioInfo>(`/scenarios/${id}`),
  create: (body: ScenarioSubmit) => api.post<ScenarioInfo>("/scenarios", body),
};

export const optimizationsApi = {
  list: () => api.get<OptimizationSummary[]>("/optimizations"),
  get: (id: string) => api.get<OptimizationInfo>(`/optimizations/${id}`),
  create: (body: OptimizationSubmit) =>
    api.post<OptimizationSubmitResponse>("/optimizations", body),
  artifactUrl: (id: string, name: string) =>
    `/api/optimizations/${id}/artifacts/${name}`,
};

export const runArtifactsApi = {
  list: (runId: string) => api.get<Record<string, string>>(`/runs/${runId}/artifacts`),
  /** Raw bytes URL -- `fetch` directly to stream parquet/JSON/CSV. */
  url: (runId: string, name: string) => `/api/runs/${runId}/artifacts/${name}`,
  fetchText: async (runId: string, name: string): Promise<string> => {
    const res = await fetch(`/api/runs/${runId}/artifacts/${name}`);
    if (!res.ok) throw new Error(`artifact fetch failed: ${res.status}`);
    return res.text();
  },
  fetchJson: async <T>(runId: string, name: string): Promise<T> => {
    const res = await fetch(`/api/runs/${runId}/artifacts/${name}`);
    if (!res.ok) throw new Error(`artifact fetch failed: ${res.status}`);
    return (await res.json()) as T;
  },
};

export const studiesApi = {
  list: () => api.get<StudySummary[]>("/studies"),
  get: (id: string) => api.get<StudyInfo>(`/studies/${id}`),
  create: (body: StudySubmit) => api.post<StudyInfo>("/studies", body),
};

export const runsApi = {
  list: () => api.get<RunSummary[]>("/runs"),
  get: (runId: string) => api.get<RunInfo>(`/runs/${runId}`),
  submit: (body: RunSubmit) => api.post<RunSubmitResponse>("/runs", body),
  cancel: (runId: string) => api.post<{ run_id: string; cancel_requested: boolean }>(
    `/runs/${runId}/cancel`,
  ),
};
