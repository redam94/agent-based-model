/**
 * Hand-authored mirror of the types the UI consumes. Kept narrow on purpose:
 * the full schema is generated into `./schema.d.ts` by `npm run generate:api`.
 * If the two ever disagree, the generated file is ground truth — update here
 * to match.
 */

export type RunStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export interface RunSubmit {
  dataset_id: string;
  config_id: string;
  seed: number;
  scenario_id?: string | null;
  label?: string | null;
}

export interface RunSubmitResponse {
  run_id: string;
  status: RunStatus;
  deduplicated?: boolean;
}

export interface RunManifest {
  run_id: string;
  dataset_id: string;
  config_id: string;
  seed: number;
  scenario_id?: string | null;
  code_version: string;
  dataset_fingerprint: string;
  config_fingerprint: string;
  kernel_variant?: string;
  artifacts: Record<string, string>;
}

export interface RunInfo {
  run_id: string;
  dataset_id: string;
  config_id: string;
  seed: number;
  scenario_id?: string | null;
  status: RunStatus;
  created_at: string;
  completed_at?: string | null;
  error?: string | null;
  manifest?: RunManifest | null;
}

export interface RunSummary {
  run_id: string;
  dataset_id: string;
  config_id: string;
  status: RunStatus;
  created_at: string;
}

export interface ProgressEvent {
  run_id: string;
  phase: string;
  iteration: number;
  total: number;
  loss?: number | null;
  eta_seconds?: number | null;
}

export interface DatasetSummary {
  dataset_id: string;
  name?: string | null;
  created_at: string;
  n_frames: number;
}

export interface ConfigSummary {
  config_id: string;
  name?: string | null;
  created_at: string;
  n_files: number;
}

export type FrameKind =
  | "spend"
  | "price"
  | "macro"
  | "agents"
  | "agent_channel_prefs"
  | "agent_brand_affinity"
  | "agent_price_sensitivity"
  | "agent_brand_access"
  | "creative_flighting"
  | "brand_sales_target"
  | "brand_share_target"
  | "funnel_target"
  | "switching_target";

export interface StoredFrame {
  kind: FrameKind;
  n_rows: number;
  object_key: string;
}

export interface DatasetInfo {
  dataset_id: string;
  name?: string | null;
  fingerprint: string;
  created_at: string;
  frames: StoredFrame[];
}

export interface StoredYamlFile {
  filename: string;
  object_key: string;
  size_bytes: number;
}

export interface ConfigInfo {
  config_id: string;
  name?: string | null;
  fingerprint: string;
  created_at: string;
  files: StoredYamlFile[];
}

export type OptimizationStatus = "queued" | "running" | "completed" | "failed" | "cancelled";
export type OptimizationMode = "best_mean" | "robust_minimax";

export interface OptimizationSubmit {
  optimization_id: string;
  dataset_id: string;
  config_id: string;
  calibration_id: string;
  mode?: OptimizationMode;
  kpi?: string;
  n_alloc: number;
  total_budget: number;
  n_posterior_samples?: number;
  max_iter?: number;
  nroy_samples_key?: string | null;
}

export interface OptimizationSubmitResponse {
  optimization_id: string;
  status: OptimizationStatus;
  deduplicated?: boolean;
}

export interface OptimizationInfo {
  optimization_id: string;
  dataset_id: string;
  config_id: string;
  calibration_id: string;
  mode: OptimizationMode;
  kpi: string;
  n_alloc: number;
  total_budget: number;
  status: OptimizationStatus;
  created_at: string;
  completed_at?: string | null;
  error?: string | null;
  manifest_key?: string | null;
  allocation_key?: string | null;
  worst_case_bound_key?: string | null;
}

export interface OptimizationSummary {
  optimization_id: string;
  calibration_id: string;
  mode: OptimizationMode;
  status: OptimizationStatus;
  created_at: string;
}

// --- scenarios ---
export type SupportClass = "in_sample" | "interpolation" | "extrapolation" | "unknown";

export interface ScenarioSubmit {
  scenario_id: string;
  description?: string;
  spend_multipliers: Record<string, number>;
  acknowledged_extrapolation?: boolean;
}

export interface ScenarioInfo {
  scenario_id: string;
  description: string;
  spend_multipliers: Record<string, number>;
  acknowledged_extrapolation: boolean;
  support_class: SupportClass;
  created_at: string;
}

export interface ScenarioSummary {
  scenario_id: string;
  support_class: SupportClass;
  created_at: string;
}

// --- studies ---
export type StudyKind =
  | "sobol" | "morris" | "lhs" | "uq" | "hm_wave" | "power" | "prior_sensitivity";
export type StudyStatus = OptimizationStatus;

export interface StudySubmit {
  study_id: string;
  kind: StudyKind;
  calibration_id: string;
  n_samples?: number;
  extras?: Record<string, number>;
}

export interface StudyInfo {
  study_id: string;
  kind: StudyKind;
  calibration_id: string;
  n_samples: number;
  status: StudyStatus;
  created_at: string;
  completed_at?: string | null;
  error?: string | null;
  manifest_key?: string | null;
}

export interface StudySummary {
  study_id: string;
  kind: StudyKind;
  status: StudyStatus;
  created_at: string;
}

// --- calibrations ---
export type CalibrationStatus = OptimizationStatus;

export interface CalibrationSubmit {
  calibration_id: string;
  dataset_id: string;
  config_id: string;
  n_waves?: number;
  n_posterior_samples?: number;
}

export interface CalibrationSubmitResponse {
  calibration_id: string;
  status: CalibrationStatus;
  deduplicated?: boolean;
}

export interface CalibrationInfo {
  calibration_id: string;
  dataset_id: string;
  config_id: string;
  n_waves: number;
  status: CalibrationStatus;
  created_at: string;
  completed_at?: string | null;
  error?: string | null;
  manifest_key?: string | null;
}

export interface CalibrationSummary {
  calibration_id: string;
  status: CalibrationStatus;
  created_at: string;
}
