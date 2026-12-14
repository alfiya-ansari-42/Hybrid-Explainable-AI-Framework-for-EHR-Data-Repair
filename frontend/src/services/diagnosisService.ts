
import api from "@/services/api";


/* ==========================================================================
   TYPES
   ========================================================================== */

export type DiagnosisStatus =
  | "confirmed_issue"
  | "potential_issue"
  | "no_issue"
  | "not_assessed";

export type ApplicabilityStatus =
  | "applicable"
  | "not_applicable"
  | "uncertain";

export type EvidenceStatus =
  | "confirmed"
  | "potential"
  | "none"
  | "not_assessed";

/**
 * One evidence item returned by the dataset diagnosis backend.
 *
 * The optional fields support richer evidence payloads while remaining
 * compatible with older stored diagnosis responses.
 */
export type DiagnosisEvidence = {
  source?: string;
  description?: string;
  count?: number;

  // Location and source-record details
  row_indices?: Array<string | number>;
  dataset_row_numbers?: Array<string | number>;
  examples?: unknown[];
  full_records?: Array<Record<string, unknown>>;
  detected_records?: Array<Record<string, unknown>>;
  records?: Array<Record<string, unknown>>;
  record_examples?: Array<Record<string, unknown>>;
  record?: Record<string, unknown>;

  // UI highlighting information
  affected_columns?: string[];
  highlighted_columns?: string[];
  columns_to_highlight?: string[];
  column_name?: string;
  affected_column?: string;

  // Explanation of the detector and its findings
  detection_criteria?: string | Record<string, unknown>;
  numeric_analysis?: Record<string, unknown>;
  statistical_interpretation?: string;

  // Preserve additional backend evidence fields without losing type safety
  [key: string]: unknown;
};

export type TaxonomyDiagnosis = {
  taxonomy: string;
  applicability: ApplicabilityStatus;
  evidence_status: EvidenceStatus;
  issue_count: number;
  confidence: number;
  reasoning: string;
  recommended_method: string;
  related_columns: string[];
  evidence: DiagnosisEvidence[];
};

export type ColumnDiagnosis = {
  column_name: string;
  data_type: string;
  domain: string;
  diagnosis_status: DiagnosisStatus;
  summary: string;
  applicable_taxonomies: string[];
  confirmed_issue_count: number;
  potential_issue_count: number;
  taxonomy_results: TaxonomyDiagnosis[];
  profile: Record<string, unknown>;
};

export type DiagnosisSummary = {
  total_columns: number;
  confirmed_issue_columns: number;
  potential_issue_columns: number;
  no_issue_columns: number;
  not_assessed_columns: number;
  taxonomy_counts: Record<string, number>;
};

export type DatasetInformation = {
  filename: string | null;
  total_rows: number;
  total_columns: number;
  column_names: string[];
};

export type DatasetDiagnosisResponse = {
  schema_version: string;
  status: string;
  generated_at: string;
  model: string;
  dataset: DatasetInformation;
  summary: DiagnosisSummary;
  columns: ColumnDiagnosis[];
  warnings: string[];
};


/* ==========================================================================
   RUN DATASET-WIDE AI DIAGNOSIS
   ========================================================================== */

export async function runDatasetDiagnosis(): Promise<DatasetDiagnosisResponse> {
  const response = await api.post<DatasetDiagnosisResponse>(
    "/api/diagnosis/"
  );

  return response.data;
}


/* ==========================================================================
   GET STORED DATASET DIAGNOSIS
   ========================================================================== */

export async function getDatasetDiagnosis(): Promise<DatasetDiagnosisResponse> {
  const response = await api.get<DatasetDiagnosisResponse>(
    "/api/diagnosis/"
  );

  return response.data;
}


/* ==========================================================================
   CLEAR STORED DATASET DIAGNOSIS
   ========================================================================== */

export async function clearDatasetDiagnosis(): Promise<Record<string, unknown>> {
  const response = await api.delete<Record<string, unknown>>(
    "/api/diagnosis/"
  );

  return response.data;
}
