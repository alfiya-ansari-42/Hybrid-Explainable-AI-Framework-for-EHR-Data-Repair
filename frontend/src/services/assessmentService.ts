import api from "./api";

export interface AssessmentRequest {
  selected_taxonomy:
    | "Placeholder Values"
    | "Duplicate Records"
    | "Statistical Anomalies"
    | "Implausible Values"
    | "Temporal Inconsistencies"
    | "Unit Inconsistencies"
    | "Semantic & Contextual Inconsistencies";

  related_columns: string[];

  unit_column?: string | null;

  /** Optional grouping identifier for context only; it does not imply equal values within a group. */
  grouping_column?: string | null;

  combined_value_unit?: boolean;

  /** User-selected IQR fence multiplier for Statistical Anomalies or Implausible Values. */
  iqr_multiplier?: number;
}

export async function assessDataset(
  request: AssessmentRequest
) {
  const response = await api.post(
    "/api/assessment/",
    request
  );

  return response.data;
}