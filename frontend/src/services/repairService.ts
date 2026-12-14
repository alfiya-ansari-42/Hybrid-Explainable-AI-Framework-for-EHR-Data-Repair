// frontend/src/services/repairService.ts

import axios from "axios";

/* ============================================================
   API CONFIGURATION
   ============================================================ */

const API_URL =
  import.meta.env.VITE_API_URL ||
  "http://127.0.0.1:8000";

const api = axios.create({
  baseURL: API_URL,
  // No client-side timeout for LLM-based repair.
  // The request remains open until the backend completes the repair.
  // This is intentional because large controlled test datasets may
  // contain many affected records requiring LLM evaluation.
  timeout: 0,
  headers: {
    "Content-Type": "application/json",
  },
});

/* ============================================================
   TYPES
   ============================================================ */

export interface RowRepair {
  row_index: number | string;
  new_value: unknown;
}

export interface RepairResponse {
  success?: boolean;
  status?: string;
  message?: string;

  repair_method?: string;
  selected_column?: string;
  column?: string;
  column_name?: string;
  recommended_method?: string;
  detected_taxonomy?: string;

  confidence?: number;
  confidence_score?: number;

  before_value?: unknown;
  after_value?: unknown;
  proposed_value?: unknown;
  replacement_value?: unknown;
  user_value?: unknown;

  repaired_count?: number;
  repaired_rows?: number;
  repair_failed_rows?: number;
  total_affected_rows?: number;

  reasoning?: string;
  recommendation?: string;
  repair_explanation?: string;

  evidence?: unknown[];
  supporting_evidence?: unknown[];

  repairs?: unknown[];
  repair_candidates?: unknown[];
  repair_groups?: unknown[];

  affected_rows_preview?: unknown[];

  metadata?: Record<string, unknown>;

  human_decision?: string;
  human_in_loop?: boolean;
  medical_llm_review?: boolean;
  approval_required?: boolean;
  proposal_pending?: boolean;
  human_in_loop_available?: boolean;

  proposal_id?: string;

  retry_available?: boolean;
  attempt?: number;
  max_attempts?: number;
  remaining_attempts?: number;

  medical_llm_attempt?: number;
  medical_llm_max_attempts?: number;

  automatic_execution?: boolean;
  next_layer_ready?: boolean;

  error?: string;

  [key: string]: unknown;
}

/* ============================================================
   REVIEW PAYLOAD
   ============================================================ */

export interface RepairReviewGroup {
  decision: "approve" | "modify";
  row_indices: Array<number | string>;
  new_value?: unknown;
}

export interface RepairReviewPayload {
  /*
   * approve / modify / reject
   *
   * For Modify, the backend receives exactly the value entered
   * by the human reviewer.
   */
  decision: string;

  /*
   * Rows selected by the reviewer.
   */
  row_indices?: Array<number | string>;

  /*
   * IMPORTANT:
   * This is intentionally `unknown`.
   *
   * The user is allowed to enter ANY value.
   *
   * We do NOT validate it against:
   * - LLM proposed value
   * - observed values
   * - candidate values
   * - medical vocabulary
   * - allowed values
   */
  new_value?: unknown;

  /*
   * Optional grouped repair representation.
   */
  repairs?: RowRepair[];
  review_groups?: RepairReviewGroup[];

  reason?: string;
  additional_information?: string;
  updated_prompt?: string;

  row_index?: number | string;
  proposal_id?: string;
  comment?: string;

  /** Statistical Anomaly strategy selected by the reviewer. */
  repair_strategy?: "mean" | "median" | "custom" | "knn";
}

/* ============================================================
   API ERROR HANDLER
   ============================================================ */

function handleApiError(
  error: unknown,
  operation: string,
): never {
  if (axios.isAxiosError(error)) {
    const detail =
      error.response?.data?.detail ??
      error.response?.data?.message ??
      error.response?.data?.error ??
      error.message;

    console.error(
      `${operation} API Error:`,
      error.response?.data ?? error,
    );

    throw new Error(String(detail));
  }

  if (error instanceof Error) {
    console.error(`${operation} Error:`, error);
    throw error;
  }

  throw new Error(`${operation} failed.`);
}

/* ============================================================
   EXECUTE REPAIR
   ============================================================ */

export async function runRepair(
  method?: string,
  column?: string,
): Promise<RepairResponse> {
  try {
    const payload: Record<string, unknown> = {};

    if (method !== undefined) {
      payload.method = method;
    }

    if (column !== undefined) {
      payload.column = column;
    }

    const response =
      await api.post<RepairResponse>(
        "/api/repair/execute",
        payload,
      );

    return response.data;
  } catch (error) {
    return handleApiError(error, "Execute repair");
  }
}

/* ============================================================
   GET PENDING REPAIR
   ============================================================ */

export async function getPendingRepair(): Promise<RepairResponse> {
  try {
    const response =
      await api.get<RepairResponse>(
        "/api/repair/pending",
      );

    return response.data;
  } catch (error) {
    return handleApiError(
      error,
      "Get pending repair",
    );
  }
}

/* ============================================================
   ACCEPT / APPROVE REPAIR
   ============================================================ */

export async function acceptRepair(
  rowIndices?: Array<number | string>,
  proposalId?: string,
): Promise<RepairResponse> {
  try {
    const payload: RepairReviewPayload = {
      decision: "approve",
    };

    if (
      rowIndices !== undefined &&
      rowIndices.length > 0
    ) {
      payload.row_indices = rowIndices;
    }

    if (proposalId !== undefined) {
      payload.proposal_id = proposalId;
    }

    const response =
      await api.post<RepairResponse>(
        "/api/repair/review",
        payload,
      );

    return response.data;
  } catch (error) {
    return handleApiError(
      error,
      "Accept repair",
    );
  }
}

/* ============================================================
   MODIFY REPAIR
   ============================================================ */

/*
 * IMPORTANT:
 *
 * This function deliberately does NOT check whether the
 * user's value matches the LLM suggestion.
 *
 * Example:
 *
 * LLM value:
 *     Heparin
 *
 * Human enters:
 *     Aspirin
 *
 * The request sent to the backend is:
 *
 * {
 *   decision: "modify",
 *   row_indices: [2],
 *   new_value: "Aspirin"
 * }
 *
 * "Aspirin" is accepted as a human-entered value.
 */

export async function modifyRepair(
  repairs: RowRepair[],
  proposalId?: string,
): Promise<RepairResponse> {
  try {
    if (
      !Array.isArray(repairs) ||
      repairs.length === 0
    ) {
      throw new Error(
        "At least one row modification is required.",
      );
    }

    /*
     * Keep every user-entered value exactly as provided.
     *
     * Do NOT:
     * - compare against LLM values
     * - replace with proposed_value
     * - restrict to candidate values
     * - perform medical-value validation here
     */
    const validRepairs = repairs.filter(
      (row) =>
        row !== undefined &&
        row !== null &&
        row.row_index !== undefined &&
        row.row_index !== null &&
        row.row_index !== "",
    );

    if (validRepairs.length === 0) {
      throw new Error(
        "At least one valid row modification is required.",
      );
    }

    const rowIndices = validRepairs.map(
      (row) => row.row_index,
    );

    /*
     * IMPORTANT:
     *
     * For grouped modifications, the backend primarily needs:
     *
     * decision
     * row_indices
     * new_value
     *
     * We keep `repairs` as additional information for compatibility.
     *
     * If multiple rows are supplied with different values,
     * send the complete repairs array.
     */
    const payload: RepairReviewPayload = {
      decision: "modify",
      row_indices: rowIndices,
      repairs: validRepairs,
    };

    /*
     * If there is only one row, send its exact value as new_value.
     *
     * This is the normal Human-in-the-Loop Modify case.
     */
    if (validRepairs.length === 1) {
      payload.new_value =
        validRepairs[0].new_value;
    } else {
      /*
       * For multiple rows:
       *
       * If all rows use the same value, send that value.
       *
       * Otherwise the backend receives the full `repairs`
       * structure and the first value is used as the general
       * new_value for compatibility with the current API.
       */
      const firstValue =
        validRepairs[0].new_value;

      const allSameValue =
        validRepairs.every(
          (row) =>
            JSON.stringify(row.new_value) ===
            JSON.stringify(firstValue),
        );

      if (allSameValue) {
        payload.new_value = firstValue;
      }
    }

    if (proposalId !== undefined) {
      payload.proposal_id = proposalId;
    }

    const response =
      await api.post<RepairResponse>(
        "/api/repair/review",
        payload,
      );

    return response.data;
  } catch (error) {
    return handleApiError(
      error,
      "Modify repair",
    );
  }
}

/* ============================================================
   REJECT REPAIR
   ============================================================ */

export async function rejectRepair(
  rowIndices?: Array<number | string>,
  proposalId?: string,
  reason?: string,
): Promise<RepairResponse> {
  try {
    const payload: RepairReviewPayload = {
      decision: "reject",
      reason:
        reason ??
        "User rejected this proposed value group.",
    };

    if (
      rowIndices !== undefined &&
      rowIndices.length > 0
    ) {
      payload.row_indices = rowIndices;
    }

    if (proposalId !== undefined) {
      payload.proposal_id = proposalId;
    }

    const response =
      await api.post<RepairResponse>(
        "/api/repair/review",
        payload,
      );

    return response.data;
  } catch (error) {
    return handleApiError(
      error,
      "Reject repair",
    );
  }
}

/* ============================================================
   GENERAL REVIEW ENDPOINT
   ============================================================ */

/*
 * This is the main function used by HybridRepair.tsx.
 *
 * Parameter order is intentionally kept compatible with
 * the current HybridRepair.tsx implementation:
 *
 * reviewRepair(
 *   decision,
 *   newValue,
 *   reason,
 *   additionalInformation,
 *   updatedPrompt,
 *   rowIndex,
 *   proposalId,
 *   repairs,
 *   comment,
 *   rowIndices
 * )
 */

export async function reviewRepair(
  decision: string,
  newValue?: unknown,
  reason?: string,
  additionalInformation?: string,
  updatedPrompt?: string,
  rowIndex?: number | string,
  proposalId?: string,
  repairs?: RowRepair[],
  comment?: string,
  rowIndices?: Array<number | string>,
  repairStrategy?: "mean" | "median" | "custom" | "knn",
): Promise<RepairResponse> {
  try {
    const payload: RepairReviewPayload = {
      decision,
    };

    /* ========================================================
       USER VALUE
       ======================================================== */

    /*
     * IMPORTANT:
     *
     * Do not validate this value.
     *
     * The user is allowed to enter:
     *
     * "Aspirin"
     * "Heparin"
     * "Insulin"
     * "Paracetamol"
     * "XYZ"
     * 123
     * true
     * etc.
     *
     * The frontend simply passes the value to the backend.
     */
    if (newValue !== undefined) {
      payload.new_value = newValue;
    }

    /* ========================================================
       OPTIONAL REVIEW INFORMATION
       ======================================================== */

    if (reason !== undefined) {
      payload.reason = reason;
    }

    if (
      additionalInformation !== undefined
    ) {
      payload.additional_information =
        additionalInformation;
    }

    if (updatedPrompt !== undefined) {
      payload.updated_prompt =
        updatedPrompt;
    }

    if (rowIndex !== undefined) {
      payload.row_index = rowIndex;
    }

    if (proposalId !== undefined) {
      payload.proposal_id = proposalId;
    }

    if (
      repairs !== undefined &&
      repairs.length > 0
    ) {
      payload.repairs = repairs;
    }

    if (comment !== undefined) {
      payload.comment = comment;
    }

    /* ========================================================
       SELECTED ROWS
       ======================================================== */

    if (
      rowIndices !== undefined &&
      rowIndices.length > 0
    ) {
      payload.row_indices = rowIndices;
    }

    if (repairStrategy !== undefined) {
      payload.repair_strategy = repairStrategy;
    }


    /* ========================================================
       SEND REVIEW
       ======================================================== */

    console.log(
      "Submitting repair review:",
      {
        decision: payload.decision,
        new_value: payload.new_value,
        row_indices: payload.row_indices,
        proposal_id: payload.proposal_id,
      },
    );

    const response =
      await api.post<RepairResponse>(
        "/api/repair/review",
        payload,
      );

    return response.data;
  } catch (error) {
    return handleApiError(
      error,
      "Review repair",
    );
  }
}

/**
 * Submit all Human-in-the-Loop Accept/Modify choices in one request.
 * The backend validates the complete batch and consumes the cached proposal
 * only after every group has been applied.
 */
export async function reviewRepairBatch(
  reviewGroups: RepairReviewGroup[],
  proposalId?: string,
): Promise<RepairResponse> {
  try {
    const payload: RepairReviewPayload = {
      decision: "batch",
      review_groups: reviewGroups,
    };

    if (proposalId !== undefined) {
      payload.proposal_id = proposalId;
    }

    const response = await api.post<RepairResponse>(
      "/api/repair/review",
      payload,
    );
    return response.data;
  } catch (error) {
    return handleApiError(error, "Apply Human-in-the-Loop review");
  }
}

/* ============================================================
   EXPLAINABILITY
   ============================================================ */

export async function getRepairExplainability(): Promise<RepairResponse> {
  try {
    const response =
      await api.get<RepairResponse>(
        "/api/repair/explainability",
      );

    return response.data;
  } catch (error) {
    return handleApiError(
      error,
      "Get repair explainability",
    );
  }
}

/* ============================================================
   AUDIT
   ============================================================ */

export async function getRepairAudit(): Promise<RepairResponse> {
  try {
    const response =
      await api.get<RepairResponse>(
        "/api/repair/audit",
      );

    return response.data;
  } catch (error) {
    return handleApiError(
      error,
      "Get repair audit",
    );
  }
}

/* ============================================================
   REPORT
   ============================================================ */

export async function getRepairReport(): Promise<RepairResponse> {
  try {
    const response =
      await api.get<RepairResponse>(
        "/api/repair/report",
      );

    return response.data;
  } catch (error) {
    return handleApiError(
      error,
      "Get repair report",
    );
  }
}

/* ============================================================
   RESET REPAIR STATE
   ============================================================ */

export async function resetRepair(): Promise<RepairResponse> {
  try {
    const response =
      await api.post<RepairResponse>(
        "/api/repair/reset",
      );

    return response.data;
  } catch (error) {
    return handleApiError(
      error,
      "Reset repair",
    );
  }
}

/* ============================================================
   DEFAULT EXPORT
   ============================================================ */

export default api;