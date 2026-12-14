import api from "./api";

/**
 * Frontend execution-mode values.
 *
 * These are intentionally kept as the short values used by
 * the current frontend.
 *
 * The backend normalizes them to:
 *
 * - "Human-in-the-Loop"
 * - "Fully Automatic"
 * - "Direct Automated Resolution"
 */
export type ExecutionMode =
  | "human"
  | "automatic"
  | "direct";

/**
 * Canonical execution-mode values returned by the backend.
 */
export type CanonicalExecutionMode =
  | "Human-in-the-Loop"
  | "Fully Automatic"
  | "Direct Automated Resolution";

/**
 * Response returned after setting the execution mode.
 *
 * The additional workflow flags allow the frontend to know
 * whether the selected mode requires human review or can
 * proceed automatically.
 *
 * These fields are optional for backwards compatibility with
 * existing backend responses.
 */
export interface ExecutionModeResponse {
  success: boolean;

  selected_column?: string | null;

  selected_taxonomy?: string | null;

  execution_mode: CanonicalExecutionMode;

  message?: string;

  next_step?: string;

  direct_resolution?: boolean;

  direct_resolution_type?: string;

  requires_human_review?: boolean;

  automatic_execution?: boolean;
}

/**
 * Save the selected execution mode.
 *
 * Frontend values:
 *
 *     "human"
 *     "automatic"
 *     "direct"
 *
 * Backend canonical values:
 *
 *     "Human-in-the-Loop"
 *     "Fully Automatic"
 *     "Direct Automated Resolution"
 *
 * The actual repair is NOT performed by this service.
 * This service only establishes the execution-mode context
 * for the downstream repair workflow.
 */
export async function setExecutionMode(
  mode: ExecutionMode
): Promise<ExecutionModeResponse> {
  const response = await api.post<ExecutionModeResponse>(
    "/api/execution/",
    {
      execution_mode: mode,
    }
  );

  return response.data;
}

/**
 * Get the currently selected execution mode.
 *
 * This is kept for compatibility with the current frontend.
 *
 * Only use this if the backend provides:
 *
 *     GET /api/execution/
 */
export async function getExecutionMode(): Promise<ExecutionModeResponse> {
  const response = await api.get<ExecutionModeResponse>(
    "/api/execution/"
  );

  return response.data;
}