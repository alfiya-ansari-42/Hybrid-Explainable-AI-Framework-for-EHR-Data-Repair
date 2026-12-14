import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import AppLayout from "@/components/layout/AppLayout";
import WorkflowProgress from "@/components/workflow/WorkflowProgress";
import { Button } from "@/components/ui/button";
import { getExplainability } from "@/services/explainabilityService";

import {
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Database,
  FileCheck2,
  Info,
  ListChecks,
  Search,
  Sparkles,
} from "lucide-react";

/* ==========================================================================
   TYPES
   ========================================================================== */

interface ExplainabilityEvidence {
  row_index?: unknown;
  source_row?: unknown;
  relationship?: string;
  relation?: string;
  matched_attributes?: unknown;
  attributes?: unknown;
  supporting_value?: unknown;
  value?: unknown;
  reason?: string;
  explanation?: string;
  description?: string;
  detail?: string;
  [key: string]: unknown;
}

interface ExplainabilityRow {
  row_index?: unknown;
  source_row?: unknown;
  original_value?: unknown;
  before_value?: unknown;
  repaired_value?: unknown;
  after_value?: unknown;
  proposed_value?: unknown;
  replacement_value?: unknown;
  old_value?: unknown;
  original_outlier_value?: unknown;
  detected_value?: unknown;
  outlier_value?: unknown;
  detected_outlier_value?: unknown;
  suggested_value?: unknown;
  llm_suggested_value?: unknown;
  llm_value?: unknown;

  /* Human-in-the-Loop final trace fields. */
  llm_proposed_value?: unknown;
  user_modified_value?: unknown;
  final_value?: unknown;
  human_decision?: string;
  repair_source?: string;
  confidence?: string | number;
  explanation?: string;
  reasoning?: string;
  evidence?: unknown;
  supporting_evidence?: unknown;
  evidence_records?: unknown;
  proposal_status?: string;
  [key: string]: unknown;
}

interface ExplainabilityMetadata {
  column?: string;
  replacement_value?: unknown;
  proposed_value?: unknown;
  final_replacement_value?: unknown;
  original_missing_values?: number;
  affected_rows_count?: number;
  total_affected_rows?: number;
  affected_rate?: number;
  execution_time?: string | number;
  execution_time_seconds?: number;
  timestamp?: string;
  rule?: string;
  reason?: string;
  repair_source?: string;
  total_rows?: number;
  confidence?: string | number;
  evidence?: unknown;
  supporting_evidence?: unknown;
  affected_rows_preview?: ExplainabilityRow[];
  detected_outlier_rows?: Array<{
    row_index?: unknown;
    source_row?: unknown;
    value?: unknown;
    original_value?: unknown;
    detected_value?: unknown;
    outlier_value?: unknown;
    [key: string]: unknown;
  }>;
  detected_implausible_rows?: ExplainabilityRow[];
  implausible_rows?: ExplainabilityRow[];
  repair_rows?: ExplainabilityRow[];
  repaired_rows?: ExplainabilityRow[];
  row_level_repairs?: ExplainabilityRow[];
  repair_records?: ExplainabilityRow[];

  /* Authoritative row-level HITL trace. */
  final_repair_values?: ExplainabilityRow[];
  before_values_by_row?: Record<string, unknown>;
  final_values_by_row?: Record<string, unknown>;
  llm_proposed_values?: Record<string, unknown>;
  user_modified_value?: unknown;
  human_decision?: string;

  [key: string]: unknown;
}

interface ExplainabilityOperation {
  operation_id?: string;

  selected_column?: string;
  column?: string;
  clinical_entity?: string;

  detected_taxonomy?: string;
  taxonomy?: string;

  recommended_method?: string;
  repair_method?: string;

  execution_mode?: string;

  repair_status?: string;
  status?: string;

  recommendation?: string;
  reasoning?: string;
  explanation?: string;
  repair_explanation?: string;

  before_value?: unknown;
  after_value?: unknown;
  proposed_value?: unknown;
  replacement_value?: unknown;

  /* Human-in-the-Loop final decision metadata. */
  user_modified_value?: unknown;
  final_value?: unknown;
  human_decision?: string;
  repair_source?: string;
  final_repair_values?: ExplainabilityRow[];
  before_values_by_row?: Record<string, unknown>;
  final_values_by_row?: Record<string, unknown>;
  llm_proposed_values?: Record<string, unknown>;

  confidence?: string | number;
  evidence?: unknown;
  supporting_evidence?: unknown;

  affected_rows_preview?: ExplainabilityRow[];
  repair_rows?: ExplainabilityRow[];
  repaired_rows?: ExplainabilityRow[];
  row_level_repairs?: ExplainabilityRow[];
  repair_records?: ExplainabilityRow[];

  repaired_count?: number;

  metadata?: ExplainabilityMetadata;
  timestamp?: string;

  [key: string]: unknown;
}

interface ExplainabilityResponse {
  dataset_name?: string;
  total_rows?: number;
  total_columns?: number;

  operations?: ExplainabilityOperation[];
  explanations?: ExplainabilityOperation[];
  repair_operations?: ExplainabilityOperation[];
  results?: ExplainabilityOperation[];
  explainability?: ExplainabilityOperation[];
  operation?: ExplainabilityOperation;

  selected_column?: string;
  clinical_entity?: string;
  detected_taxonomy?: string;
  taxonomy?: string;
  recommended_method?: string;
  repair_method?: string;
  execution_mode?: string;
  repair_status?: string;
  status?: string;
  recommendation?: string;
  reasoning?: string;
  explanation?: string;
  repair_explanation?: string;

  before_value?: unknown;
  after_value?: unknown;
  proposed_value?: unknown;
  replacement_value?: unknown;

  confidence?: string | number;
  evidence?: unknown;
  supporting_evidence?: unknown;
  affected_rows_preview?: ExplainabilityRow[];
  before_values?: unknown[];
  after_values?: unknown[];
  repair_changes?: Array<{
    row_index?: unknown;
    source_row?: unknown;
    before_value?: unknown;
    original_value?: unknown;
    after_value?: unknown;
    repaired_value?: unknown;
    proposed_value?: unknown;
    replacement_value?: unknown;
    explanation?: string;
    reasoning?: string;
    reason?: string;
    evidence?: unknown;
    supporting_evidence?: unknown;
    evidence_records?: unknown;
    [key: string]: unknown;
  }>;
  repaired_count?: number;
  metadata?: ExplainabilityMetadata;
}

/* ==========================================================================
   PAGINATION
   ========================================================================== */

const RECORDS_PER_PAGE = 10;

/* ==========================================================================
   SESSION STORAGE
   ========================================================================== */

const DATASET_NAME_KEY = "dataset_name";
const REPAIR_OPERATIONS_KEY = "repair_operations";

/* ==========================================================================
   HELPERS
   ========================================================================== */

function formatValue(value: unknown): string {
  if (value === null || value === undefined || value === "") {
    return "NULL";
  }

  if (typeof value === "object") {
    try {
      return JSON.stringify(value);
    } catch {
      return String(value);
    }
  }

  return String(value);
}

function formatExecutionMode(mode?: string): string {
  if (!mode) {
    return "—";
  }

  const normalized = mode.toLowerCase().trim();

  if (
    normalized === "automatic" ||
    normalized === "fully automatic"
  ) {
    return "Fully Automatic";
  }

  if (
    normalized === "human" ||
    normalized === "human-in-the-loop" ||
    normalized === "human in the loop"
  ) {
    return "Human-in-the-Loop";
  }

  return mode;
}

function formatStatus(status?: string): string {
  if (!status) {
    return "Successful";
  }

  const normalized = status.toLowerCase().trim();

  if (
    normalized === "success" ||
    normalized === "successful" ||
    normalized === "completed" ||
    normalized === "complete" ||
    normalized === "approved" ||
    normalized === "repair_applied"
  ) {
    return "Successful";
  }

  return status;
}

function isSuccessfulStatus(status?: string): boolean {
  const normalized = String(status ?? "").toLowerCase().trim();

  return [
    "success",
    "successful",
    "completed",
    "complete",
    "approved",
    "repair_applied",
  ].includes(normalized);
}

function readSession<T>(key: string): T | null {
  try {
    const value = sessionStorage.getItem(key);

    if (!value) {
      return null;
    }

    return JSON.parse(value) as T;
  } catch {
    return null;
  }
}

function normalizeStoredOperations(
  value: unknown
): ExplainabilityOperation[] {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.filter(
    (item): item is ExplainabilityOperation =>
      Boolean(item && typeof item === "object")
  );
}

function normalizeOperations(
  response: ExplainabilityResponse | null
): ExplainabilityOperation[] {
  if (!response) {
    return [];
  }

  if (Array.isArray(response.operations)) {
    return response.operations;
  }

  // The backend explainability endpoint returns its canonical operation
  // list under `explanations`. Recognize that contract before falling back
  // to older response shapes or browser session storage.
  if (Array.isArray(response.explanations)) {
    return response.explanations;
  }

  if (Array.isArray(response.repair_operations)) {
    return response.repair_operations;
  }

  if (Array.isArray(response.results)) {
    return response.results;
  }

  if (Array.isArray(response.explainability)) {
    return response.explainability;
  }

  if (response.operation) {
    return [response.operation];
  }

  if (
    response.selected_column ||
    response.detected_taxonomy ||
    response.repair_method ||
    response.recommended_method
  ) {
    return [
      {
        selected_column: response.selected_column,
        clinical_entity: response.clinical_entity,
        detected_taxonomy: response.detected_taxonomy,
        taxonomy: response.taxonomy,
        recommended_method: response.recommended_method,
        repair_method: response.repair_method,
        execution_mode: response.execution_mode,
        repair_status: response.repair_status,
        status: response.status,
        recommendation: response.recommendation,
        reasoning: response.reasoning,
        explanation: response.explanation,
        repair_explanation: response.repair_explanation,
        before_value: response.before_value,
        after_value: response.after_value,
        proposed_value: response.proposed_value,
        replacement_value: response.replacement_value,
        confidence: response.confidence,
        evidence: response.evidence,
        supporting_evidence: response.supporting_evidence,
        affected_rows_preview: response.affected_rows_preview,
        repaired_count: response.repaired_count,
        metadata: response.metadata,
      },
    ];
  }

  return [];
}

/*
 * Backend and sessionStorage may contain two representations of the same
 * operation. After HITL modification the session copy can carry the newer
 * human value even when an older backend representation still contains the
 * original LLM proposal. Merge by operation id/run id and preserve the
 * authoritative human trace.
 */
function operationFallbackSignature(
  operation: ExplainabilityOperation
): string {
  const metadata = operation.metadata ?? {};
  const rows = getOperationRows(operation).map((row) => ({
    row_index: row.row_index ?? row.source_row ?? null,
    before_value: row.before_value ?? row.original_value ?? null,
    after_value: row.final_value ?? row.user_modified_value ??
      row.after_value ?? row.repaired_value ?? row.proposed_value ?? null,
    explanation: row.explanation ?? row.reasoning ?? null,
  }));

  // This signature is only a fallback for legacy entries without a matching
  // operation/run ID. It requires matching operation context and row details,
  // rather than treating every operation on the same column as identical.
  return JSON.stringify({
    column: operation.selected_column ?? operation.column ?? metadata.column ?? null,
    taxonomy: operation.detected_taxonomy ?? operation.taxonomy ?? metadata.detected_taxonomy ?? null,
    method: operation.recommended_method ?? operation.repair_method ?? metadata.repair_method ?? null,
    timestamp: operation.timestamp ?? metadata.timestamp ?? null,
    status: operation.repair_status ?? operation.status ?? metadata.repair_status ?? null,
    rows,
    before_value: operation.before_value ?? metadata.before_value ?? null,
    after_value: operation.after_value ?? metadata.after_value ?? null,
    reasoning: operation.reasoning ?? metadata.reasoning ?? null,
    recommendation: operation.recommendation ?? metadata.recommendation ?? null,
  });
}

function mergeExplainabilityOperations(
  apiOperations: ExplainabilityOperation[],
  sessionOperations: ExplainabilityOperation[]
): ExplainabilityOperation[] {
  const result = [...apiOperations];

  for (const sessionOperation of sessionOperations) {
    const sessionId =
      sessionOperation.operation_id;
    const sessionRunId =
      sessionOperation.metadata?.repair_run_id;

    let matchIndex = result.findIndex((operation) => {
      const operationId =
        operation.operation_id;
      const runId =
        operation.metadata?.repair_run_id;

      return Boolean(
        (sessionId && operationId &&
          String(sessionId) === String(operationId)) ||
        (sessionRunId && runId &&
          String(sessionRunId) === String(runId))
      );
    });

    // Older stored operations may lack operation_id/repair_run_id, or the
    // API and session copy may have different IDs for the same repair. Match
    // those copies by their complete fallback signature so one operation is
    // not rendered twice. Distinct runs with different timestamps or row
    // changes remain separate entries.
    if (matchIndex === -1) {
      const sessionSignature = operationFallbackSignature(sessionOperation);
      matchIndex = result.findIndex(
        (operation) => operationFallbackSignature(operation) === sessionSignature
      );
    }

    if (matchIndex === -1) {
      result.push(sessionOperation);
      continue;
    }

    const backend = result[matchIndex];
    const backendHasHuman =
      backend.human_decision === "Modified" ||
      backend.repair_source === "Human Reviewer" ||
      backend.user_modified_value !== undefined ||
      (Array.isArray(backend.final_repair_values) &&
        backend.final_repair_values.some(
          (row) =>
            row.human_decision === "Modified" ||
            row.repair_source === "Human Reviewer" ||
            row.user_modified_value !== undefined
        ));
    const sessionHasHuman =
      sessionOperation.human_decision === "Modified" ||
      sessionOperation.repair_source === "Human Reviewer" ||
      sessionOperation.user_modified_value !== undefined ||
      (Array.isArray(sessionOperation.final_repair_values) &&
        sessionOperation.final_repair_values.some(
          (row) =>
            row.human_decision === "Modified" ||
            row.repair_source === "Human Reviewer" ||
            row.user_modified_value !== undefined
        ));

    const preferred =
      sessionOperation.user_modified_value !== undefined
        ? sessionOperation
        : sessionHasHuman && !backendHasHuman
          ? sessionOperation
          : backend;
    const fallback =
      preferred === backend
        ? sessionOperation
        : backend;

    result[matchIndex] = {
      ...fallback,
      ...preferred,
      operation_id:
        preferred.operation_id ??
        fallback.operation_id,
      user_modified_value:
        preferred.user_modified_value ??
        fallback.user_modified_value ??
        preferred.metadata?.user_modified_value ??
        fallback.metadata?.user_modified_value,
      final_value:
        preferred.final_value ??
        fallback.final_value ??
        preferred.metadata?.final_value ??
        fallback.metadata?.final_value,
      human_decision:
        preferred.human_decision ??
        fallback.human_decision ??
        preferred.metadata?.human_decision ??
        fallback.metadata?.human_decision,
      repair_source:
        preferred.repair_source ??
        fallback.repair_source ??
        preferred.metadata?.repair_source ??
        fallback.metadata?.repair_source,
      final_repair_values:
        preferred.final_repair_values ??
        fallback.final_repair_values ??
        preferred.metadata?.final_repair_values ??
        fallback.metadata?.final_repair_values,
      metadata: {
        ...(fallback.metadata ?? {}),
        ...(preferred.metadata ?? {}),
        ...(preferred.final_repair_values || fallback.final_repair_values
          ? {
              final_repair_values:
                preferred.final_repair_values ??
                fallback.final_repair_values,
            }
          : {}),
        ...(preferred.user_modified_value !== undefined ||
        fallback.user_modified_value !== undefined
          ? {
              user_modified_value:
                preferred.user_modified_value ??
                fallback.user_modified_value,
            }
          : {}),
      },
    };
  }

  return result;
}

function normalizeRowArray(
  value: unknown
): ExplainabilityRow[] {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.filter(
    (item): item is ExplainabilityRow =>
      Boolean(item && typeof item === "object")
  );
}

function getOperationRowsBase(
  operation: ExplainabilityOperation
): ExplainabilityRow[] {
  /*
   * These two collections are both committed-repair traces:
   * - affected_rows_preview is the before/after dataframe diff;
   * - final_repair_values is the final HITL approval trace.
   *
   * Some HITL responses contain only a partial final_repair_values list even
   * though affected_rows_preview (and the committed row count) contains every
   * changed row. Selecting the first non-empty array therefore hid valid
   * repaired rows in Explainability. Build the display from the more complete
   * of these two committed sources, then overlay the final HITL details for
   * matching rows. Do not pull in proposal/grouping collections here because
   * they can include rows that were never committed.
   */
  const finalTrace = [
    operation.final_repair_values,
    operation.metadata?.final_repair_values,
  ].find(
    (candidate): candidate is ExplainabilityRow[] =>
      Array.isArray(candidate) && candidate.length > 0
  );

  const actualChangePreview = [
    operation.metadata?.affected_rows_preview,
    operation.affected_rows_preview,
  ].find(
    (candidate): candidate is ExplainabilityRow[] =>
      Array.isArray(candidate) && candidate.length > 0
  );

  // HITL stores a compact, authoritative row trace as maps as well as arrays.
  // Older/partial array traces can contain only one row even when all rows
  // were committed. Reconstruct the complete list from the maps first, then
  // overlay the richer array records without dropping map-only rows.
  const beforeByRow =
    operation.before_values_by_row ??
    operation.metadata?.before_values_by_row ?? {};
  const finalByRow =
    operation.final_values_by_row ??
    operation.metadata?.final_values_by_row ?? {};
  const llmByRow =
    operation.llm_proposed_values ??
    operation.metadata?.llm_proposed_values ?? {};

  const rowsByKey = new Map<string, ExplainabilityRow>();
  const mapKeys = new Set([
    ...Object.keys(beforeByRow),
    ...Object.keys(finalByRow),
    ...Object.keys(llmByRow),
  ]);

  mapKeys.forEach((rowKey) => {
    rowsByKey.set(rowKey, {
      row_index: rowKey,
      source_row: rowKey,
      original_value: beforeByRow[rowKey],
      before_value: beforeByRow[rowKey],
      llm_proposed_value: llmByRow[rowKey],
      final_value: finalByRow[rowKey],
      repaired_value: finalByRow[rowKey],
      after_value: finalByRow[rowKey],
      human_decision: operation.human_decision ?? operation.metadata?.human_decision,
      repair_source: operation.repair_source ?? operation.metadata?.repair_source,
    });
  });

  if (finalTrace || actualChangePreview || mapKeys.size > 0) {
    const finalRows = normalizeRowArray(finalTrace ?? []);
    const previewRows = normalizeRowArray(actualChangePreview ?? []);

    // Preserve every row from both committed arrays. The final HITL trace is
    // authoritative for the final value/decision when a row occurs in both.
    [...previewRows, ...finalRows].forEach((row, index) => {
      const rowKey = String(row.row_index ?? row.source_row ?? `index-${index}`);
      const existing = rowsByKey.get(rowKey);
      rowsByKey.set(rowKey, { ...(existing ?? {}), ...row });
    });

    return Array.from(rowsByKey.values()).map((source) => ({
      ...source,
      row_index: source.row_index ?? source.source_row,
      source_row: source.source_row ?? source.row_index,
      original_value: source.original_value ?? source.before_value,
      before_value: source.before_value ?? source.original_value,
      repaired_value:
        source.final_value ??
        source.user_modified_value ??
        source.repaired_value ??
        source.after_value ??
        source.proposed_value ??
        source.replacement_value,
      after_value:
        source.final_value ??
        source.user_modified_value ??
        source.after_value ??
        source.repaired_value ??
        source.proposed_value ??
        source.replacement_value,
    }));
  }

  /*
   * Legacy fallback for older operations that did not persist an actual-change
   * preview. Use the first available row collection instead of unioning all
   * collections, since these fields frequently represent different stages of
   * the same repair workflow (proposal, grouping, review, and final commit).
   */
  const fallbackRows = [
    operation.repair_rows,
    operation.repaired_rows,
    operation.row_level_repairs,
    operation.repair_records,
    operation.metadata?.repair_rows,
    operation.metadata?.repaired_rows,
    operation.metadata?.row_level_repairs,
    operation.metadata?.repair_records,
  ].find(
    (candidate): candidate is ExplainabilityRow[] =>
      Array.isArray(candidate) && candidate.length > 0
  );

  if (fallbackRows) {
    return normalizeRowArray(fallbackRows).map((source) => ({
      ...source,
      row_index: source.row_index ?? source.source_row,
      source_row: source.source_row ?? source.row_index,
      original_value: source.original_value ?? source.before_value,
      before_value: source.before_value ?? source.original_value,
      repaired_value:
        source.final_value ??
        source.user_modified_value ??
        source.repaired_value ??
        source.after_value ??
        source.proposed_value ??
        source.replacement_value,
      after_value:
        source.final_value ??
        source.user_modified_value ??
        source.after_value ??
        source.repaired_value ??
        source.proposed_value ??
        source.replacement_value,
    }));
  }

  // Last-resort support for legacy statistical operation records. Prefer
  // explicit repair_changes; do not merge it with proposal previews.
  const repairChanges = [
    operation.repair_changes,
    operation.metadata?.repair_changes,
  ].find((candidate) => Array.isArray(candidate)) as
    | Array<Record<string, unknown>>
    | undefined;

  if (repairChanges?.length) {
    return repairChanges.map((item) => ({
      ...item,
      row_index: item.row_index ?? item.source_row,
      source_row: item.source_row ?? item.row_index,
      original_value: item.original_value ?? item.before_value,
      before_value: item.before_value ?? item.original_value,
      repaired_value:
        item.repaired_value ?? item.after_value ?? item.proposed_value ?? item.replacement_value,
      after_value:
        item.after_value ?? item.repaired_value ?? item.proposed_value ?? item.replacement_value,
    } as ExplainabilityRow));
  }

  // Legacy fallback only when no committed row preview exists. These sources
  // are deliberately considered one at a time, never unioned with each other.
  const beforeValues = [
    operation.before_values,
    operation.metadata?.before_values,
  ].find(Array.isArray) as unknown[] | undefined;
  const afterValues = [
    operation.after_values,
    operation.metadata?.after_values,
  ].find(Array.isArray) as unknown[] | undefined;

  if (beforeValues || afterValues) {
    const length = Math.max(beforeValues?.length ?? 0, afterValues?.length ?? 0);
    return Array.from({ length }, (_, index) => ({
      original_value: beforeValues?.[index],
      before_value: beforeValues?.[index],
      repaired_value: afterValues?.[index],
      after_value: afterValues?.[index],
    }));
  }


  return [];
}


/**
 * Implausible Values have a dedicated detector trace saved by Hybrid Repair:
 * metadata.detected_outlier_rows = [{ row_index, value }].
 *
 * The generic repair preview can contain a NULL original_value for these same
 * rows, so overlay the detector's original value onto the matching committed
 * repair row. This branch is intentionally limited to Implausible Values;
 * Placeholder Values, Duplicate Values, and Statistical Anomalies continue
 * through the unchanged generic row collector above.
 */
function getOperationRows(
  operation: ExplainabilityOperation
): ExplainabilityRow[] {
  const taxonomy = String(
    operation.detected_taxonomy ??
      operation.taxonomy ??
      operation.metadata?.detected_taxonomy ??
      operation.metadata?.taxonomy ??
      ""
  ).toLowerCase();

  const baseRows = getOperationRowsBase(operation);

  if (!taxonomy.includes("implausible")) {
    return baseRows;
  }

  const metadata = operation.metadata ?? {};
  /*
   * Fully Automatic repairs can persist the detector's original value in
   * repair_changes / repair_details rather than detected_outlier_rows.
   * Include those committed row-level traces as detector sources as well.
   * This is deliberately scoped to Implausible Values only.
   */
  const detectorSources: unknown[] = [
    metadata.detected_outlier_rows,
    (operation as any).detected_outlier_rows,
    metadata.detected_implausible_rows,
    metadata.implausible_rows,
    (operation as any).detected_implausible_rows,
    (operation as any).implausible_rows,
    metadata.repair_changes,
    (operation as any).repair_changes,
    metadata.repair_details,
    (operation as any).repair_details,
    metadata.affected_rows_preview,
    operation.affected_rows_preview,
    metadata.repair_rows,
    (operation as any).repair_rows,
    metadata.repaired_rows,
    (operation as any).repaired_rows,
  ];

  const firstPresent = (...values: unknown[]) =>
    values.find(
      (value) => value !== null && value !== undefined && value !== ""
    );

  const rowKey = (row: ExplainabilityRow, fallbackIndex: number) =>
    String(row.row_index ?? row.source_row ?? fallbackIndex);

  const repairedByRow = new Map<string, ExplainabilityRow>();
  baseRows.forEach((row, index) => {
    repairedByRow.set(rowKey(row, index), row);
  });

  const detectedByRow = new Map<string, ExplainabilityRow>();
  detectorSources.forEach((source) => {
    if (!Array.isArray(source)) return;

    source.forEach((item: any, index: number) => {
      if (item === null || item === undefined) return;

      const isObject = typeof item === "object";
      const detectedValue = isObject
        ? firstPresent(
            item.original_value,
            item.before_value,
            item.old_value,
            item.original_outlier_value,
            item.detected_original_value,
            item.detected_value,
            item.outlier_value,
            item.detected_outlier_value,
            item.actual_value,
            item.value_before,
            item.value
          )
        : item;

      if (detectedValue === null || detectedValue === undefined || detectedValue === "") {
        return;
      }

      const indexValue = isObject
        ? firstPresent(
            item.row_index,
            item.source_row,
            item.rowIndex,
            item.index,
            item.row,
            index
          )
        : index;

      const key = String(indexValue);
      const existing = detectedByRow.get(key);

      // Prefer an explicitly named original/detected field over a generic value.
      detectedByRow.set(key, {
        ...(existing ?? {}),
        ...(isObject ? item : {}),
        row_index: indexValue,
        source_row: indexValue,
        original_value: detectedValue,
        before_value: detectedValue,
      });
    });
  });

  if (detectedByRow.size === 0) {
    // Do not display empty generic preview placeholders for Implausible
    // Values. If the detector's original value was not persisted, the UI
    // must not present NULL as though it were the detected outlier.
    return baseRows.filter((row) => {
      const before = firstPresent(
        row.original_value,
        row.before_value,
        row.old_value,
        row.original_outlier_value,
        row.detected_original_value,
        row.detected_value,
        row.outlier_value,
        row.detected_outlier_value
      );
      return before !== null && before !== undefined && before !== "";
    });
  }

  const merged = new Map<string, ExplainabilityRow>();

  // Start with committed repair rows so the applied LLM value remains authoritative.
  repairedByRow.forEach((row, key) => merged.set(key, row));

  detectedByRow.forEach((detectedRow, key) => {
    const repairedRow = merged.get(key) ?? {};
    const repairedValue = firstPresent(
      repairedRow.final_value,
      repairedRow.user_modified_value,
      repairedRow.repaired_value,
      repairedRow.after_value,
      repairedRow.proposed_value,
      repairedRow.replacement_value,
      repairedRow.llm_proposed_value,
      repairedRow.llm_suggested_value,
      repairedRow.suggested_value,
      repairedRow.llm_value,
      detectedRow.final_value,
      detectedRow.repaired_value,
      detectedRow.after_value,
      detectedRow.proposed_value,
      detectedRow.replacement_value,
      detectedRow.llm_proposed_value,
      detectedRow.llm_suggested_value,
      detectedRow.suggested_value,
      detectedRow.llm_value
    );

    merged.set(key, {
      ...detectedRow,
      ...repairedRow,
      row_index: detectedRow.row_index ?? repairedRow.row_index,
      source_row: detectedRow.source_row ?? repairedRow.source_row,
      // Detector evidence is the source of truth for the original value.
      original_value: detectedRow.original_value,
      before_value: detectedRow.before_value,
      // Keep the committed/LLM-suggested value for the after column.
      repaired_value: repairedValue,
      after_value: repairedValue,
    });
  });

  // Implausible-value detection is numeric/clinical outlier detection, so a
  // row with neither an original detected value nor an applied replacement is
  // only an empty preview placeholder, not a meaningful repair record. Remove
  // those placeholders here, and only in this taxonomy-specific branch.
  const isMissingDisplayValue = (value: unknown): boolean =>
    value === null ||
    value === undefined ||
    value === "" ||
    (typeof value === "string" && value.trim().toLowerCase() === "null");

  return Array.from(merged.values()).filter((row) => {
    const before = row.original_value ?? row.before_value;
    const after =
      row.final_value ??
      row.user_modified_value ??
      row.repaired_value ??
      row.after_value ??
      row.proposed_value ??
      row.replacement_value ??
      row.llm_proposed_value ??
      row.llm_suggested_value ??
      row.suggested_value ??
      row.llm_value;

    // The Original Value column must contain the value flagged by the
    // implausible-value detector. Never render an automatic-repair placeholder
    // whose original value is missing, even if an after-value was returned.
    return !isMissingDisplayValue(before) && !isMissingDisplayValue(after);
  });
}

function normalizeEvidenceItems(
  evidence: unknown
): string[] {
  if (
    evidence === undefined ||
    evidence === null ||
    evidence === ""
  ) {
    return [];
  }

  if (Array.isArray(evidence)) {
    return evidence.flatMap((item) =>
      normalizeEvidenceItems(item)
    );
  }

  if (typeof evidence === "object") {
    const object = evidence as Record<string, unknown>;

    const preferred =
      object.reason ??
      object.explanation ??
      object.description ??
      object.detail ??
      object.message;

    if (
      preferred !== undefined &&
      preferred !== evidence
    ) {
      return normalizeEvidenceItems(preferred);
    }

    return Object.entries(object).map(
      ([key, value]) =>
        `${key}: ${formatValue(value)}`
    );
  }

  return [String(evidence)];
}

function extractEvidenceObjects(
  evidence: unknown
): ExplainabilityEvidence[] {
  if (!Array.isArray(evidence)) {
    return [];
  }

  return evidence.filter(
    (item): item is ExplainabilityEvidence =>
      Boolean(item && typeof item === "object")
  );
}

function extractMatchedAttributes(
  evidence: ExplainabilityEvidence
): string[] {
  const value =
    evidence.matched_attributes ??
    evidence.attributes;

  if (Array.isArray(value)) {
    return value.map(String);
  }

  if (value && typeof value === "object") {
    return Object.entries(
      value as Record<string, unknown>
    ).map(
      ([key, item]) =>
        `${key} = ${formatValue(item)}`
    );
  }

  if (typeof value === "string") {
    return [value];
  }

  return [];
}

function getRowIndex(
  row: ExplainabilityRow,
  fallbackIndex: number
): string {
  return String(
    row.row_index ??
      row.source_row ??
      fallbackIndex
  );
}

function getRowOriginalValue(
  row: ExplainabilityRow
): unknown {
  return (
    row.original_value ??
    row.before_value ??
    null
  );
}

function getRowRepairedValue(
  row: ExplainabilityRow
): unknown {
  /* Human modification is the final authoritative value. */
  if (
    row.human_decision === "Modified" ||
    row.repair_source === "Human Reviewer"
  ) {
    return (
      row.user_modified_value ??
      row.final_value ??
      row.repaired_value ??
      row.after_value ??
      null
    );
  }

  return (
    row.final_value ??
    row.repaired_value ??
    row.after_value ??
    row.proposed_value ??
    row.replacement_value ??
    null
  );
}

function getRowReason(
  row: ExplainabilityRow
): string {
  return (
    row.explanation ??
    row.reasoning ??
    ""
  );
}

function getRowEvidence(
  row: ExplainabilityRow
): unknown {
  return (
    row.evidence ??
    row.supporting_evidence ??
    row.evidence_records
  );
}

function deriveEvidenceLevel(
  evidence: ExplainabilityEvidence
): string {
  const relationship = String(
    evidence.relationship ??
      evidence.relation ??
      ""
  ).toLowerCase();

  if (
    relationship.includes("same admission") ||
    relationship.includes("same_admission") ||
    relationship.includes("admission")
  ) {
    return "Same Admission";
  }

  if (
    relationship.includes("same patient") ||
    relationship.includes("same_patient") ||
    relationship.includes("patient")
  ) {
    return "Same Patient";
  }

  if (
    relationship.includes("identifier") ||
    relationship.includes("order") ||
    relationship.includes("linked")
  ) {
    return "Identifier / Linked Record";
  }

  if (
    relationship.includes("temporal") ||
    relationship.includes("time")
  ) {
    return "Temporal Context";
  }

  return relationship
    ? relationship
    : "Supporting Record";
}

/* ==========================================================================
   EVIDENCE PANEL
   ========================================================================== */

function EvidencePanel({
  evidence,
}: {
  evidence: unknown;
}) {
  const objects =
    extractEvidenceObjects(evidence);

  const textItems =
    normalizeEvidenceItems(evidence);

  if (
    objects.length === 0 &&
    textItems.length === 0
  ) {
    return (
      <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50 p-4 text-sm text-slate-500">
        No row-level evidence was recorded for this repair.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {objects.map((item, index) => {
        const attributes =
          extractMatchedAttributes(item);

        const explanation =
          item.reason ??
          item.explanation ??
          item.description ??
          item.detail;

        const sourceRow =
          item.row_index ??
          item.source_row;

        return (
          <div
            key={`evidence-${index}`}
            className="rounded-lg border border-slate-200 bg-white p-4"
          >
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wide text-blue-600">
                  Evidence {index + 1}
                </p>

                <p className="mt-1 text-sm font-semibold text-slate-800">
                  {deriveEvidenceLevel(item)}
                </p>
              </div>

              {sourceRow !== undefined && (
                <span className="rounded-md bg-slate-100 px-2 py-1 text-xs font-medium text-slate-600">
                  Source row {String(sourceRow)}
                </span>
              )}
            </div>

            {attributes.length > 0 && (
              <div className="mt-3 flex flex-wrap gap-2">
                {attributes.map(
                  (attribute, attributeIndex) => (
                    <span
                      key={`attribute-${index}-${attributeIndex}`}
                      className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs text-slate-600"
                    >
                      {attribute}
                    </span>
                  )
                )}
              </div>
            )}

            {explanation && (
              <p className="mt-3 text-sm leading-6 text-slate-600">
                {String(explanation)}
              </p>
            )}

            {(item.supporting_value ?? item.value) !==
              undefined && (
              <div className="mt-3 rounded-md bg-blue-50 px-3 py-2">
                <span className="text-xs font-semibold text-blue-700">
                  Supporting value:{" "}
                </span>

                <span className="text-xs text-slate-700">
                  {formatValue(
                    item.supporting_value ??
                      item.value
                  )}
                </span>
              </div>
            )}
          </div>
        );
      })}

      {objects.length === 0 &&
        textItems.map((item, index) => (
          <div
            key={`evidence-text-${index}`}
            className="rounded-lg border border-slate-200 bg-white p-3 text-sm leading-6 text-slate-600"
          >
            {item}
          </div>
        ))}
    </div>
  );
}

/* ==========================================================================
   ROW-LEVEL REPAIR CARD
   ========================================================================== */

function RepairEvidenceRow({
  row,
  fallbackIndex,
  operation,
}: {
  row: ExplainabilityRow;
  fallbackIndex: number;
  operation: ExplainabilityOperation;
}) {
  const [expanded, setExpanded] =
    useState(false);

  const rowIndex =
    getRowIndex(
      row,
      fallbackIndex
    );

  const originalValue =
    getRowOriginalValue(row);

  const repairedValue =
    getRowRepairedValue(row);

  /*
   * Statistical Mean is presented as a rounded integer in the repair review.
   * Keep Explainability consistent with that committed/displayed value rather
   * than exposing a floating-point precision tail from older repair records.
   * Median, Custom, KNN, and all non-statistical taxonomies keep their
   * recorded values unchanged.
   */
  const taxonomy = String(
    operation.detected_taxonomy ??
      operation.taxonomy ??
      operation.metadata?.detected_taxonomy ??
      operation.metadata?.taxonomy ??
      ""
  ).toLowerCase();

  const statisticalStrategy = String(
    row.repair_strategy ??
      row.replacement_strategy ??
      row.repair_source ??
      operation.metadata?.repair_strategy ??
      operation.metadata?.replacement_strategy ??
      operation.repair_source ??
      ""
  ).toLowerCase();

  const isStatisticalMean =
    taxonomy.includes("statistical anomal") &&
    (
      statisticalStrategy === "mean" ||
      statisticalStrategy.includes("mean replacement")
    );

  const displayedRepairedValue = (() => {
    if (!isStatisticalMean || repairedValue === null || repairedValue === undefined || repairedValue === "") {
      return formatValue(repairedValue);
    }

    const numericValue = Number(repairedValue);
    return Number.isFinite(numericValue)
      ? String(Math.round(numericValue))
      : formatValue(repairedValue);
  })();

  const evidence =
    getRowEvidence(row);

  const reason =
    getRowReason(row) ||
    operation.metadata?.rule ||
    operation.metadata?.reason ||
    operation.reasoning ||
    operation.recommendation ||
    "The repair evidence was recorded for this affected row.";

  const evidenceObjects =
    extractEvidenceObjects(evidence);

  const evidenceLevels =
    Array.from(
      new Set(
        evidenceObjects.map(
          deriveEvidenceLevel
        )
      )
    );

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
      <div className="grid gap-4 p-4 lg:grid-cols-[80px_1fr_1fr_auto] lg:items-center">
        <div>
          <p className="text-xs text-slate-500">
            Row
          </p>

          <p className="mt-1 text-sm font-bold text-slate-800">
            {rowIndex}
          </p>
        </div>

        <div>
          <p className="text-xs text-slate-500">
            Original Value
          </p>

          <p className="mt-1 break-words text-sm font-semibold text-orange-600">
            {formatValue(originalValue)}
          </p>
        </div>

        <div>
          <p className="text-xs text-slate-500">
            Repaired Value
          </p>

          <p className="mt-1 break-words text-sm font-bold text-emerald-700">
            {displayedRepairedValue}
          </p>
        </div>

        <div className="flex justify-end">
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="gap-2"
            onClick={() =>
              setExpanded(
                (value) => !value
              )
            }
          >
            {expanded ? (
              <ChevronDown size={15} />
            ) : (
              <ChevronRight size={15} />
            )}

            {expanded
              ? "Hide Evidence"
              : "View Evidence"}
          </Button>
        </div>
      </div>

      <div className="border-t border-slate-100 bg-slate-50 px-4 py-3">
        <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
          Repair Reason
        </p>

        <p className="mt-1 text-sm leading-6 text-slate-700">
          {reason}
        </p>

        {evidenceLevels.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-2">
            {evidenceLevels.map(
              (level) => (
                <span
                  key={level}
                  className="rounded-full bg-blue-50 px-2.5 py-1 text-xs font-medium text-blue-700"
                >
                  {level}
                </span>
              )
            )}
          </div>
        )}
      </div>

      {expanded && (
        <div className="border-t border-slate-200 p-4">
          <div className="mb-4 flex items-center gap-2">
            <Search
              size={17}
              className="text-blue-600"
            />

            <div>
              <p className="text-sm font-semibold text-slate-800">
                Record-Specific Evidence
              </p>

              <p className="text-xs text-slate-500">
                Evidence associated with this affected record.
              </p>
            </div>
          </div>

          <EvidencePanel
            evidence={evidence}
          />
        </div>
      )}
    </div>
  );
}

/* ==========================================================================
   PAGINATION CONTROLS
   ========================================================================== */

function Pagination({
  currentPage,
  totalPages,
  onPageChange,
}: {
  currentPage: number;
  totalPages: number;
  onPageChange: (page: number) => void;
}) {
  if (totalPages <= 1) {
    return null;
  }

  const pages: Array<number | "ellipsis"> = [];

  if (totalPages <= 7) {
    for (let page = 1; page <= totalPages; page += 1) {
      pages.push(page);
    }
  } else {
    pages.push(1);

    if (currentPage > 4) {
      pages.push("ellipsis");
    }

    const startPage = Math.max(
      2,
      currentPage - 1
    );

    const endPage = Math.min(
      totalPages - 1,
      currentPage + 1
    );

    for (
      let page = startPage;
      page <= endPage;
      page += 1
    ) {
      pages.push(page);
    }

    if (currentPage < totalPages - 3) {
      pages.push("ellipsis");
    }

    pages.push(totalPages);
  }

  return (
    <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={currentPage === 1}
        onClick={() =>
          onPageChange(
            Math.max(1, currentPage - 1)
          )
        }
      >
        Previous
      </Button>

      {pages.map((page, index) =>
        page === "ellipsis" ? (
          <span
            key={`ellipsis-${index}`}
            className="px-2 text-sm text-slate-500"
          >
            …
          </span>
        ) : (
          <Button
            key={page}
            type="button"
            variant={
              currentPage === page
                ? "default"
                : "outline"
            }
            size="sm"
            className="min-w-9"
            onClick={() =>
              onPageChange(page)
            }
          >
            {page}
          </Button>
        )
      )}

      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={
          currentPage === totalPages
        }
        onClick={() =>
          onPageChange(
            Math.min(
              totalPages,
              currentPage + 1
            )
          )
        }
      >
        Next
      </Button>
    </div>
  );
}

/* ==========================================================================
   EXPLAINABILITY PAGE
   ========================================================================== */

export default function Explainability() {
  const navigate = useNavigate();

  const [loading, setLoading] =
    useState(true);

  const [response, setResponse] =
    useState<ExplainabilityResponse | null>(
      null
    );

  const [error, setError] =
    useState("");

  const [currentPage, setCurrentPage] =
    useState(1);

  const [selectedExplainabilityColumn, setSelectedExplainabilityColumn] =
    useState(() => sessionStorage.getItem("selected_primary_column") ?? "");

  useEffect(() => {
    void loadExplainability();
  }, []);

  async function loadExplainability() {
    try {
      setLoading(true);
      setError("");

      const data =
        await getExplainability();

      console.log(
        "Explainability response:",
        data
      );

      setResponse(data ?? null);
    } catch (err) {
      console.error(
        "Explainability loading failed:",
        err
      );

      const storedOperations =
        normalizeStoredOperations(
          readSession(
            REPAIR_OPERATIONS_KEY
          )
        );

      if (storedOperations.length > 0) {
        setResponse({
          dataset_name:
            sessionStorage.getItem(
              DATASET_NAME_KEY
            ) ?? "Uploaded Dataset",
          operations:
            storedOperations,
          repair_operations:
            storedOperations,
        });
      } else {
        setError(
          "Unable to load explainability results."
        );
      }
    } finally {
      setLoading(false);
    }
  }

  const operations =
    useMemo(() => {
      const apiOperations =
        normalizeOperations(
          response
        );

      const sessionOperations =
        normalizeStoredOperations(
          readSession(
            REPAIR_OPERATIONS_KEY
          )
        );

      if (apiOperations.length > 0) {
        return mergeExplainabilityOperations(
          apiOperations,
          sessionOperations
        );
      }

      return sessionOperations;
    }, [response]);

  const datasetName =
    response?.dataset_name ??
    sessionStorage.getItem(
      DATASET_NAME_KEY
    ) ??
    "Uploaded Dataset";

  const availableColumns = useMemo(() => {
    return Array.from(
      new Set(
        operations
          .map((operation) =>
            String(
              operation.selected_column ??
                operation.column ??
                ""
            ).trim()
          )
          .filter(Boolean)
      )
    );
  }, [operations]);

  const preferredColumn =
    response?.selected_column ??
    sessionStorage.getItem("selected_primary_column") ??
    (operations.length > 0
      ? operations[operations.length - 1].selected_column ??
        operations[operations.length - 1].column ??
        ""
      : "");

  const activeExplainabilityColumn =
    selectedExplainabilityColumn &&
    availableColumns.includes(selectedExplainabilityColumn)
      ? selectedExplainabilityColumn
      : availableColumns.includes(preferredColumn)
        ? preferredColumn
        : availableColumns[0] ?? "";

  /*
   * Explainability shows the latest repair run for the selected column only.
   * Earlier runs for the same column remain in backend audit/history and
   * Reports, but they must not be mixed into the current explanation view.
   * This is a presentation-only filter; it does not delete repair history.
   */
  const visibleOperations = useMemo(() => {
    const columnOperations = activeExplainabilityColumn
      ? operations.filter(
          (operation) =>
            String(
              operation.selected_column ?? operation.column ?? ""
            ).trim() === activeExplainabilityColumn
        )
      : operations;

    if (columnOperations.length === 0) {
      return [];
    }

    // Operation arrays are appended in execution order. Keep only the most
    // recent entry so stale attempts for the same column cannot appear here.
    return [columnOperations[columnOperations.length - 1]];
  }, [operations, activeExplainabilityColumn]);

  const successfulOperations =
    visibleOperations.filter(
      (operation) =>
        isSuccessfulStatus(
          operation.repair_status ??
            operation.status
        )
    ).length;

  const totalRepairedRows =
    visibleOperations.reduce(
      (total, operation) => {
        const rawExplicitCount =
          operation.repaired_count ??
          operation.metadata?.affected_rows_count;
        const explicitCount = Number(rawExplicitCount);

        // The repair operation's committed count is authoritative. Evidence
        // must not increase this count merely because proposal/grouping data
        // contains additional candidate rows.
        const operationCount =
          rawExplicitCount !== undefined &&
          rawExplicitCount !== null &&
          Number.isFinite(explicitCount) &&
          explicitCount >= 0
            ? explicitCount
            : getOperationRows(operation).length;

        return total + operationCount;
      },
      0
    );

  const processedColumns =
    new Set(
      visibleOperations
        .map(
          (operation) =>
            operation.selected_column ??
            operation.column
        )
        .filter(Boolean)
    ).size;

  const latestOperation =
    visibleOperations.length > 0
      ? visibleOperations[
          visibleOperations.length - 1
        ]
      : null;

  const latestStatus =
    formatStatus(
      latestOperation?.repair_status ??
        latestOperation?.status
    );

  /*
   * Explainability must display the complete repair session, not only the
   * most recent operation.
   *
   * Fully Automatic and HITL operations are intentionally left untouched:
   * this only combines the already-recorded row-level explainability data
   * for display. No repaired value is changed.
   */
  const allRepairRecords = useMemo(() => {
    const recordsByChange = new Map<string, {
      row: ExplainabilityRow;
      operation: ExplainabilityOperation;
      operationIndex: number;
      rowIndex: number;
    }>();

    visibleOperations.forEach((operation, operationIndex) => {
      const rows = getOperationRows(operation);
      const taxonomy = String(
        operation.detected_taxonomy ??
          operation.taxonomy ??
          operation.metadata?.detected_taxonomy ??
          operation.metadata?.taxonomy ??
          ""
      ).toLowerCase();
      const executionMode = String(
        operation.execution_mode ??
          operation.metadata?.execution_mode ??
          ""
      ).toLowerCase().replace(/[_-]+/g, " ").trim();
      const isFullyAutomatic =
        executionMode === "fully automatic" ||
        executionMode === "automatic";
      const isTemporalTaxonomy =
        taxonomy.includes("temporal") ||
        taxonomy.includes("date") ||
        taxonomy.includes("time");
      const isEmptyRepairValue = (value: unknown) =>
        value === null ||
        value === undefined ||
        (typeof value === "string" &&
          ["", "null", "none", "nan", "nat"].includes(value.trim().toLowerCase()));

      rows.forEach((row, rowIndex) => {
        const rowNumber = getRowIndex(row, rowIndex + 1);
        const beforeValue = row.original_value ?? row.before_value ?? null;
        const afterValue = row.repaired_value ?? row.after_value ?? row.final_value ?? null;

        // In Fully Automatic temporal repairs, backend previews can include
        // synthetic rows with neither an original date nor a proposed date.
        // They are not actual repaired records, so hide only those empty cards.
        // HITL and the first three taxonomies remain completely unchanged.
        if (
          isFullyAutomatic &&
          isTemporalTaxonomy &&
          isEmptyRepairValue(beforeValue) &&
          isEmptyRepairValue(afterValue)
        ) {
          return;
        }

        // A row may appear in multiple operation snapshots for the same
        // column. Show its latest recorded transformation once; retain a
        // separate card when the before/after values are genuinely different.
        const signature = JSON.stringify([
          activeExplainabilityColumn,
          rowNumber,
          beforeValue,
          afterValue,
        ]);

        recordsByChange.set(signature, {
          row,
          operation,
          operationIndex,
          rowIndex,
        });
      });
    });

    return Array.from(recordsByChange.values());
  }, [visibleOperations, activeExplainabilityColumn]);

  const totalRepairRecords =
    allRepairRecords.length;

  const totalPages =
    Math.max(
      1,
      Math.ceil(
        totalRepairRecords /
          RECORDS_PER_PAGE
      )
    );

  const paginatedRows =
    useMemo(() => {
      const startIndex =
        (currentPage - 1) *
        RECORDS_PER_PAGE;

      const endIndex =
        startIndex +
        RECORDS_PER_PAGE;

      return allRepairRecords.slice(
        startIndex,
        endIndex
      );
    }, [
      allRepairRecords,
      currentPage,
    ]);

  useEffect(() => {
    setCurrentPage(1);
  }, [
    operations.length,
    totalRepairRecords,
  ]);

  useEffect(() => {
    if (currentPage > totalPages) {
      setCurrentPage(totalPages);
    }
  }, [
    currentPage,
    totalPages,
  ]);

  if (loading) {
    return (
      <AppLayout>
        <div className="space-y-6">
          <div>
            <p className="text-sm font-semibold text-blue-600">
              Step 7 of 9 • Data Quality Workflow
            </p>

            <h1 className="mt-1 text-3xl font-bold text-slate-900">
              Explainability
            </h1>

            <p className="mt-1 text-sm text-slate-500">
              Understand how each detected data-quality issue
              was classified, routed, repaired, and resolved.
            </p>
          </div>

          <WorkflowProgress current={7} />

          <div className="rounded-xl border border-slate-200 bg-white p-12 text-center shadow-sm">
            <Sparkles
              className="mx-auto mb-4 h-10 w-10 animate-pulse text-blue-600"
            />

            <h2 className="text-lg font-semibold text-slate-800">
              Loading Explainability
            </h2>

            <p className="mt-1 text-sm text-slate-500">
              Preparing the repair decisions and evidence...
            </p>
          </div>
        </div>
      </AppLayout>
    );
  }

  if (
    error &&
    operations.length === 0
  ) {
    return (
      <AppLayout>
        <div className="space-y-6">
          <div>
            <p className="text-sm font-semibold text-blue-600">
              Step 7 of 9 • Data Quality Workflow
            </p>

            <h1 className="mt-1 text-3xl font-bold text-slate-900">
              Explainability
            </h1>

            <p className="mt-1 text-sm text-slate-500">
              Understand how the framework selected and
              executed each repair strategy.
            </p>
          </div>

          <WorkflowProgress current={7} />

          <div className="rounded-xl border border-red-200 bg-red-50 p-6">
            <h2 className="font-semibold text-red-700">
              Unable to Load Explainability
            </h2>

            <p className="mt-1 text-sm text-red-600">
              {error}
            </p>

            <div className="mt-5 flex justify-end">
              <Button
                variant="outline"
                onClick={() =>
                  void loadExplainability()
                }
              >
                Retry
              </Button>
            </div>
          </div>
        </div>
      </AppLayout>
    );
  }

  return (
    <AppLayout>
      <div className="space-y-5">
        {/* ================================================================
            PAGE HEADER
        ================================================================ */}

        <div>
          <p className="text-sm font-semibold text-blue-600">
            Step 7 of 9 • Data Quality Workflow
          </p>

          <h1 className="mt-1 text-3xl font-bold text-slate-900">
            Explainability
          </h1>

          <p className="mt-1 text-sm text-slate-500">
            Understand how each detected data-quality issue
            was classified, routed, repaired, and resolved.
          </p>
        </div>

        {/* ================================================================
            WORKFLOW PROGRESS
        ================================================================ */}

        <WorkflowProgress current={7} />

        {/* ================================================================
            COLUMN-SPECIFIC EXPLAINABILITY FILTER
        ================================================================ */}

        {availableColumns.length > 0 && (
          <section className="flex flex-col gap-2 rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Explainability for selected column
              </h2>
              <p className="mt-1 text-xs text-slate-500">
                The operation table and affected-record evidence below show only the selected column.
              </p>
            </div>
            <select
              aria-label="Select column explainability"
              value={activeExplainabilityColumn}
              onChange={(event) => {
                setSelectedExplainabilityColumn(event.target.value);
                setCurrentPage(1);
              }}
              className="min-w-[220px] rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800 outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
            >
              {availableColumns.map((column) => (
                <option key={column} value={column}>
                  {column}
                </option>
              ))}
            </select>
          </section>
        )}

        {/* ================================================================
            SESSION SUMMARY
        ================================================================ */}

        <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg bg-slate-50 p-4">
              <div className="flex items-center gap-2">
                <Database
                  size={17}
                  className="text-blue-600"
                />

                <span className="text-xs text-slate-500">
                  Dataset
                </span>
              </div>

              <p className="mt-2 truncate text-sm font-bold text-slate-800">
                {datasetName}
              </p>
            </div>

            <div className="rounded-lg bg-slate-50 p-4">
              <div className="flex items-center gap-2">
                <ListChecks
                  size={17}
                  className="text-green-600"
                />

                <span className="text-xs text-slate-500">
                  Columns Processed
                </span>
              </div>

              <p className="mt-2 text-sm font-bold text-slate-800">
                {processedColumns}
              </p>
            </div>

            <div className="rounded-lg bg-slate-50 p-4">
              <div className="flex items-center gap-2">
                <FileCheck2
                  size={17}
                  className="text-blue-600"
                />

                <span className="text-xs text-slate-500">
                  Repairs Completed
                </span>
              </div>

              <p className="mt-2 text-sm font-bold text-slate-800">
                {successfulOperations}
              </p>
            </div>

            <div className="rounded-lg bg-slate-50 p-4">
              <div className="flex items-center gap-2">
                <CheckCircle2
                  size={17}
                  className="text-green-600"
                />

                <span className="text-xs text-slate-500">
                  Rows Repaired
                </span>
              </div>

              <p className="mt-2 text-sm font-bold text-slate-800">
                {totalRepairedRows.toLocaleString()}
              </p>
            </div>
          </div>
        </section>

        {/* ================================================================
            NO OPERATIONS
        ================================================================ */}

        {operations.length === 0 && (
          <section className="rounded-xl border border-slate-200 bg-white p-10 text-center shadow-sm">
            <Info
              size={38}
              className="mx-auto mb-3 text-slate-400"
            />

            <h2 className="text-lg font-semibold text-slate-800">
              No Repair Operations Available
            </h2>

            <p className="mx-auto mt-2 max-w-xl text-sm text-slate-500">
              No completed repair operations are currently
              available for explainability.
            </p>

            <Button
              onClick={() =>
                navigate("/columns")
              }
              className="mt-5 gap-2"
            >
              Return to Column Selection
              <ArrowRight size={16} />
            </Button>
          </section>
        )}

        {/* ================================================================
            REPAIR SESSION EXPLAINABILITY
        ================================================================ */}

        {visibleOperations.length > 0 && (
          <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="mb-4">
              <h2 className="text-base font-bold text-slate-900">
                Repair Session Explainability
              </h2>

              <p className="mt-1 text-xs text-slate-500">
                Showing the latest repair run for the selected column.
                Earlier runs remain available in Audit and Reports.
              </p>
            </div>

            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full min-w-[800px] text-sm">
                <thead className="bg-slate-50">
                  <tr>
                    <th className="px-3 py-3 text-left font-semibold text-slate-600">
                      #
                    </th>

                    <th className="px-3 py-3 text-left font-semibold text-slate-600">
                      Column
                    </th>

                    <th className="px-3 py-3 text-left font-semibold text-slate-600">
                      Repair Method
                    </th>

                    <th className="px-3 py-3 text-left font-semibold text-slate-600">
                      Execution Mode
                    </th>

                    <th className="px-3 py-3 text-left font-semibold text-slate-600">
                      Rows Repaired
                    </th>

                    <th className="px-3 py-3 text-left font-semibold text-slate-600">
                      Status
                    </th>
                  </tr>
                </thead>

                <tbody>
                  {visibleOperations.map(
                    (operation, index) => {
                      const column =
                        operation.selected_column ??
                        operation.column ??
                        "—";

                      const method =
                        operation.recommended_method ??
                        operation.repair_method ??
                        "—";

                      const mode =
                        formatExecutionMode(
                          operation.execution_mode
                        );

                      const status =
                        formatStatus(
                          operation.repair_status ??
                            operation.status
                        );

                      const repaired =
                        operation.repaired_count ??
                        operation.metadata
                          ?.affected_rows_count ??
                        0;

                      return (
                        <tr
                          key={
                            operation.operation_id ??
                            `${column}-${index}`
                          }
                          className="border-t"
                        >
                          <td className="px-3 py-4 text-slate-500">
                            {index + 1}
                          </td>

                          <td className="px-3 py-4 font-semibold text-slate-800">
                            {column}
                          </td>

                          <td className="px-3 py-4 font-semibold text-purple-700">
                            {method}
                          </td>

                          <td className="px-3 py-4 text-slate-700">
                            {mode}
                          </td>

                          <td className="px-3 py-4 font-semibold text-slate-800">
                            {Number(
                              repaired
                            ).toLocaleString()}
                          </td>

                          <td className="px-3 py-4">
                            <span className="inline-flex rounded-full bg-emerald-100 px-2.5 py-1 text-xs font-semibold text-emerald-700">
                              {status}
                            </span>
                          </td>
                        </tr>
                      );
                    }
                  )}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* ================================================================
            AFFECTED RECORDS & REPAIR EVIDENCE
        ================================================================ */}

        {visibleOperations.length > 0 && (
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="mb-4 flex items-center justify-between gap-4">
              <div>
                <h2 className="text-base font-bold text-slate-900">
                  Affected Records & Repair Evidence
                </h2>

                <p className="mt-1 text-xs text-slate-500">
                  Only records from the latest repair run for {activeExplainabilityColumn || "the selected column"} are shown. Earlier runs remain in Audit and Reports.
                </p>
              </div>

              <div className="rounded-lg bg-slate-50 px-3 py-2 text-right">
                <p className="text-xs text-slate-500">
                  Records
                </p>

                <p className="text-sm font-bold text-slate-800">
                  {totalRepairRecords > 0
                    ? totalRepairRecords
                    : totalRepairedRows.toLocaleString()}
                </p>
              </div>
            </div>

            {totalRepairRecords > 0 ? (
              <>
                <div className="space-y-3">
                  {paginatedRows.map(
                    (record, index) => {
                      const absoluteIndex =
                        (currentPage - 1) *
                          RECORDS_PER_PAGE +
                        index;

                      /*
                       * The operation index is part of the key so identical
                       * row numbers from different repair operations are not
                       * collapsed into one visual record.
                       */
                      return (
                        <RepairEvidenceRow
                          key={`operation-${record.operationIndex}-row-${getRowIndex(
                            record.row,
                            record.rowIndex + 1
                          )}-${absoluteIndex}`}
                          row={record.row}
                          fallbackIndex={
                            record.rowIndex + 1
                          }
                          operation={
                            record.operation
                          }
                        />
                      );
                    }
                  )}
                </div>

                <div className="mt-5 flex flex-col items-center gap-2 border-t border-slate-100 pt-4 sm:flex-row sm:justify-between">
                  <p className="text-xs text-slate-500">
                    Showing{" "}
                    <span className="font-semibold text-slate-700">
                      {(currentPage - 1) *
                        RECORDS_PER_PAGE +
                        1}
                    </span>
                    {" "}–{" "}
                    <span className="font-semibold text-slate-700">
                      {Math.min(
                        currentPage *
                          RECORDS_PER_PAGE,
                        totalRepairRecords
                      )}
                    </span>
                    {" "}of{" "}
                    <span className="font-semibold text-slate-700">
                      {totalRepairRecords}
                    </span>
                    {" "}records
                  </p>

                  <Pagination
                    currentPage={
                      currentPage
                    }
                    totalPages={
                      totalPages
                    }
                    onPageChange={
                      setCurrentPage
                    }
                  />
                </div>
              </>
            ) : (
              <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50 p-5">
                <div className="flex items-start gap-3">
                  <Info
                    size={18}
                    className="mt-0.5 shrink-0 text-slate-500"
                  />

                  <div>
                    <p className="text-sm font-semibold text-slate-700">
                      Row-level repair details are not available in the explainability response.
                    </p>

                    <p className="mt-1 text-sm leading-6 text-slate-500">
                      The operation-level explanation is available
                      above. Once row-level evidence is returned by
                      the repair service, each affected record will
                      appear here independently.
                    </p>
                  </div>
                </div>
              </div>
            )}
          </section>
        )}

        {/* ================================================================
            REPAIR OUTCOME
        ================================================================ */}

        {operations.length > 0 && (
          <section className="rounded-xl border border-emerald-100 bg-emerald-50 p-5">
            <div className="flex items-start gap-3">
              <CheckCircle2
                className="mt-0.5 shrink-0 text-emerald-600"
                size={20}
              />

              <div className="flex-1">
                <p className="text-sm font-bold text-emerald-800">
                  Repair Outcome
                </p>

                <p className="mt-1 text-sm leading-6 text-emerald-700">
                  {latestStatus}

                  {Number(
                    totalRepairedRows
                  ) > 0
                    ? ` — ${Number(
                        totalRepairedRows
                      ).toLocaleString()} row${
                        Number(
                          totalRepairedRows
                        ) === 1
                          ? ""
                          : "s"
                      } repaired across the complete repair session.`
                    : "."}
                </p>
              </div>
            </div>
          </section>
        )}

        {/* ================================================================
            NAVIGATION
        ================================================================ */}

        {operations.length > 0 && (
          <div className="flex justify-end pb-4">
            <Button
              onClick={() =>
                navigate("/audit")
              }
              className="gap-2"
            >
              Continue to Audit
              <ArrowRight size={18} />
            </Button>
          </div>
        )}
      </div>
    </AppLayout>
  );
}
