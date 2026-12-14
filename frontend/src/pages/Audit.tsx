import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import {
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Info,
} from "lucide-react";

import AppLayout from "@/components/layout/AppLayout";
import WorkflowProgress from "@/components/workflow/WorkflowProgress";
import { Button } from "@/components/ui/button";
import { getAuditLog } from "@/services/auditService";

/* ==========================================================================
   TYPES
   ========================================================================== */

interface RepairValueRecord {
  row_index?: number | string;
  rowIndex?: number | string;
  index?: number | string;

  original_value?: unknown;
  before_value?: unknown;
  old_value?: unknown;

  repaired_value?: unknown;
  replacement_value?: unknown;
  after_value?: unknown;
  new_value?: unknown;

  /* Human-in-the-Loop trace fields. */
  llm_proposed_value?: unknown;
  user_modified_value?: unknown;
  final_value?: unknown;
  human_decision?: string;
  repair_source?: string;

  column?: string;
  selected_column?: string;
  change?: string;

  affected_rows?: unknown[];

  [key: string]: unknown;
}

interface AuditMetadata {
  repair_run_id?: string;
  operation_id?: string;

  column?: string;
  selected_column?: string;

  taxonomy?: string;
  detected_taxonomy?: string;

  repair_method?: string;
  recommended_method?: string;

  execution_mode?: string;

  replacement_value?: unknown;
  before_value?: unknown;
  after_value?: unknown;

  /* Actual selected/applied replacement value */
  user_value?: unknown;
  final_replacement_value?: unknown;

  /* Statistical Anomaly repair metadata */
  repair_strategy?: string;
  mean_replacement_value?: unknown;
  median_replacement_value?: unknown;
  replacement_candidates?: {
    mean?: unknown;
    median?: unknown;
    custom?: unknown;
    [key: string]: unknown;
  };

  before_values?: unknown[];
  after_values?: unknown[];
  original_values?: unknown[];
  repaired_values?: unknown[];
  replacement_values?: unknown[];

  repair_details?: RepairValueRecord[];
  affected_rows?: RepairValueRecord[];
  changes?: RepairValueRecord[];
  repair_changes?: RepairValueRecord[];
  repaired_rows?: RepairValueRecord[];
  affected_rows_preview?: RepairValueRecord[];

  /* Authoritative row-level HITL trace. */
  final_repair_values?: RepairValueRecord[];
  before_values_by_row?: Record<string, unknown>;
  final_values_by_row?: Record<string, unknown>;
  llm_proposed_values?: Record<string, unknown>;
  user_modified_value?: unknown;
  human_decision?: string;

  original_missing_values?: number;
  repaired_count?: number;

  repair_source?: string;

  execution_time?: string | number;
  execution_time_seconds?: number;

  timestamp?: string;
  framework_version?: string;

  status?: string;
  repair_status?: string;

  [key: string]: unknown;
}

interface AuditEntry {
  operation_id?: string;
  repair_run_id?: string;

  timestamp?: string;

  column?: string;
  selected_column?: string;

  taxonomy?: string;
  detected_taxonomy?: string;

  repair_method?: string;
  recommended_method?: string;

  execution_mode?: string;

  repaired_count?: number;

  status?: string;
  repair_status?: string;

  before_value?: unknown;
  after_value?: unknown;

  /* Human-in-the-Loop final decision metadata. */
  user_modified_value?: unknown;
  final_value?: unknown;
  human_decision?: string;
  repair_source?: string;
  final_repair_values?: RepairValueRecord[];

  /* Statistical Anomaly repair metadata */
  repair_strategy?: string;
  mean_replacement_value?: unknown;
  median_replacement_value?: unknown;
  replacement_candidates?: {
    mean?: unknown;
    median?: unknown;
    custom?: unknown;
    [key: string]: unknown;
  };

  before_values?: unknown[];
  after_values?: unknown[];
  original_values?: unknown[];
  repaired_values?: unknown[];
  replacement_values?: unknown[];

  repair_details?: RepairValueRecord[];
  affected_rows?: RepairValueRecord[];
  changes?: RepairValueRecord[];
  repair_changes?: RepairValueRecord[];
  repaired_rows?: RepairValueRecord[];
  affected_rows_preview?: RepairValueRecord[];

  metadata?: AuditMetadata;

  [key: string]: unknown;
}

/* ==========================================================================
   STORAGE
   ========================================================================== */

const DATASET_NAME_KEY = "dataset_name";
const REPAIR_OPERATIONS_KEY = "repair_operations";

/* ==========================================================================
   BASIC HELPERS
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

function normalizeText(value: unknown): string {
  return String(value ?? "")
    .trim()
    .toLowerCase();
}

function normalizeComparableValue(value: unknown): string {
  if (value === null || value === undefined) {
    return "null";
  }

  if (typeof value === "object") {
    try {
      return JSON.stringify(value);
    } catch {
      return String(value);
    }
  }

  return String(value).trim();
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
    return "Unknown";
  }

  const normalized = status.toLowerCase().trim();

  if (
    normalized === "success" ||
    normalized === "successful" ||
    normalized === "completed" ||
    normalized === "approved"
  ) {
    return "Successful";
  }

  return status;
}

function formatTimestamp(value?: string): string {
  if (!value) {
    return "—";
  }

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleString();
}

function formatExecutionTime(
  value?: string | number
): string {
  if (
    value === undefined ||
    value === null ||
    value === ""
  ) {
    return "—";
  }

  if (typeof value === "number") {
    return `${value.toFixed(2)}s`;
  }

  return String(value);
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

function firstDefinedArray<T = unknown>(
  ...values: unknown[]
): T[] {
  for (const value of values) {
    if (Array.isArray(value) && value.length > 0) {
      return value as T[];
    }
  }

  return [];
}

/* ==========================================================================
   BACKEND NORMALIZATION
   ========================================================================== */

function normalizeAuditEntries(
  response: any
): AuditEntry[] {
  if (Array.isArray(response)) {
    return response as AuditEntry[];
  }

  if (
    response &&
    Array.isArray(response.audit_log)
  ) {
    return response.audit_log as AuditEntry[];
  }

  if (
    response &&
    Array.isArray(response.entries)
  ) {
    return response.entries as AuditEntry[];
  }

  if (
    response &&
    Array.isArray(response.operations)
  ) {
    return response.operations as AuditEntry[];
  }

  if (response?.audit) {
    if (Array.isArray(response.audit)) {
      return response.audit as AuditEntry[];
    }

    if (
      Array.isArray(response.audit.entries)
    ) {
      return response.audit.entries as AuditEntry[];
    }

    if (
      Array.isArray(response.audit.operations)
    ) {
      return response.audit.operations as AuditEntry[];
    }

    if (
      Array.isArray(response.audit.audit_log)
    ) {
      return response.audit.audit_log as AuditEntry[];
    }
  }

  return [];
}

/* ==========================================================================
   SESSION OPERATION NORMALIZATION
   ========================================================================== */

function convertSessionOperations(
  operations: any[]
): AuditEntry[] {
  return operations.map((operation) => ({
    ...operation,

    operation_id:
      operation.operation_id ??
      operation.metadata?.operation_id,

    repair_run_id:
      operation.repair_run_id ??
      operation.metadata?.repair_run_id,

    timestamp:
      operation.timestamp ??
      operation.metadata?.timestamp,

    column:
      operation.column ??
      operation.selected_column ??
      operation.metadata?.column,

    selected_column:
      operation.selected_column ??
      operation.column ??
      operation.metadata?.selected_column ??
      operation.metadata?.column,

    taxonomy:
      operation.taxonomy ??
      operation.detected_taxonomy ??
      operation.metadata?.taxonomy ??
      operation.metadata?.detected_taxonomy,

    detected_taxonomy:
      operation.detected_taxonomy ??
      operation.taxonomy ??
      operation.metadata?.detected_taxonomy ??
      operation.metadata?.taxonomy,

    repair_method:
      operation.repair_method ??
      operation.recommended_method ??
      operation.metadata?.repair_method ??
      operation.metadata?.recommended_method,

    recommended_method:
      operation.recommended_method ??
      operation.repair_method ??
      operation.metadata?.recommended_method ??
      operation.metadata?.repair_method,

    execution_mode:
      operation.execution_mode ??
      operation.metadata?.execution_mode,

    repaired_count:
      operation.repaired_count ??
      operation.metadata?.repaired_count,

    status:
      operation.status ??
      operation.repair_status ??
      operation.metadata?.status ??
      operation.metadata?.repair_status,

    repair_status:
      operation.repair_status ??
      operation.status ??
      operation.metadata?.repair_status ??
      operation.metadata?.status,

    before_value:
      operation.before_value ??
      operation.metadata?.before_value,

    after_value:
      operation.after_value ??
      operation.metadata?.after_value,

    user_modified_value:
      operation.user_modified_value ??
      operation.metadata?.user_modified_value,

    final_value:
      operation.final_value ??
      operation.metadata?.final_value,

    human_decision:
      operation.human_decision ??
      operation.metadata?.human_decision,

    repair_source:
      operation.repair_source ??
      operation.metadata?.repair_source,

    final_repair_values:
      operation.final_repair_values ??
      operation.metadata?.final_repair_values,

    user_value:
      operation.user_value ??
      operation.metadata?.user_value,

    final_replacement_value:
      operation.final_replacement_value ??
      operation.metadata?.final_replacement_value,

    repair_strategy:
      operation.repair_strategy ??
      operation.metadata?.repair_strategy,

    mean_replacement_value:
      operation.mean_replacement_value ??
      operation.metadata?.mean_replacement_value,

    median_replacement_value:
      operation.median_replacement_value ??
      operation.metadata?.median_replacement_value,

    replacement_candidates:
      operation.replacement_candidates ??
      operation.metadata?.replacement_candidates,

    before_values:
      operation.before_values ??
      operation.metadata?.before_values,

    after_values:
      operation.after_values ??
      operation.metadata?.after_values,

    original_values:
      operation.original_values ??
      operation.metadata?.original_values,

    repaired_values:
      operation.repaired_values ??
      operation.metadata?.repaired_values,

    replacement_values:
      operation.replacement_values ??
      operation.metadata?.replacement_values,

    repair_details:
      operation.repair_details ??
      operation.metadata?.repair_details,

    affected_rows:
      operation.affected_rows ??
      operation.metadata?.affected_rows,

    changes:
      operation.changes ??
      operation.metadata?.changes,

    repair_changes:
      operation.repair_changes ??
      operation.metadata?.repair_changes,

    repaired_rows:
      operation.repaired_rows ??
      operation.metadata?.repaired_rows,

    affected_rows_preview:
      operation.affected_rows_preview ??
      operation.metadata?.affected_rows_preview,

    metadata: operation.metadata,
  }));
}

/* ==========================================================================
   REPAIR VALUE EXTRACTION
   ========================================================================== */

function getRepairValueRecords(
  entry: AuditEntry
): RepairValueRecord[] {
  const metadata = entry.metadata;

  /*
   * Statistical repairs carry the complete dataframe-diff preview in
   * affected_rows_preview. Prefer it over the legacy scalar before/after
   * fields so the Audit layer records every changed row.
   */
  if (isStatisticalAnomalyEntry(entry)) {
    /*
     * Statistical repair responses can contain a preview whose
     * original_value is null while the real detected values are stored
     * separately in before_values/original_values or repair detail records.
     * Merge those sources by row number first, then by array position.
     * The preview remains the source of row identity and repaired values.
     */
    const statisticalPreview =
      firstDefinedArray<RepairValueRecord>(
        entry.affected_rows_preview,
        metadata?.affected_rows_preview
      );

    const detailSources = [
      ...firstDefinedArray<RepairValueRecord>(
        entry.repair_details,
        metadata?.repair_details
      ),
      ...firstDefinedArray<RepairValueRecord>(
        entry.repair_changes,
        metadata?.repair_changes
      ),
      ...firstDefinedArray<RepairValueRecord>(
        entry.changes,
        metadata?.changes
      ),
      ...firstDefinedArray<RepairValueRecord>(
        entry.affected_rows,
        metadata?.affected_rows
      ),
      ...firstDefinedArray<RepairValueRecord>(
        entry.repaired_rows,
        metadata?.repaired_rows
      ),
      ...firstDefinedArray<RepairValueRecord>(
        (entry as any).detected_outlier_rows,
        (metadata as any)?.detected_outlier_rows,
        (entry as any).outlier_rows,
        (metadata as any)?.outlier_rows
      ),
    ];

    const beforeValues = firstDefinedArray(
      entry.before_values,
      entry.original_values,
      metadata?.before_values,
      metadata?.original_values,
      (entry as any).outlier_values,
      (metadata as any)?.outlier_values,
      (entry as any).detected_outlier_values,
      (metadata as any)?.detected_outlier_values,
      (entry as any).outlier_values,
      (metadata as any)?.outlier_values
    );

    const detailsByRow = new Map<string, RepairValueRecord>();
    detailSources.forEach((detail, index) => {
      const rowKey = String(
        detail.row_index ?? detail.rowIndex ?? detail.index ?? index + 1
      );
      detailsByRow.set(rowKey, detail);
    });

    const normalizeStatisticalRecord = (
      record: RepairValueRecord,
      index: number
    ): RepairValueRecord => {
      const rowIndex =
        record.row_index ??
        record.rowIndex ??
        record.index ??
        index + 1;

      const matchingDetail = detailsByRow.get(String(rowIndex));
      const detailBefore =
        matchingDetail?.original_value ??
        matchingDetail?.before_value ??
        matchingDetail?.old_value ??
        (matchingDetail as any)?.outlier_value ??
        (matchingDetail as any)?.detected_value ??
        (matchingDetail as any)?.original_outlier_value ??
        (matchingDetail as any)?.value;

      const previewBefore =
        record.original_value ??
        record.before_value ??
        record.old_value ??
        (record as any).outlier_value ??
        (record as any).detected_value ??
        (record as any).original_outlier_value ??
        (record as any).value;

      const arrayBefore = beforeValues[index];

      const repairedValue =
        record.repaired_value ??
        record.final_value ??
        record.after_value ??
        record.replacement_value ??
        record.new_value ??
        matchingDetail?.final_value ??
        matchingDetail?.user_modified_value ??
        matchingDetail?.repaired_value ??
        matchingDetail?.after_value ??
        matchingDetail?.replacement_value ??
        matchingDetail?.new_value;

      return {
        ...record,
        row_index: rowIndex,
        original_value:
          previewBefore !== undefined && previewBefore !== null
            ? previewBefore
            : detailBefore !== undefined && detailBefore !== null
              ? detailBefore
              : arrayBefore,
        repaired_value: repairedValue,
      };
    };

    if (statisticalPreview.length > 0) {
      return statisticalPreview.map(normalizeStatisticalRecord);
    }

    /*
     * Some audit API versions omit affected_rows_preview entirely but
     * retain row-level repair details. Use those before falling back to
     * the generic extraction paths below.
     */
    if (detailSources.length > 0) {
      return detailSources.map((record, index) =>
        normalizeStatisticalRecord(record, index)
      );
    }
  }

  /*
   * ------------------------------------------------------------------------
   * STEP 0 — AUTHORITATIVE HUMAN-IN-THE-LOOP TRACE
   *
   * `final_repair_values` is the completed row-level trace. It can contain
   * the original value, the LLM proposal, the human decision, the human
   * modification, and the final value. When present, the final value must
   * be used for the Audit "After Repair" column.
   * ------------------------------------------------------------------------
   */
  const finalTrace = firstDefinedArray<RepairValueRecord>(
    entry.final_repair_values,
    metadata?.final_repair_values
  );

  if (finalTrace.length > 0) {
    return finalTrace.map((record, index) => ({
      ...record,
      row_index:
        record.row_index ??
        record.rowIndex ??
        record.index ??
        index + 1,
      original_value:
        record.original_value ??
        record.before_value ??
        record.old_value,
      repaired_value:
        record.final_value ??
        record.user_modified_value ??
        record.repaired_value ??
        record.after_value ??
        record.replacement_value ??
        record.new_value,
    }));
  }

  /*
   * ------------------------------------------------------------------------
   * STEP 1
   *
   * Prefer actual row-level records because these contain the real
   * row numbers supplied by the repair engine.
   * ------------------------------------------------------------------------
   */

  const detailRecords =
    firstDefinedArray<RepairValueRecord>(
      entry.repair_details,
      entry.affected_rows,
      entry.changes,
      entry.repair_changes,
      entry.repaired_rows,
      metadata?.repair_details,
      metadata?.affected_rows,
      metadata?.changes,
      metadata?.repair_changes,
      metadata?.repaired_rows
    );

  if (detailRecords.length > 0) {
    const expanded: RepairValueRecord[] = [];

    detailRecords.forEach(
      (record, detailIndex) => {
        const affectedRows = Array.isArray(
          record.affected_rows
        )
          ? record.affected_rows
          : [];

        /*
         * Nested affected_rows.
         */
        if (affectedRows.length > 0) {
          affectedRows.forEach(
            (
              row: any,
              rowIndex: number
            ) => {
              const rowObject =
                row &&
                typeof row === "object"
                  ? row
                  : {};

              expanded.push({
                ...record,

                row_index:
                  rowObject.row_index ??
                  rowObject.rowIndex ??
                  rowObject.index ??
                  (typeof row === "number" ||
                  typeof row === "string"
                    ? row
                    : rowIndex + 1),

                original_value:
                  rowObject.original_value ??
                  rowObject.before_value ??
                  rowObject.old_value ??
                  record.original_value ??
                  record.before_value ??
                  record.old_value,

                repaired_value:
                  rowObject.final_value ??
                  rowObject.user_modified_value ??
                  rowObject.repaired_value ??
                  rowObject.replacement_value ??
                  rowObject.after_value ??
                  rowObject.new_value ??
                  record.final_value ??
                  record.user_modified_value ??
                  record.repaired_value ??
                  record.replacement_value ??
                  record.after_value ??
                  record.new_value,
              });
            }
          );

          return;
        }

        /*
         * Normal row-level record.
         */
        expanded.push({
          ...record,

          row_index:
            record.row_index ??
            record.rowIndex ??
            record.index ??
            detailIndex + 1,

          original_value:
            record.original_value ??
            record.before_value ??
            record.old_value,

          repaired_value:
            record.final_value ??
            record.user_modified_value ??
            record.repaired_value ??
            record.replacement_value ??
            record.after_value ??
            record.new_value,
        });
      }
    );

    return expanded;
  }

  /*
   * ------------------------------------------------------------------------
   * STEP 2
   *
   * Parallel before/after arrays.
   *
   * We intentionally display EVERY element.
   * ------------------------------------------------------------------------
   */

  const beforeValues = firstDefinedArray(
    entry.before_values,
    entry.original_values,
    metadata?.before_values,
    metadata?.original_values
  );

  const afterValues = firstDefinedArray(
    entry.after_values,
    entry.repaired_values,
    entry.replacement_values,
    metadata?.after_values,
    metadata?.repaired_values,
    metadata?.replacement_values
  );

  const arrayCount = Math.max(
    beforeValues.length,
    afterValues.length
  );

  if (arrayCount > 0) {
    return Array.from(
      { length: arrayCount },
      (_, index) => ({
        row_index: index + 1,

        original_value:
          beforeValues[index],

        repaired_value:
          afterValues[index],
      })
    );
  }

  /*
   * ------------------------------------------------------------------------
   * STEP 3
   *
   * Old scalar format.
   * ------------------------------------------------------------------------
   */

  const hasBefore =
    entry.before_value !== undefined ||
    metadata?.before_value !== undefined;

  const hasAfter =
    entry.after_value !== undefined ||
    metadata?.after_value !== undefined ||
    metadata?.replacement_value !== undefined;

  if (hasBefore || hasAfter) {
    return [
      {
        row_index: 1,

        original_value:
          entry.before_value ??
          metadata?.before_value,

        repaired_value:
          entry.after_value ??
          metadata?.after_value ??
          metadata?.replacement_value,
      },
    ];
  }

  return [];
}

/* ==========================================================================
   CANONICAL REPAIR VALUE SIGNATURE
   ========================================================================== */

/*
 * This signature represents the ACTUAL repair content.
 *
 * Example:
 *
 * row 12 : NULL -> Heparin
 * row 18 : NULL -> Insulin
 *
 * becomes:
 *
 * 12::NULL::Heparin||18::NULL::Insulin
 *
 * Therefore two records with different IDs but exactly the same repair
 * content receive the same signature.
 */

function canonicalRepairValues(
  entry: AuditEntry
): string {
  const values =
    getRepairValueRecords(entry);

  return values
    .map((value) => {
      const rowNumber =
        value.row_index ??
        value.rowIndex ??
        value.index ??
        "";

      const before =
        normalizeComparableValue(
          value.original_value
        );

      const after =
        normalizeComparableValue(
          value.repaired_value
        );

      return [
        String(rowNumber).trim(),
        before,
        after,
      ].join("::");
    })
    .join("||");
}

/* ==========================================================================
   OPERATION CONTENT FINGERPRINT
   ========================================================================== */

/*
 * IMPORTANT:
 *
 * operation_id and repair_run_id are deliberately NOT used here.
 *
 * They identify records, but they do not prove that two records represent
 * different repairs.
 *
 * The actual repair content is what determines duplication.
 */

function getOperationContentFingerprint(
  entry: AuditEntry
): string {
  const column =
    normalizeText(
      entry.column ??
        entry.selected_column ??
        entry.metadata?.column ??
        entry.metadata?.selected_column
    );

  const taxonomy =
    normalizeText(
      entry.taxonomy ??
        entry.detected_taxonomy ??
        entry.metadata?.taxonomy ??
        entry.metadata?.detected_taxonomy
    );

  const method =
    normalizeText(
      entry.repair_method ??
        entry.recommended_method ??
        entry.metadata?.repair_method ??
        entry.metadata?.recommended_method
    );

  const mode =
    normalizeText(
      entry.execution_mode ??
        entry.metadata?.execution_mode
    );

  const values =
    canonicalRepairValues(entry);

  /*
   * repaired_count is included only when there are no row/value records.
   *
   * If actual repair values exist, those are much more reliable.
   */
  const repairedCount =
    values.length === 0
      ? String(
          entry.repaired_count ??
            entry.metadata?.repaired_count ??
            ""
        )
      : "";

  return [
    column,
    taxonomy,
    method,
    mode,
    repairedCount,
    values,
  ].join("|");
}

/* ==========================================================================
   SAME OPERATION CHECK
   ========================================================================== */

/*
 * Determines whether two audit entries represent the same actual repair.
 *
 * This handles:
 *
 * backend copy + session copy
 * backend duplicate + backend duplicate
 * different IDs containing the exact same repair
 *
 * while preserving:
 *
 * medication repair != age repair
 * first medication repair != second different medication repair
 */

function areSameActualOperation(
  first: AuditEntry,
  second: AuditEntry
): boolean {
  /* Backend and session copies may differ after a human edits an LLM
   * proposal. The operation identifiers are authoritative in that case. */
  const firstOperationId =
    first.operation_id ?? first.metadata?.operation_id;
  const secondOperationId =
    second.operation_id ?? second.metadata?.operation_id;

  if (
    firstOperationId &&
    secondOperationId &&
    String(firstOperationId) === String(secondOperationId)
  ) {
    return true;
  }

  const firstRunId =
    first.repair_run_id ?? first.metadata?.repair_run_id;
  const secondRunId =
    second.repair_run_id ?? second.metadata?.repair_run_id;

  if (
    firstRunId &&
    secondRunId &&
    String(firstRunId) === String(secondRunId)
  ) {
    return true;
  }

  const firstFingerprint =
    getOperationContentFingerprint(first);

  const secondFingerprint =
    getOperationContentFingerprint(second);

  if (
    firstFingerprint !== secondFingerprint
  ) {
    return false;
  }

  /*
   * If there is actual row/value information,
   * the fingerprint above is enough.
   */
  const firstValues =
    getRepairValueRecords(first);

  const secondValues =
    getRepairValueRecords(second);

  if (
    firstValues.length > 0 ||
    secondValues.length > 0
  ) {
    return (
      canonicalRepairValues(first) ===
      canonicalRepairValues(second)
    );
  }

  /*
   * For records without values, compare the important
   * operation metadata as well.
   */
  return true;
}

/* ==========================================================================
   EMPTY HUMAN-IN-THE-LOOP PLACEHOLDER
   ========================================================================== */

/*
 * Removes fake placeholder entries such as:
 *
 * Human-in-the-Loop
 * Rows Repaired: 0
 * Before: NULL
 * After: NULL
 *
 * These should not appear when the user actually used automatic repair.
 */

function isEmptyHumanPlaceholder(
  entry: AuditEntry
): boolean {
  const mode =
    normalizeText(
      entry.execution_mode ??
        entry.metadata?.execution_mode
    );

  const repairedCount =
    Number(
      entry.repaired_count ??
        entry.metadata?.repaired_count ??
        0
    );

  const values =
    getRepairValueRecords(entry);

  const isHuman =
    mode === "human" ||
    mode === "human-in-the-loop" ||
    mode === "human in the loop";

  if (!isHuman) {
    return false;
  }

  if (repairedCount !== 0) {
    return false;
  }

  /*
   * A human entry with no actual change is just a placeholder.
   */
  const hasRealChange =
    values.some((value) => {
      const before =
        normalizeComparableValue(
          value.original_value
        );

      const after =
        normalizeComparableValue(
          value.repaired_value
        );

      return (
        before !== "null" ||
        after !== "null"
      );
    });

  return !hasRealChange;
}

/* ==========================================================================
   MERGE TWO IDENTICAL REPRESENTATIONS
   ========================================================================== */

function mergeTwoEntries(
  first: AuditEntry,
  second: AuditEntry
): AuditEntry {
  const firstValues =
    getRepairValueRecords(first);

  const secondValues =
    getRepairValueRecords(second);

  /*
   * Prefer an entry that contains an explicit human modification over a
   * stale proposal-only representation. This matters for Unit Inconsistency
   * HITL because the session copy can contain all 20 LLM proposals while the
   * backend audit entry contains the authoritative human-reviewed values.
   */
  const firstHasHumanModification =
    Boolean(
      first.user_modified_value !== undefined &&
        first.user_modified_value !== null
    ) ||
    first.metadata?.user_modified_value !== undefined ||
    Array.isArray(first.metadata?.final_repair_values) &&
    first.metadata.final_repair_values.some(
      (item: any) =>
        item?.human_decision === "Modified" ||
        item?.user_modified_value !== undefined
    );

  const secondHasHumanModification =
    Boolean(
      second.user_modified_value !== undefined &&
        second.user_modified_value !== null
    ) ||
    second.metadata?.user_modified_value !== undefined ||
    Array.isArray(second.metadata?.final_repair_values) &&
    second.metadata.final_repair_values.some(
      (item: any) =>
        item?.human_decision === "Modified" ||
        item?.user_modified_value !== undefined
    );

  const countMeaningfulOriginals = (records: RepairValueRecord[]) =>
    records.filter((record) => {
      const value =
        record.original_value ??
        record.before_value ??
        record.old_value ??
        (record as any).outlier_value ??
        (record as any).detected_value ??
        (record as any).original_outlier_value ??
        (record as any).value;
      return value !== undefined && value !== null && value !== "";
    }).length;

  const firstOriginalCount = countMeaningfulOriginals(firstValues);
  const secondOriginalCount = countMeaningfulOriginals(secondValues);

  // Prefer the representation that actually contains the original detected
  // values, even when both backend and session copies contain the same rows.
  const preferred =
    firstHasHumanModification && !secondHasHumanModification
      ? first
      : secondHasHumanModification && !firstHasHumanModification
        ? second
        : secondOriginalCount > firstOriginalCount
          ? second
          : firstOriginalCount > secondOriginalCount
            ? first
            : secondValues.length > firstValues.length
              ? second
              : first;

  const fallback =
    preferred === first
      ? second
      : first;

  return {
    ...fallback,
    ...preferred,

    operation_id:
      preferred.operation_id ??
      fallback.operation_id,

    repair_run_id:
      preferred.repair_run_id ??
      fallback.repair_run_id,

    timestamp:
      preferred.timestamp ??
      fallback.timestamp,

    column:
      preferred.column ??
      fallback.column,

    selected_column:
      preferred.selected_column ??
      fallback.selected_column,

    taxonomy:
      preferred.taxonomy ??
      fallback.taxonomy,

    detected_taxonomy:
      preferred.detected_taxonomy ??
      fallback.detected_taxonomy,

    repair_method:
      preferred.repair_method ??
      fallback.repair_method,

    recommended_method:
      preferred.recommended_method ??
      fallback.recommended_method,

    execution_mode:
      preferred.execution_mode ??
      fallback.execution_mode,

    repaired_count:
      preferred.repaired_count ??
      fallback.repaired_count,

    status:
      preferred.status ??
      fallback.status,

    repair_status:
      preferred.repair_status ??
      fallback.repair_status,

    before_value:
      preferred.before_value ??
      fallback.before_value,

    after_value:
      preferred.after_value ??
      fallback.after_value,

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

    user_value:
      preferred.user_value ??
      fallback.user_value ??
      preferred.metadata?.user_value ??
      fallback.metadata?.user_value,

    final_replacement_value:
      preferred.final_replacement_value ??
      fallback.final_replacement_value ??
      preferred.metadata?.final_replacement_value ??
      fallback.metadata?.final_replacement_value,

    repair_strategy:
      preferred.repair_strategy ??
      fallback.repair_strategy ??
      preferred.metadata?.repair_strategy ??
      fallback.metadata?.repair_strategy,

    mean_replacement_value:
      preferred.mean_replacement_value ??
      fallback.mean_replacement_value ??
      preferred.metadata?.mean_replacement_value ??
      fallback.metadata?.mean_replacement_value,

    median_replacement_value:
      preferred.median_replacement_value ??
      fallback.median_replacement_value ??
      preferred.metadata?.median_replacement_value ??
      fallback.metadata?.median_replacement_value,

    replacement_candidates:
      preferred.replacement_candidates ??
      fallback.replacement_candidates ??
      preferred.metadata?.replacement_candidates ??
      fallback.metadata?.replacement_candidates,

    before_values:
      preferred.before_values ??
      fallback.before_values,

    after_values:
      preferred.after_values ??
      fallback.after_values,

    original_values:
      preferred.original_values ??
      fallback.original_values,

    repaired_values:
      preferred.repaired_values ??
      fallback.repaired_values,

    replacement_values:
      preferred.replacement_values ??
      fallback.replacement_values,

    repair_details:
      preferred.repair_details ??
      fallback.repair_details,

    affected_rows:
      preferred.affected_rows ??
      fallback.affected_rows,

    changes:
      preferred.changes ??
      fallback.changes,

    repair_changes:
      preferred.repair_changes ??
      fallback.repair_changes,

    repaired_rows:
      preferred.repaired_rows ??
      fallback.repaired_rows,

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
      affected_rows_preview:
        preferred.metadata?.affected_rows_preview ??
        fallback.metadata?.affected_rows_preview,
      detected_outlier_rows:
        preferred.metadata?.detected_outlier_rows ??
        fallback.metadata?.detected_outlier_rows,
      before_values:
        preferred.metadata?.before_values ??
        fallback.metadata?.before_values,
      original_values:
        preferred.metadata?.original_values ??
        fallback.metadata?.original_values,
      outlier_values:
        preferred.metadata?.outlier_values ??
        fallback.metadata?.outlier_values,
      detected_outlier_values:
        preferred.metadata?.detected_outlier_values ??
        fallback.metadata?.detected_outlier_values,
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

/* ==========================================================================
   MERGE AUDIT HISTORY
   ========================================================================== */

/*
 * THIS IS THE MAIN DUPLICATE FIX.
 *
 * We do NOT create the Map key from operation_id.
 *
 * Instead, every incoming entry is compared against the already collected
 * operations using the ACTUAL CONTENT of the repair.
 *
 * Therefore:
 *
 * Same column
 * + same taxonomy
 * + same method
 * + same mode
 * + same row numbers
 * + same before values
 * + same after values
 *
 * = ONE audit operation.
 *
 * Different column or different repair content
 * = separate operation.
 */

function mergeAuditHistory(
  backendEntries: AuditEntry[],
  sessionEntries: AuditEntry[]
): AuditEntry[] {
  const cleanedBackend =
    backendEntries.filter(
      (entry) =>
        !isEmptyHumanPlaceholder(entry)
    );

  const cleanedSession =
    sessionEntries.filter(
      (entry) =>
        !isEmptyHumanPlaceholder(entry)
    );

  /*
   * Backend is loaded first because it is the primary audit source.
   */
  const result: AuditEntry[] = [];

  /*
   * Add backend operations.
   */
  for (const entry of cleanedBackend) {
    const duplicateIndex =
      result.findIndex((existing) =>
        areSameActualOperation(
          existing,
          entry
        )
      );

    if (duplicateIndex === -1) {
      result.push(entry);
    } else {
      result[duplicateIndex] =
        mergeTwoEntries(
          result[duplicateIndex],
          entry
        );
    }
  }

  /*
   * Add session operations only if they represent a genuinely
   * different actual repair.
   */
  for (const entry of cleanedSession) {
    const duplicateIndex =
      result.findIndex((existing) =>
        areSameActualOperation(
          existing,
          entry
        )
      );

    if (duplicateIndex === -1) {
      result.push(entry);
    } else {
      /*
       * Same actual repair already exists.
       *
       * Enrich the existing entry instead of creating another card.
       */
      result[duplicateIndex] =
        mergeTwoEntries(
          result[duplicateIndex],
          entry
        );
    }
  }

  /*
   * Sort by timestamp.
   */
  return result.sort((a, b) => {
    const aTimestamp =
      a.timestamp ??
      a.metadata?.timestamp;

    const bTimestamp =
      b.timestamp ??
      b.metadata?.timestamp;

    const aTime = aTimestamp
      ? new Date(aTimestamp).getTime()
      : Number.MAX_SAFE_INTEGER;

    const bTime = bTimestamp
      ? new Date(bTimestamp).getTime()
      : Number.MAX_SAFE_INTEGER;

    if (
      Number.isNaN(aTime) ||
      Number.isNaN(bTime)
    ) {
      return 0;
    }

    return aTime - bTime;
  });
}

/* ==========================================================================
   HUMAN-IN-THE-LOOP BATCH GROUPING
   ========================================================================== */

/**
 * HITL review can submit one approved row per request. Those rows belong to
 * one visible repair batch when they share the same column, taxonomy, method,
 * execution mode and occur within the same short review window. Keep the
 * original row-level values inside one card instead of rendering one card per
 * review request. The underlying backend audit trail remains unchanged.
 *
 * The 15-minute window also tolerates users reviewing proposals one at a time.
 */
function groupHumanInLoopAuditEntries(
  entries: AuditEntry[]
): AuditEntry[] {
  const MAX_BATCH_GAP_MS = 15 * 60 * 1000;
  const groups: AuditEntry[][] = [];

  const sorted = [...entries].sort((a, b) => {
    const aRaw = a.timestamp ?? a.metadata?.timestamp;
    const bRaw = b.timestamp ?? b.metadata?.timestamp;
    const aTime = aRaw ? new Date(aRaw).getTime() : Number.NaN;
    const bTime = bRaw ? new Date(bRaw).getTime() : Number.NaN;
    if (!Number.isFinite(aTime)) return 1;
    if (!Number.isFinite(bTime)) return -1;
    return aTime - bTime;
  });

  const isHumanEntry = (entry: AuditEntry) => {
    const mode = normalizeText(
      entry.execution_mode ?? entry.metadata?.execution_mode
    );
    return mode === "human" || mode === "human-in-the-loop" || mode === "human in the loop";
  };

  const batchSignature = (entry: AuditEntry) => [
    normalizeText(entry.column ?? entry.selected_column ?? entry.metadata?.column ?? entry.metadata?.selected_column),
    normalizeText(entry.taxonomy ?? entry.detected_taxonomy ?? entry.metadata?.taxonomy ?? entry.metadata?.detected_taxonomy),
    normalizeText(entry.repair_method ?? entry.recommended_method ?? entry.metadata?.repair_method ?? entry.metadata?.recommended_method),
    normalizeText(entry.execution_mode ?? entry.metadata?.execution_mode),
    normalizeText(entry.status ?? entry.repair_status ?? entry.metadata?.status ?? entry.metadata?.repair_status),
  ].join("|");

  for (const entry of sorted) {
    const values = getRepairValueRecords(entry);

    /*
     * A single Human-in-the-Loop review session can be committed through
     * several backend requests (for example, one request per LLM value
     * group). Each request may itself contain multiple rows. Do not exclude
     * multi-row entries here: entries with the same repair signature and
     * close timestamps are parts of the same review session and must be
     * aggregated into one Audit card.
     *
     * Keep non-HITL entries separate. Empty HITL entries are also kept
     * separate so they cannot create a misleading zero-row batch.
     */
    if (!isHumanEntry(entry) || values.length === 0) {
      groups.push([entry]);
      continue;
    }

    const timestampValue = entry.timestamp ?? entry.metadata?.timestamp;
    const timestamp = timestampValue ? new Date(timestampValue).getTime() : Number.NaN;
    let target: AuditEntry[] | undefined;

    // Find the most recent compatible batch whose time window still matches.
    for (let i = groups.length - 1; i >= 0; i -= 1) {
      const candidate = groups[i];
      const first = candidate[0];
      if (!isHumanEntry(first) || batchSignature(first) !== batchSignature(entry)) continue;
      const candidateTimes = candidate
        .map((item) => item.timestamp ?? item.metadata?.timestamp)
        .filter(Boolean)
        .map((value) => new Date(value as string).getTime())
        .filter(Number.isFinite);
      const latest = candidateTimes.length ? Math.max(...candidateTimes) : Number.NaN;
      const earliest = candidateTimes.length ? Math.min(...candidateTimes) : Number.NaN;
      if (Number.isFinite(timestamp) && Number.isFinite(latest) && timestamp - latest <= MAX_BATCH_GAP_MS && timestamp - earliest <= MAX_BATCH_GAP_MS) {
        target = candidate;
        break;
      }
    }

    if (target) target.push(entry);
    else groups.push([entry]);
  }

  return groups.map((group) => {
    if (group.length === 1) return group[0];

    const first = group[0];
    const allValues = group.flatMap((entry) => getRepairValueRecords(entry));
    const seen = new Set<string>();
    const uniqueValues = allValues.filter((value, index) => {
      const row = value.row_index ?? value.rowIndex ?? value.index ?? `unknown-${index}`;
      const signature = `${String(row)}::${normalizeComparableValue(value.original_value)}::${normalizeComparableValue(value.repaired_value)}`;
      if (seen.has(signature)) return false;
      seen.add(signature);
      return true;
    });

    const timestamps = group
      .map((entry) => entry.timestamp ?? entry.metadata?.timestamp)
      .filter(Boolean)
      .map((value) => new Date(value as string).getTime())
      .filter(Number.isFinite);

    const metadata = {
      ...(first.metadata ?? {}),
      final_repair_values: uniqueValues,
      repaired_count: uniqueValues.length,
      affected_rows_count: uniqueValues.length,
      grouped_operation_ids: group.map((entry) => entry.operation_id ?? entry.metadata?.operation_id).filter(Boolean),
      grouped_review_count: group.length,
      timestamp: timestamps.length ? new Date(Math.min(...timestamps)).toISOString() : first.timestamp,
      execution_time_seconds: group.reduce((total, entry) => total + Number(entry.metadata?.execution_time_seconds ?? 0), 0),
    };

    return {
      ...first,
      operation_id: `HITL-BATCH-${String(first.column ?? first.selected_column ?? "repair")}-${String(timestamps[0] ?? group.length)}`,
      timestamp: metadata.timestamp as string | undefined,
      repaired_count: uniqueValues.length,
      final_repair_values: uniqueValues,
      metadata,
    };
  });
}

/* ==========================================================================
   STATISTICAL ANOMALY HELPERS
   ========================================================================== */

function isStatisticalAnomalyEntry(
  entry: AuditEntry
): boolean {
  const taxonomy = normalizeText(
    entry.taxonomy ??
      entry.detected_taxonomy ??
      entry.metadata?.taxonomy ??
      entry.metadata?.detected_taxonomy
  );

  return (
    taxonomy === "statistical anomalies" ||
    taxonomy === "statistical anomaly" ||
    taxonomy.includes("statistical anomalies")
  );
}

function getStatisticalReplacementValue(
  entry: AuditEntry
): unknown {
  const metadata = entry.metadata;
  const strategy = normalizeText(
    entry.repair_strategy ??
      metadata?.repair_strategy
  );

  /*
   * Prefer the value that was actually selected/applied by the user or
   * backend. This is important for HITL Mean/Median/Custom repairs because
   * the calculated candidate can differ from the final value recorded by
   * the repair execution.
   */
  const actualReplacementValue =
    entry.user_value ??
    metadata?.user_value ??
    entry.final_replacement_value ??
    metadata?.final_replacement_value ??
    entry.after_value ??
    metadata?.after_value ??
    entry.replacement_value ??
    metadata?.replacement_value;

  if (actualReplacementValue !== undefined && actualReplacementValue !== null) {
    return actualReplacementValue;
  }

  if (strategy === "mean") {
    return (
      entry.mean_replacement_value ??
      metadata?.mean_replacement_value ??
      metadata?.replacement_candidates?.mean
    );
  }

  if (strategy === "median") {
    return (
      entry.median_replacement_value ??
      metadata?.median_replacement_value ??
      metadata?.replacement_candidates?.median
    );
  }

  return (
    entry.median_replacement_value ??
    metadata?.median_replacement_value ??
    metadata?.replacement_candidates?.median ??
    entry.mean_replacement_value ??
    metadata?.mean_replacement_value ??
    metadata?.replacement_candidates?.mean
  );
}

function getRepresentativeBeforeValue(
  entry: AuditEntry,
  values: RepairValueRecord[]
): unknown {
  const fromRows = values.find((value) => {
    const candidate =
      value.original_value ??
      value.before_value ??
      value.old_value;

    return (
      candidate !== undefined &&
      candidate !== null &&
      candidate !== ""
    );
  });

  if (fromRows) {
    return (
      fromRows.original_value ??
      fromRows.before_value ??
      fromRows.old_value
    );
  }

  const arrays = firstDefinedArray(
    entry.before_values,
    entry.original_values,
    entry.metadata?.before_values,
    entry.metadata?.original_values
  );

  const firstMeaningful = arrays.find(
    (value) =>
      value !== undefined &&
      value !== null &&
      value !== ""
  );

  if (
    firstMeaningful !== undefined
  ) {
    return firstMeaningful;
  }

  return (
    entry.before_value ??
    entry.metadata?.before_value
  );
}

/* ==========================================================================
   OPERATION CARD
   ========================================================================== */

function OperationCard({
  entry,
  index,
}: {
  entry: AuditEntry;
  index: number;
}) {
  const [expanded, setExpanded] = useState(true);

  const column =
    entry.column ??
    entry.selected_column ??
    entry.metadata?.column ??
    "—";

  const taxonomy =
    entry.taxonomy ??
    entry.detected_taxonomy ??
    entry.metadata?.taxonomy ??
    "—";

  const method =
    entry.repair_method ??
    entry.recommended_method ??
    entry.metadata?.repair_method ??
    "—";

  const mode = formatExecutionMode(
    entry.execution_mode ??
      String(
        entry.metadata?.execution_mode ??
          ""
      )
  );

  const status = formatStatus(
    entry.status ??
      entry.repair_status ??
      entry.metadata?.status ??
      entry.metadata?.repair_status
  );

  const values = getRepairValueRecords(entry);

  /*
   * For Statistical Anomalies, the repair is distribution-based rather
   * than a row-by-row semantic repair. The audit therefore presents one
   * representative before/after pair instead of rendering every affected
   * record.
   */
  const statisticalAnomaly =
    isStatisticalAnomalyEntry(entry);

  const repairedCount =
    statisticalAnomaly
      ? Number(
          entry.repaired_count ??
            entry.metadata?.repaired_count ??
            values.length ??
            0
        )
      : values.length > 0
        ? values.length
        : Number(
            entry.repaired_count ??
              entry.metadata?.repaired_count ??
              0
          );

  const executionTime =
    formatExecutionTime(
      entry.metadata?.execution_time ??
        entry.metadata
          ?.execution_time_seconds
    );

  const timestamp =
    formatTimestamp(
      entry.metadata?.timestamp ??
        entry.timestamp
    );

  const statisticalBefore =
    statisticalAnomaly
      ? getRepresentativeBeforeValue(
          entry,
          values
        )
      : undefined;

  const statisticalAfter =
    statisticalAnomaly
      ? getStatisticalReplacementValue(entry)
      : undefined;

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">

        {/* ================================================================
            OPERATION HEADER
            ================================================================ */}

        <button
          type="button"
          onClick={() => setExpanded((current) => !current)}
          className="flex w-full items-center justify-between gap-4 rounded-lg text-left transition hover:bg-slate-100/70 focus:outline-none focus:ring-2 focus:ring-blue-200"
          aria-expanded={expanded}
          aria-label={`${expanded ? "Collapse" : "Expand"} audit details for ${column}`}
        >
          <div className="flex min-w-0 items-center gap-3">

            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-white text-xs font-bold text-blue-600 shadow-sm ring-1 ring-slate-200">
              {index + 1}
            </div>

            <div className="flex h-7 w-7 shrink-0 items-center justify-center text-slate-500">
              {expanded ? (
                <ChevronDown size={18} strokeWidth={2.2} />
              ) : (
                <ChevronRight size={18} strokeWidth={2.2} />
              )}
            </div>

            <div className="min-w-0">

              <p className="truncate text-sm font-bold text-slate-800">
                {column}
              </p>

              <p className="mt-0.5 text-xs text-slate-500">
                {taxonomy} → {method}
              </p>

            </div>

          </div>

          <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-1 text-[11px] font-semibold text-emerald-700">
            <CheckCircle2 size={12} />
            {status}
          </span>

        </button>

        {/* ================================================================
            OPERATION METADATA
        ================================================================ */}

        <div className="mt-4 grid gap-3 rounded-lg border border-slate-200 bg-white p-3 md:grid-cols-4">

          <div>
            <p className="text-[10px] font-medium uppercase tracking-wide text-slate-400">
              Execution
            </p>

            <p className="mt-1 text-xs font-semibold text-slate-800">
              {mode}
            </p>
          </div>

          <div>
            <p className="text-[10px] font-medium uppercase tracking-wide text-slate-400">
              Rows Repaired
            </p>

            <p className="mt-1 text-xs font-semibold text-slate-800">
              {repairedCount.toLocaleString()}
            </p>
          </div>

          <div>
            <p className="text-[10px] font-medium uppercase tracking-wide text-slate-400">
              Time
            </p>

            <p className="mt-1 text-xs font-semibold text-slate-800">
              {executionTime}
            </p>
          </div>

          <div>
            <p className="text-[10px] font-medium uppercase tracking-wide text-slate-400">
              Timestamp
            </p>

            <p className="mt-1 text-xs font-semibold text-slate-800">
              {timestamp}
            </p>
          </div>

        </div>

        {expanded && (
          <>
            {/* ================================================================
                STATISTICAL ANOMALY: COMPACT BEFORE / AFTER
            ================================================================ */}

            {statisticalAnomaly ? (
          <div className="mt-3 overflow-hidden rounded-lg border border-slate-200 bg-white">

            <div className="flex items-center justify-between border-b border-slate-200 px-3 py-2.5">
              <div>
                <p className="text-xs font-bold text-slate-800">
                  Repair Values
                </p>

                <p className="text-[10px] text-slate-500">
                  Before-and-after values for every repaired statistical-anomaly row.
                </p>
              </div>

              <span className="rounded-full bg-blue-50 px-2 py-1 text-[10px] font-semibold text-blue-700">
                {values.length > 0 ? `${values.length} repaired rows` : "Statistical Repair"}
              </span>
            </div>

            {values.length > 0 ? (
              <div className="divide-y divide-slate-100">
                {values.map((value, valueIndex) => {
                  const rowNumber =
                    value.row_index ??
                    value.rowIndex ??
                    value.index ??
                    valueIndex + 1;

                  const rawAfter =
                    value.repaired_value ??
                    statisticalAfter;

                  const strategy = normalizeText(
                    entry.repair_strategy ??
                      entry.metadata?.repair_strategy
                  );

                  const displayedAfter =
                    strategy === "mean" &&
                    rawAfter !== null &&
                    rawAfter !== undefined &&
                    rawAfter !== "" &&
                    Number.isFinite(Number(rawAfter))
                      ? String(Math.round(Number(rawAfter)))
                      : formatValue(rawAfter);

                  return (
                    <div
                      key={[
                        entry.operation_id ??
                          entry.repair_run_id ??
                          column,
                        String(rowNumber),
                        String(valueIndex),
                      ].join("-")}
                      className="grid gap-4 px-3 py-3 md:grid-cols-[90px_1fr_1fr]"
                    >
                      <div>
                        <p className="text-[10px] font-semibold text-slate-500">
                          Row
                        </p>
                        <p className="mt-1 text-xs font-bold text-slate-700">
                          {rowNumber}
                        </p>
                      </div>

                      <div>
                        <p className="text-[10px] font-semibold text-slate-500">
                          Before Repair
                        </p>
                        <p className="mt-1 break-words text-xs font-bold text-red-600">
                          {formatValue(value.original_value)}
                        </p>
                      </div>

                      <div>
                        <p className="text-[10px] font-semibold text-slate-500">
                          After Repair
                        </p>
                        <p className="mt-1 break-words text-xs font-bold text-emerald-700">
                          {displayedAfter}
                        </p>
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="grid gap-4 px-3 py-4 md:grid-cols-2">
                <div className="rounded-lg border border-red-100 bg-red-50 p-3">
                  <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                    Before Repair
                  </p>
                  <p className="mt-1 break-words text-sm font-bold text-red-600">
                    {formatValue(statisticalBefore)}
                  </p>
                </div>

                <div className="rounded-lg border border-emerald-100 bg-emerald-50 p-3">
                  <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                    After Repair
                  </p>
                  <p className="mt-1 break-words text-sm font-bold text-emerald-700">
                    {formatValue(statisticalAfter)}
                  </p>
                </div>
              </div>
            )}

          </div>
        ) : (
          /* ================================================================
             OTHER TAXONOMIES: EXISTING ROW-LEVEL AUDIT
             ================================================================ */

          <div className="mt-3 overflow-hidden rounded-lg border border-slate-200 bg-white">

            <div className="flex items-center justify-between border-b border-slate-200 px-3 py-2.5">

              <div>
                <p className="text-xs font-bold text-slate-800">
                  Repair Values
                </p>

                <p className="text-[10px] text-slate-500">
                  Every before-and-after value returned for this operation.
                </p>
              </div>

              <span className="rounded-full bg-blue-50 px-2 py-1 text-[10px] font-semibold text-blue-700">
                {values.length}{" "}
                {values.length === 1
                  ? "value"
                  : "values"}
              </span>

            </div>

            {values.length > 0 ? (
              <div className="divide-y divide-slate-100">

                {values.map(
                  (value, valueIndex) => {

                    const rowNumber =
                      value.row_index ??
                      value.rowIndex ??
                      value.index ??
                      valueIndex + 1;

                    return (
                      <div
                        key={[
                          entry.operation_id ??
                            entry.repair_run_id ??
                            column,
                          String(rowNumber),
                          String(valueIndex),
                        ].join("-")}
                        className="grid gap-4 px-3 py-3 md:grid-cols-[90px_1fr_1fr]"
                      >

                        <div>
                          <p className="text-[10px] font-semibold text-slate-500">
                            Row
                          </p>

                          <p className="mt-1 text-xs font-bold text-slate-700">
                            {rowNumber}
                          </p>
                        </div>

                        <div>
                          <p className="text-[10px] font-semibold text-slate-500">
                            Before Repair
                          </p>

                          <p className="mt-1 break-words text-xs font-bold text-red-600">
                            {formatValue(
                              value.original_value
                            )}
                          </p>
                        </div>

                        <div>
                          <p className="text-[10px] font-semibold text-slate-500">
                            After Repair
                          </p>

                          <p className="mt-1 break-words text-xs font-bold text-emerald-700">
                            {formatValue(
                              value.repaired_value
                            )}
                          </p>
                        </div>

                      </div>
                    );
                  }
                )}

              </div>
            ) : (
              <div className="flex items-start gap-2 px-3 py-4">

                <Info
                  className="mt-0.5 shrink-0 text-slate-400"
                  size={13}
                />

                <div>
                  <p className="text-xs text-slate-600">
                    No individual before-and-after values were returned.
                  </p>

                  <p className="mt-1 text-[10px] text-slate-400">
                    The operation metadata still contains the execution details and repair outcome.
                  </p>
                </div>

              </div>
            )}

          </div>
            )}
          </>
        )}

      </div>
    </section>
  );
}

/* ==========================================================================
   PAGE
   ========================================================================== */

export default function Audit() {
  const navigate = useNavigate();

  const [loading, setLoading] =
    useState(true);

  const [auditEntries, setAuditEntries] =
    useState<AuditEntry[]>([]);

  const [datasetName, setDatasetName] =
    useState("Uploaded Dataset");

  /* ------------------------------------------------------------------------
     DATASET NAME
  ------------------------------------------------------------------------ */

  useEffect(() => {
    const storedName =
      sessionStorage.getItem(
        DATASET_NAME_KEY
      );

    if (storedName) {
      setDatasetName(storedName);
    }
  }, []);

  /* ------------------------------------------------------------------------
     LOAD AUDIT
  ------------------------------------------------------------------------ */

  useEffect(() => {
    loadAuditHistory();
  }, []);

  async function loadAuditHistory() {
    try {
      setLoading(true);

      let backendEntries: AuditEntry[] =
        [];

      /* ================================================================
         BACKEND AUDIT
      ================================================================ */

      try {
        const response =
          await getAuditLog();

        console.log(
          "Raw Audit response:",
          response
        );

        backendEntries =
          normalizeAuditEntries(
            response
          );

        console.log(
          "Normalized backend audit:",
          backendEntries
        );
      } catch (error) {
        console.error(
          "Backend audit loading failed:",
          error
        );
      }

      /* ================================================================
         SESSION OPERATIONS
      ================================================================ */

      const storedOperations =
        readSession<any[]>(
          REPAIR_OPERATIONS_KEY
        );

      const sessionEntries =
        storedOperations &&
        storedOperations.length > 0
          ? convertSessionOperations(
              storedOperations
            )
          : [];

      console.log(
        "Session repair operations:",
        sessionEntries
      );

      /* ================================================================
         MERGE + CONTENT-BASED DEDUPLICATION
      ================================================================ */

      const finalEntries =
        mergeAuditHistory(
          backendEntries,
          sessionEntries
        );

      console.log(
        "FINAL UNIQUE AUDIT:",
        finalEntries
      );

      setAuditEntries(
        groupHumanInLoopAuditEntries(finalEntries)
      );
    } catch (error) {
      console.error(
        "Failed to load audit history:",
        error
      );

      /*
       * If backend loading fails completely,
       * still show session operations.
       */
      const storedOperations =
        readSession<any[]>(
          REPAIR_OPERATIONS_KEY
        );

      const sessionEntries =
        storedOperations &&
        storedOperations.length > 0
          ? convertSessionOperations(
              storedOperations
            )
          : [];

      setAuditEntries(
        groupHumanInLoopAuditEntries(
          mergeAuditHistory([], sessionEntries)
        )
      );
    } finally {
      setLoading(false);
    }
  }

  const totalOperations =
    auditEntries.length;

  const successfulOperations =
    useMemo(
      () =>
        auditEntries.filter(
          (entry) =>
            formatStatus(
              entry.status ??
                entry.repair_status ??
                entry.metadata?.status ??
                entry.metadata?.repair_status
            ) === "Successful"
        ).length,
      [auditEntries]
    );

  /*
   * Prevent an unused-variable warning while retaining the useful metric
   * for future audit-page extensions.
   */
  void successfulOperations;

  /* ------------------------------------------------------------------------
     LOADING
  ------------------------------------------------------------------------ */

  if (loading) {
    return (
      <AppLayout>

        <div className="mx-auto max-w-7xl space-y-6">

          <div>

            <div className="mb-1 text-sm font-medium text-blue-600">
              Step 8 of 9 • Data Quality Workflow
            </div>

            <h1 className="text-3xl font-bold tracking-tight text-slate-900">
              Audit
            </h1>

            <p className="mt-1 text-sm text-slate-500">
              Chronological trace of every repair operation and its recorded repair evidence.
            </p>

          </div>

          <WorkflowProgress current={8} />

          <div className="rounded-xl border border-slate-200 bg-white p-12 text-center shadow-sm">

            <p className="text-sm font-semibold text-slate-700">
              Loading Audit
            </p>

            <p className="mt-1 text-xs text-slate-500">
              Loading the repair history and repair evidence...
            </p>

          </div>

        </div>

      </AppLayout>
    );
  }

  /* ------------------------------------------------------------------------
     PAGE
  ------------------------------------------------------------------------ */

  return (
    <AppLayout>

      <div className="mx-auto max-w-7xl space-y-5">

        {/* ================================================================
            HEADER
        ================================================================ */}

        <div>

          <div className="mb-1 text-sm font-medium text-blue-600">
            Step 8 of 9 • Data Quality Workflow
          </div>

          <h1 className="text-3xl font-bold tracking-tight text-slate-900">
            Audit
          </h1>

          <p className="mt-1 text-sm text-slate-500">
            Chronological trace of every repair operation and its recorded repair evidence.
          </p>

        </div>

        <WorkflowProgress current={8} />

        {/* ================================================================
            OPERATION TIMELINE
        ================================================================ */}

        {auditEntries.length > 0 ? (

          <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">

            <div className="mb-4 flex items-start gap-3">

              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-blue-50 text-blue-600">
                <CheckCircle2 size={16} />
              </div>

              <div>

                <h2 className="text-base font-bold text-slate-900">
                  Operation Timeline
                </h2>

                <p className="mt-0.5 text-xs text-slate-500">
                  Chronological record of the repair operations actually executed during this session, with compact statistical-repair evidence where applicable.
                </p>

              </div>

            </div>

            <div className="space-y-3">

              {[...auditEntries]
                .sort((a, b) => {
                  const aRaw = a.timestamp ?? a.metadata?.timestamp;
                  const bRaw = b.timestamp ?? b.metadata?.timestamp;
                  const aTime = aRaw ? new Date(aRaw).getTime() : Number.NEGATIVE_INFINITY;
                  const bTime = bRaw ? new Date(bRaw).getTime() : Number.NEGATIVE_INFINITY;

                  // Newest audit operation first; entries without valid timestamps go last.
                  const safeATime = Number.isFinite(aTime) ? aTime : Number.NEGATIVE_INFINITY;
                  const safeBTime = Number.isFinite(bTime) ? bTime : Number.NEGATIVE_INFINITY;
                  return safeBTime - safeATime;
                })
                .map(
                (entry, index) => (
                  <OperationCard
                    key={[
                      entry.column ??
                        entry.selected_column ??
                        "operation",
                      getOperationContentFingerprint(
                        entry
                      ),
                      String(index),
                    ].join("-")}
                    entry={entry}
                    index={index}
                  />
                )
              )}

            </div>

            {/* ==========================================================
                AUDIT INFORMATION
            ========================================================== */}

            <div className="mt-3 flex items-start gap-2 rounded-lg bg-slate-50 px-3 py-2.5 text-[10px] text-slate-500">

              <Info
                className="mt-0.5 shrink-0"
                size={12}
              />

              <span>
                {totalOperations}{" "}
                {totalOperations === 1
                  ? "operation"
                  : "operations"}{" "}
                recorded for{" "}
                <strong>
                  {datasetName}
                </strong>
                . Identical backend/session representations of the same repair are consolidated into one audit record. Different column-level repairs remain separate. Statistical Anomalies and other taxonomies retain row-level before-and-after repair values.
              </span>

            </div>

          </section>

        ) : (

          <section className="rounded-xl border border-slate-200 bg-white p-10 text-center shadow-sm">

            <Info
              className="mx-auto mb-3 text-slate-400"
              size={32}
            />

            <h2 className="text-base font-semibold text-slate-800">
              No Audit Record Available
            </h2>

            <p className="mx-auto mt-1 max-w-lg text-sm text-slate-500">
              Complete a repair operation before viewing its audit history.
            </p>

            <Button
              onClick={() =>
                navigate(
                  "/hybrid-repair"
                )
              }
              className="mt-5 gap-2"
            >
              <ArrowLeft size={16} />
              Back to Hybrid Repair
            </Button>

          </section>

        )}

        {/* ================================================================
            NAVIGATION
        ================================================================ */}

        <div className="flex items-center justify-between pb-5">

          <Button
            variant="outline"
            onClick={() =>
              navigate(
                "/explainability"
              )
            }
            className="gap-2"
          >
            <ArrowLeft size={16} />
            Back to Explainability
          </Button>

          <Button
            onClick={() =>
              navigate(
                "/reports"
              )
            }
            className="gap-2"
          >
            Continue to Reports
            <ArrowRight size={16} />
          </Button>

        </div>

      </div>

    </AppLayout>
  );
}