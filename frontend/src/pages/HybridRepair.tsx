import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { useNavigate } from "react-router-dom";

import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  Circle,
  Database,
  GitCompareArrows,
  Lightbulb,
  Rows3,
  ShieldCheck,
  Sparkles,
  Wrench,
  XCircle,
} from "lucide-react";

import AppLayout from "@/components/layout/AppLayout";
import { Button } from "@/components/ui/button";
import { runRepair, reviewRepair, reviewRepairBatch } from "../services/repairService";

/* ============================================================
   TYPES
============================================================ */

interface AffectedRowPreview {
  row_index?: unknown;
  // Some backend responses use camelCase or a generic index field.
  rowIndex?: unknown;
  index?: unknown;
  original_value?: unknown;
  repaired_value?: unknown;
  explanation?: string;
  why_this_value?: unknown;
  evidence?: unknown;
  confidence?: string | number;
  proposal_status?: string;
  proposed_value?: unknown;
  final_value?: unknown;
  original_unit_value?: unknown;
  before_unit?: unknown;
  repaired_unit_value?: unknown;
  original_unit?: unknown;
  final_unit?: unknown;
  source_unit?: unknown;
  canonical_unit?: unknown;
}

interface BackendRepairGroup {
  group_id?: string;
  llm_value?: unknown;
  value?: unknown;
  row_indices?: unknown[];
  rows?: AffectedRowPreview[];
  confidence?: string | number;
  proposal_status?: string;
}

interface ProposalGroup {
  id: string;
  value: unknown;
  rows: AffectedRowPreview[];
  confidence?: string | number;
  proposalStatus?: string;
}

interface RepairResult {
  success?: boolean;
  status?: string;

  repair_method?: string;
  recommended_method?: string;

  before_value?: unknown;
  after_value?: unknown;
  user_value?: unknown;
  proposed_value?: unknown;
  replacement_value?: unknown;

  repaired_count?: number;
  total_affected_rows?: number;
  repaired_rows?: number;
  repair_failed_rows?: number;

  /* KNN metadata returned by the backend for statistical repairs. */
  knn_selected_k?: number | null;
  knn_validation_mae?: number | null;

  affected_rows_preview?: AffectedRowPreview[];

  /*
   * Successful automated repairs may return the row-level
   * before/after information inside metadata rather than
   * affected_rows_preview.
   */
  before_values?: unknown[];
  after_values?: unknown[];
  repair_changes?: Array<{
    row_index?: unknown;
    before_value?: unknown;
    original_value?: unknown;
    after_value?: unknown;
    repaired_value?: unknown;
    replacement_value?: unknown;
    explanation?: string;
    reason?: string;
    evidence?: unknown;
  }>;

  repair_groups?: BackendRepairGroup[];
  remaining_groups?: BackendRepairGroup[];

  reasoning?: string;
  reason?: string;
  why_this_value?: unknown;
  recommendation?: string;

  selected_column?: string;
  column_name?: string;

  taxonomy?: string;
  detected_taxonomy?: string;

  execution_mode?: string;

  /* Execution flags returned by the backend */
  automatic_execution?: boolean;
  human_in_loop?: boolean;

  repair_strategy?: StatisticalRepairStrategy;
  metadata?: Record<string, any>;

  message?: string;
  decision?: string;

  confidence?: string | number;

  approval_required?: boolean;
  retry_available?: boolean;
  human_in_loop_available?: boolean;

  evidence?: unknown;
  warnings?: unknown;
  repair_explanation?: unknown;

  error?: string;

  proposal_pending?: boolean;
  automatic_confirmation_required?: boolean;
  next_layer_ready?: boolean;
  proposal_id?: string;

  attempt?: number;
  max_attempts?: number;
}

interface AssessmentContext {
  selected_column?: string;
  total_rows?: number;

  detected_taxonomies?: Array<{
    taxonomy: string;
    count: number;
    affected_rows: number;
    affected_rate: number;
  }>;
}

interface RepairOperation {
  column: string;
  taxonomy: string;
  repair_method: string;
  execution_mode: string;
  repaired_count: number;
  before_value: unknown;
  after_value: unknown;
  reasoning?: string;
  status: string;
  timestamp: string;
  metadata?: Record<string, unknown>;
}

type ProposalAction = "accept" | "modify" | null;

type StatisticalRepairStrategy =
  | "mean"
  | "median"
  | "custom"
  | "knn"
  | null;

interface GroupState {
  selectedRows: Set<string>;
  action: ProposalAction;
  modifiedValue: string;
  repairStrategy?: StatisticalRepairStrategy;
  completed: boolean;
}

/* ============================================================
   CONSTANTS
============================================================ */

const WORKFLOW_STEPS = [
  "Upload",
  "Column",
  "Assessment",
  "LLM",
  "Execution",
  "Repair",
  "Explainability",
  "Audit",
  "Reports",
];

const ASSESSMENT_STORAGE_KEY = "quality_assessment_context";
const REPAIR_OPERATIONS_STORAGE_KEY = "repair_operations";
const DATASET_STORAGE_KEY = "dataset_name";

/* ============================================================
   HELPERS
============================================================ */
function formatValue(value: unknown): string {
  if (value === null || value === undefined || value === "") {
    return "NULL";
  }

  if (typeof value === "object") {
    try {
      return JSON.stringify(value, null, 2);
    } catch {
      return String(value);
    }
  }

  return String(value);
}

/**
 * Format only KNN estimates for display.
 * Keep the full-precision estimate in the data sent to the repair process.
 */
function formatKnnEstimate(value: unknown): string {
  const numeric = Number(value);

  if (!Number.isFinite(numeric)) {
    return formatValue(value);
  }

  return Number(numeric.toFixed(2)).toString();
}

function roundMeanValue(value: unknown): number | null {
  const numeric = Number(value);

  if (!Number.isFinite(numeric)) {
    return null;
  }

  return Math.round(numeric);
}
/*
 * Used only for the Before / After repair table.
 *
 * Important:
 * - null stays exactly "null"
 * - undefined is displayed as "null" when the backend does not
 *   provide a value for that row
 * - no value is guessed or replaced
 */
function formatBeforeAfterValue(
  value: unknown
): string {
  if (
    value === null ||
    value === undefined
  ) {
    return "null";
  }

  if (typeof value === "object") {
    try {
      return JSON.stringify(
        value,
        null,
        2
      );
    } catch {
      return String(value);
    }
  }

  return String(value);
}

/**
 * Display deterministic unit conversions with two decimal places for
 * ordinary values. Very small non-zero values retain three significant
 * figures so they are not misleadingly rendered as 0.00.
 *
 * This helper is used only for Unit Inconsistencies. Other taxonomies keep
 * their existing display behavior.
 */
function formatUnitConversionValue(value: unknown): string {
  if (value === null || value === undefined || value === "") {
    return formatBeforeAfterValue(value);
  }

  const numeric = typeof value === "number"
    ? value
    : Number(String(value).trim());

  if (!Number.isFinite(numeric)) {
    return formatBeforeAfterValue(value);
  }

  if (numeric === 0) return "0";

  if (Math.abs(numeric) < 0.01) {
    return Number(numeric.toPrecision(3)).toString();
  }

  return Number(numeric.toFixed(2)).toString();
}

function formatConfidence(
  confidence?: string | number
): string {
  if (
    confidence === undefined ||
    confidence === null ||
    confidence === ""
  ) {
    return "—";
  }

  const numeric = Number(confidence);

  if (!Number.isNaN(numeric)) {
    return numeric <= 1
      ? `${Math.round(numeric * 100)}%`
      : `${Math.round(numeric)}%`;
  }

  return String(confidence);
}

function formatExecutionMode(mode?: string): string {
  if (!mode) {
    return "";
  }

  const normalized = mode
    .toLowerCase()
    .trim();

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

function isAppliedStatus(status?: string): boolean {
  return [
    "repair_applied",
    "completed",
    "complete",
    "successful",
    "success",
  ].includes(
    String(status ?? "").toLowerCase()
  );
}

function normalizeRowKey(
  row: AffectedRowPreview,
  index: number
): string {
  if (
    row.row_index !== undefined &&
    row.row_index !== null
  ) {
    return String(row.row_index);
  }

  return `row-${index}`;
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
    const object =
      evidence as Record<string, unknown>;

    const preferred =
      object.reason ??
      object.description ??
      object.evidence ??
      object.message ??
      object.detail;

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

/** Convert backend evidence strings into concise, readable evidence labels. */
function formatEvidenceForPreview(value: string): string {
  let text = value
    .replace(/^target record(?: row)?(?:\s*\d+)?\s*[:—-]?\s*/i, "")
    .replace(/^supplementary evidence\s*:\s*/i, "")
    .replace(/^evidence\s*:\s*/i, "")
    .replace(/\bclinical_note\s*=\s*/gi, "Clinical note: ")
    .replace(/\bmedication_name\s*=\s*/gi, "Medication: ")
    .replace(/\bdosage\s*=\s*/gi, "Dosage: ")
    .replace(/\bclinical_data_type\s*=\s*/gi, "Record type: ")
    .replace(/\b(same_patient_records|same_admission_records|linked_records|temporal_records|candidate_values)\s*=\s*\[\s*\]/gi, "")
    .replace(/\s*[,;]\s*[,;]+/g, "; ")
    .replace(/\s{2,}/g, " ")
    .replace(/^[,;\s]+|[,;\s]+$/g, "")
    .trim();

  if (!text) return "No additional supporting evidence was available.";
  return text;
}

function normalizeWhyPoints(value: unknown): string[] {
  if (value === undefined || value === null || value === "") return [];

  const items: string[] = [];
  const add = (item: unknown) => {
    if (item === undefined || item === null) return;
    const text = String(item)
      .replace(/^[\s\-•*\d.)]+/, "")
      .replace(/\s+/g, " ")
      .trim();
    if (text && !items.includes(text)) items.push(text);
  };

  if (Array.isArray(value)) {
    value.forEach(add);
  } else if (typeof value === "object") {
    Object.values(value as Record<string, unknown>).forEach(add);
  } else {
    String(value)
      .split(/(?:\n+|(?<=[.!?])\s+)/)
      .forEach(add);
  }

  return items.slice(0, 3);
}

/**
 * Detect obvious mismatches between a repaired diagnosis and the diagnosis
 * explicitly named in its explanation. This is a guardrail, not a clinical
 * classifier: it only flags a small set of common labels when the explanation
 * clearly names a different condition.
 */
function hasObviousDiagnosisMismatch(
  repairedValue: unknown,
  explanation: unknown,
  whyValue: unknown,
): boolean {
  const conditionAliases: Array<[string, string[]]> = [
    ["type 1 diabetes", ["type 1 diabetes mellitus", "type 1 diabetes"]],
    ["type 2 diabetes", ["type 2 diabetes mellitus", "type 2 diabetes"]],
    ["asthma", ["asthma"]],
    ["chronic kidney disease", ["chronic kidney disease", "ckd"]],
    ["pneumonia", ["community-acquired pneumonia", "pneumonia"]],
    ["urinary tract infection", ["urinary tract infection", "uti"]],
    ["gastroesophageal reflux disease", ["gastroesophageal reflux disease", "gerd"]],
    ["iron-deficiency anemia", ["iron-deficiency anemia", "iron deficiency anemia"]],
  ];

  const repaired = String(repairedValue ?? "").toLowerCase().trim();
  const rationale = [
    typeof explanation === "string" ? explanation : "",
    ...normalizeWhyPoints(whyValue),
  ].join(" ").toLowerCase();

  if (!repaired || !rationale) return false;

  const repairedConcept = conditionAliases.find(([, aliases]) =>
    aliases.some((alias) => repaired.includes(alias))
  )?.[0];

  if (!repairedConcept) return false;

  const explicitlyNamedConcepts = conditionAliases
    .filter(([, aliases]) =>
      aliases.some((alias) => {
        return rationale.includes(alias);
      })
    )
    .map(([concept]) => concept);

  return explicitlyNamedConcepts.length > 0 &&
    !explicitlyNamedConcepts.includes(repairedConcept);
}

function hasMalformedLookingValue(value: unknown): boolean {
  const text = String(value ?? "").trim();
  if (!text) return false;

  // Catch obvious accidental character repetition such as "bacterial infectionssss".
  if (/(.)\\1{3,}/i.test(text)) return true;
  if (/\\b[a-z]+s{3,}\\b/i.test(text)) return true;
  return false;
}

function buildRowWhyPoints(
  row: Record<string, unknown>,
  explanation?: unknown,
): string[] {
  const supplied = normalizeWhyPoints(row.why_this_value);
  const explanationPoints = normalizeWhyPoints(explanation);

  /*
   * IMPORTANT:
   * The backend may sometimes return the two LLM reasoning points
   * inside `why_this_value`, but older/applied repair responses can
   * place the same two sentences inside `explanation`.
   *
   * Always normalize BOTH sources into separate points before rendering.
   * This prevents a two-sentence explanation from appearing as one
   * paragraph in the table.
   */
  const sourcePoints =
    supplied.length > 0
      ? supplied
      : explanationPoints;

  /*
   * Never display a confidently worded explanation if it explicitly names a
   * different diagnosis from the repaired value. Surface the mismatch so the
   * reviewer can verify the row-level rationale instead of trusting stale or
   * incorrectly associated text.
   */
  if (
    hasObviousDiagnosisMismatch(
      row.repaired_value,
      explanation,
      row.why_this_value,
    )
  ) {
    return [
      `The explanation appears to describe a different diagnosis than the proposed value (${formatBeforeAfterValue(row.repaired_value)}).`,
      "The row-level rationale may be mismatched or stale, so it should not be relied on for this repair.",
      "Verify the original clinical note and supporting evidence before treating this value as confirmed.",
    ];
  }

  if (sourcePoints.length >= 3) {
    return sourcePoints
      .slice(0, 3)
      .map((item) => item.replace(/\s+/g, " ").trim())
      .filter(Boolean);
  }

  const evidence = normalizeEvidenceItems(row.evidence);

  const firstPoint =
    sourcePoints[0] ||
    `The original value is missing or inconsistent, so the proposed value is based on the available record context.`;

  const secondPoint = evidence[0]
    ? `Supporting record detail: ${formatEvidenceForPreview(evidence[0])}. This is relevant context, not independent confirmation.`
    : `The available response did not provide a specific supporting fact for the proposed value.`;

  const thirdPoint = evidence[1]
    ? `Additional context: ${formatEvidenceForPreview(evidence[1])}. Any conclusion beyond these facts remains an inference.`
    : `The available evidence does not independently confirm the proposed value; verify it when stronger confirmation is required.`;

  return [firstPoint, secondPoint, thirdPoint]
    .map((item) => item.replace(/\s+/g, " ").trim())
    .filter(Boolean)
    .slice(0, 3);
}

/* ============================================================
   STABLE GROUP ID

   Important:
   We NEVER use only the array position.

   Backend may return:
       [Heparin, Insulin]

   then after Heparin is reviewed:

       [Insulin]

   Therefore array index cannot identify a group.
============================================================ */

function createStableGroupId(
  value: unknown,
  rows: AffectedRowPreview[],
  fallbackIndex: number
): string {
  const normalizedValue = formatValue(value)
    .trim()
    .toLowerCase()
    .replace(/\s+/g, "-")
    .replace(/[^a-z0-9._-]/g, "")
    .slice(0, 80);

  const rowPart = rows
    .map((row, index) =>
      normalizeRowKey(row, index)
    )
    .sort()
    .join("-");

  return `proposal-${normalizedValue || "value"}-${
    rowPart || fallbackIndex
  }`;
}

/* ============================================================
   GROUP ROWS BY PROPOSED VALUE
============================================================ */

function groupRowsByValue(
  rows: AffectedRowPreview[]
): ProposalGroup[] {
  const groups: ProposalGroup[] = [];

  const indexes = new Map<string, number>();

  rows.forEach((row, index) => {
    const value = row.repaired_value;

    const key = formatValue(value);

    let groupIndex = indexes.get(key);

    if (groupIndex === undefined) {
      groupIndex = groups.length;

      indexes.set(key, groupIndex);

      groups.push({
        id: createStableGroupId(
          value,
          [row],
          index
        ),
        value,
        rows: [],
        confidence: row.confidence,
        proposalStatus:
          row.proposal_status,
      });
    }

    groups[groupIndex].rows.push(row);
  });

  groups.forEach((group, index) => {
    group.id = createStableGroupId(
      group.value,
      group.rows,
      index
    );
  });

  return groups;
}

/* ============================================================
   NORMALIZE BACKEND GROUPS
============================================================ */

function normalizeGroups(
  rawGroups?: BackendRepairGroup[],
  fallbackRows: AffectedRowPreview[] = []
): ProposalGroup[] {
  if (
    !Array.isArray(rawGroups) ||
    rawGroups.length === 0
  ) {
    return [];
  }

  return rawGroups.map((group, index) => {
    const rows = Array.isArray(group.rows)
      ? group.rows
      : [];

    const rowIndices = Array.isArray(
      group.row_indices
    )
      ? group.row_indices
      : [];

    /*
     * Repair groups sometimes contain only row_indices. The detailed
     * affected_rows_preview carries the actual detected value for those
     * same rows. Merge by row_index instead of creating rows whose
     * original_value is always null.
     */
    const fallbackByRow = new Map(
      fallbackRows
        .filter((row) => row.row_index !== undefined && row.row_index !== null)
        .map((row) => [String(row.row_index), row])
    );

    const sourceRows: AffectedRowPreview[] =
      rows.length > 0
        ? rows
        : rowIndices.map((rowIndex) => ({
            ...(fallbackByRow.get(String(rowIndex)) ?? {}),
            row_index: rowIndex,
            repaired_value:
              group.llm_value ??
              group.value ??
              fallbackByRow.get(String(rowIndex))?.repaired_value ??
              null,
            confidence: group.confidence,
            proposal_status: group.proposal_status,
          }));

    const normalizedRows = sourceRows.map((row) => {
      const fallback =
        row.row_index !== undefined && row.row_index !== null
          ? fallbackByRow.get(String(row.row_index))
          : undefined;

      return {
        ...(fallback ?? {}),
        ...row,
        // A placeholder null from a group must not overwrite the actual
        // detected value supplied in the row-level preview.
        original_value:
          row.original_value === null || row.original_value === undefined
            ? fallback?.original_value ?? row.original_value
            : row.original_value,
        repaired_value:
          row.repaired_value === null || row.repaired_value === undefined
            ? group.llm_value ?? group.value ?? fallback?.repaired_value ?? row.repaired_value
            : row.repaired_value,
      };
    });

    const value =
      group.llm_value ??
      group.value ??
      normalizedRows[0]?.repaired_value ??
      null;

    return {
      id: createStableGroupId(
        value,
        normalizedRows,
        index
      ),

      value,

      rows: normalizedRows,

      confidence:
        group.confidence ??
        normalizedRows[0]?.confidence,

      proposalStatus:
        group.proposal_status ??
        normalizedRows[0]?.proposal_status,
    };
  });
}

/* ============================================================
   NORMALIZE COMPLETE REPAIR RESPONSE
============================================================ */

function normalizeRepairResponse(
  response: any
): RepairResult {
  const raw =
    response?.data?.result ??
    response?.data ??
    response?.result ??
    response ??
    {};

  const metadata =
    raw?.metadata &&
    typeof raw.metadata === "object"
      ? raw.metadata
      : {};

  const preview =
    raw?.affected_rows_preview ??
    metadata.affected_rows_preview ??
    [];

  const repairDetails =
    Array.isArray(
      metadata.repair_details
    )
      ? metadata.repair_details
      : [];

  const repairChanges =
    Array.isArray(
      metadata.repair_changes
    )
      ? metadata.repair_changes
      : [];

  const beforeValues =
    Array.isArray(
      metadata.before_values
    )
      ? metadata.before_values
      : [];

  const afterValues =
    Array.isArray(
      metadata.after_values
    )
      ? metadata.after_values
      : [];

  const affectedRowFallback =
    Array.isArray(metadata.affected_rows)
      ? metadata.affected_rows
      : [];

  /*
   * Priority:
   * 1. Backend affected_rows_preview
   * 2. repair_details
   * 3. repair_changes
   * 4. before_values + after_values + affected_rows
   *
   * This keeps the actual backend values intact.
   */
  const fallbackRepairDetails =
    repairDetails.length > 0
      ? repairDetails
      : repairChanges;

  const fallbackPreview =
    fallbackRepairDetails.length > 0
      ? fallbackRepairDetails.map(
          (
            detail: any,
            index: number
          ) => ({
            row_index:
              detail?.row_index ??
              affectedRowFallback[
                index
              ] ??
              index,

            original_value:
              detail?.original_value ??
              detail?.before_value ??
              beforeValues[
                index
              ] ??
              null,

            repaired_value:
              detail?.replacement_value ??
              detail?.proposed_value ??
              detail?.after_value ??
              detail?.repaired_value ??
              afterValues[
                index
              ] ??
              null,

            explanation:
              detail?.reason ??
              detail?.explanation ??
              "The selected repair value was applied to this row.",

            why_this_value:
              detail?.why_this_value ??
              [],

            evidence:
              detail?.evidence ??
              detail?.supporting_evidence ??
              [],

            confidence:
              detail?.confidence ??
              metadata.average_confidence,

            proposal_status:
              detail?.proposal_status ??
              "applied",
          })
        )
      : beforeValues.length > 0 ||
          afterValues.length > 0 ||
          affectedRowFallback.length > 0
        ? Array.from(
            {
              length: Math.max(
                beforeValues.length,
                afterValues.length,
                affectedRowFallback.length
              ),
            },
            (_, index) => ({
              row_index:
                affectedRowFallback[
                  index
                ] ??
                index,

              /*
               * Do NOT use || here.
               * 0, false, and "" are valid values.
               * null must remain null.
               */
              original_value:
                beforeValues[
                  index
                ] ?? null,

              repaired_value:
                afterValues[
                  index
                ] ?? null,

              explanation:
                "The selected repair value was applied to this row.",

              why_this_value:
                [],

              evidence:
                [],

              confidence:
                metadata.average_confidence,

              proposal_status:
                "applied",
            })
          )
        : [];

  const safePreview: AffectedRowPreview[] =
    Array.isArray(preview) &&
    preview.length > 0
      ? preview
      : fallbackPreview;

  const primaryGroups =
    normalizeGroups(
      raw?.repair_groups,
      safePreview
    );

  const remainingGroups =
    normalizeGroups(
      raw?.remaining_groups,
      safePreview
    );

  const groups =
    primaryGroups.length > 0
      ? primaryGroups
      : remainingGroups.length > 0
        ? remainingGroups
        : groupRowsByValue(
            safePreview
          );

  const decision =
    raw?.decision ??
    metadata.decision;

  const confidence =
    raw?.confidence ??
    raw?.confidence_score ??
    metadata.confidence ??
    metadata.average_confidence;

  const reasoning =
    raw?.reasoning ??
    raw?.reason ??
    metadata.reasoning ??
    metadata.reason;

  const afterValue =
    raw?.after_value ??
    raw?.user_value ??
    raw?.proposed_value ??
    raw?.replacement_value ??
    raw?.final_replacement_value ??
    metadata.final_replacement_value ??
    metadata.replacement_value ??
    metadata.proposed_value ??
    metadata.after_value ??
    groups[0]?.value ??
    null;

  const beforeValue =
    raw?.before_value ??
    raw?.original_value ??
    metadata.before_value ??
    metadata.original_value ??
    safePreview[0]?.original_value ??
    null;

  let status = String(
    raw?.status ??
      metadata.status ??
      ""
  ).trim();

  const hasProposalData =
    groups.length > 0 ||
    safePreview.length > 0;

  /*
   * A proposal is not automatically a Medical LLM proposal.
   * Statistical Anomalies have their own Human-in-the-Loop workflow.
   * Derive the workflow from the backend taxonomy/method before applying
   * any fallback status.
   */
  const normalizedProposalTaxonomy = String(
    raw?.taxonomy ??
      raw?.detected_taxonomy ??
      metadata.taxonomy ??
      metadata.detected_taxonomy ??
      ""
  )
    .trim()
    .toLowerCase();

  const normalizedProposalMethod = String(
    raw?.repair_method ??
      raw?.recommended_method ??
      metadata.repair_method ??
      ""
  )
    .trim()
    .toLowerCase();

  const isStatisticalProposal =
    normalizedProposalTaxonomy.includes(
      "statistical anomal"
    ) ||
    normalizedProposalMethod.includes(
      "statistical"
    );

  const automaticExecution =
    raw?.automatic_execution === true ||
    metadata.automatic_execution === true ||
    String(
      raw?.execution_mode ??
        metadata.execution_mode ??
        ""
    )
      .trim()
      .toLowerCase() === "fully automatic";

  /*
   * IMPORTANT:
   * A successful Fully Automatic response is never converted
   * into a pending Human-in-the-Loop review, even if an older
   * backend response contains proposal rows or a stale pending
   * status.
   */
  if (
    raw?.success === true &&
    automaticExecution &&
    isStatisticalProposal &&
    !["failed", "error"].includes(
      String(raw?.status ?? "").trim().toLowerCase()
    )
  ) {
    status = "repair_applied";
  }

  if (!status) {
    if (
      String(decision ?? "")
        .toUpperCase() ===
      "REPAIR_FAILED"
    ) {
      status = "repair_failed";
    } else if (
      raw?.success === true &&
      isAppliedStatus(
        raw?.status
      )
    ) {
      status =
        "repair_applied";
    } else if (
      raw?.success === true &&
      !hasProposalData &&
      raw?.repaired_count !==
        undefined
    ) {
      status =
        "repair_applied";
    } else if (
      hasProposalData
    ) {
      status = isStatisticalProposal
        ? "pending_statistical_review"
        : "pending_medical_llm_review";
    } else {
      status =
        "ready_for_repair";
    }
  }

  return {
    ...raw,

    success:
      raw?.success,

    status,

    decision,

    confidence,

    reasoning,

    reason:
      raw?.reason ??
      reasoning,

    evidence:
      raw?.evidence ??
      raw?.supporting_evidence ??
      metadata.evidence ??
      metadata.supporting_evidence,

    repair_explanation:
      raw?.repair_explanation ??
      metadata.repair_explanation ??
      metadata.llm_explanation,

    before_value:
      beforeValue,

    after_value:
      afterValue,

    total_affected_rows:
      raw?.total_affected_rows ??
      metadata.total_affected_rows ??
      safePreview.length,

    repaired_rows:
      raw?.repaired_rows ??
      (
        isAppliedStatus(status)
          ? raw?.repaired_count ?? 0
          : 0
      ),

    repair_failed_rows:
      raw?.repair_failed_rows ??
      (
        isAppliedStatus(status)
          ? 0
          : safePreview.filter(
              (row) =>
                String(
                  row.proposal_status ??
                    ""
                ).toLowerCase() ===
                "repair_failed"
            ).length
      ),

    affected_rows_preview:
      safePreview,

    before_values:
      raw?.before_values ??
      metadata.before_values ??
      beforeValues,

    after_values:
      raw?.after_values ??
      metadata.after_values ??
      afterValues,

    repair_changes:
      raw?.repair_changes ??
      metadata.repair_changes ??
      repairChanges,

    repair_strategy:
      raw?.repair_strategy ??
      metadata.repair_strategy ??
      null,

    repair_groups:
      groups.map(
        (group) => ({
          group_id:
            group.id,

          llm_value:
            group.value,

          row_indices:
            group.rows.map(
              (row) =>
                row.row_index
            ),

          rows:
            group.rows,

          confidence:
            group.confidence,

          proposal_status:
            group.proposalStatus,
        })
      ),

    metadata,
  };
}

/* ============================================================
   PROPOSAL DETECTION
============================================================ */

function hasVisibleProposal(
  result: RepairResult | null
): boolean {
  if (!result) {
    return false;
  }

  const status = String(
    result.status ?? ""
  ).trim().toLowerCase();

  if (
    status === "pending_statistical_review"
  ) {
    return true;
  }

  if (
    isAppliedStatus(
      result.status
    )
  ) {
    return false;
  }

  return (
    result.proposal_pending === true ||
    result.approval_required === true ||
    (
      result.repair_groups?.length ??
      0
    ) > 0 ||
    (
      result.affected_rows_preview
        ?.length ?? 0
    ) > 0
  );
}

function isReadyOnlyResult(
  result: RepairResult | null
): boolean {
  if (!result) {
    return false;
  }

  const status =
    String(
      result.status ?? ""
    ).toLowerCase();

  return [
    "ready_for_repair",
    "ready_for_medical_llm_suggestion",
    "awaiting_llm_suggestion",
  ].includes(status);
}

function isRepairFailedResult(
  result: RepairResult | null
): boolean {
  if (!result) {
    return false;
  }

  return (
    String(
      result.decision ?? ""
    ).toUpperCase() ===
      "REPAIR_FAILED" ||
    String(
      result.status ?? ""
    ).toLowerCase() ===
      "repair_failed"
  );
}

/* ============================================================
   STORAGE
============================================================ */

function createOperationId(
  operation: RepairOperation
): string {
  return [
    operation.column,
    operation.taxonomy,
    operation.repair_method,
    operation.execution_mode,
    operation.timestamp,
  ].join("|");
}

function saveRepairOperation(
  operation: RepairOperation
): void {
  try {
    const raw =
      sessionStorage.getItem(
        REPAIR_OPERATIONS_STORAGE_KEY
      );

    const existing: RepairOperation[] =
      raw ? JSON.parse(raw) : [];

    const id =
      createOperationId(
        operation
      );

    if (
      existing.some(
        (item) =>
          createOperationId(
            item
          ) === id
      )
    ) {
      return;
    }

    sessionStorage.setItem(
      REPAIR_OPERATIONS_STORAGE_KEY,
      JSON.stringify([
        ...existing,
        operation,
      ])
    );
  } catch (error) {
    console.error(
      "Failed to save repair operation:",
      error
    );
  }
}

/**
 * Return the actual values flagged by the anomaly detector.
 * Prefer row-level preview/change details and never invent a value from
 * a replacement candidate or a row index.
 */
function getDetectedOutlierRows(result: RepairResult | null): Array<{
  row_index?: unknown;
  value: unknown;
}> {
  if (!result) return [];

  const metadata = result.metadata ?? {};
  const rowSources = [
    result.affected_rows_preview,
    result.repair_changes,
    (result as any).repair_details,
    metadata.repair_details,
    metadata.repair_changes,
    metadata.affected_rows,
    metadata.outlier_rows,
    metadata.detected_outlier_rows,
    (result as any).outlier_rows,
    (result as any).detected_outlier_rows,
  ];

  const detected: Array<{ row_index?: unknown; value: unknown }> = [];
  const seen = new Set<string>();

  const add = (rowIndex: unknown, value: unknown) => {
    if (value === null || value === undefined || value === "") return;
    const key = `${rowIndex ?? "unknown"}::${formatValue(value)}`;
    if (seen.has(key)) return;
    seen.add(key);
    detected.push({ row_index: rowIndex, value });
  };

  rowSources.forEach((source) => {
    if (!Array.isArray(source)) return;
    source.forEach((row: any, index: number) => {
      if (row === null || row === undefined) return;
      if (typeof row !== "object") {
        add(index, row);
        return;
      }
      const value =
        row.original_value ??
        row.before_value ??
        row.old_value ??
        row.original_outlier_value ??
        row.detected_value ??
        row.outlier_value ??
        row.value;
      add(
        row.row_index ?? row.rowIndex ?? row.index ?? row.row ?? index,
        value
      );
    });
  });

  // Some detector/repair responses expose the original outliers as parallel arrays.
  const parallelArrays = [
    result.before_values,
    metadata.before_values,
    metadata.original_values,
    (result as any).original_values,
    (result as any).outlier_values,
    metadata.outlier_values,
    (result as any).detected_outlier_values,
    metadata.detected_outlier_values,
  ];

  const rowIds =
    (result.affected_rows_preview ?? []).map((row, index) =>
      row.row_index ?? row.rowIndex ?? row.index ?? index
    );

  const beforeArray = parallelArrays.find(
    (candidate) => Array.isArray(candidate) && candidate.length > 0
  ) as unknown[] | undefined;

  if (beforeArray) {
    beforeArray.forEach((value, index) => {
      add(rowIds[index] ?? index, value);
    });
  }

  return detected;
}

/**
 * Build the row-level before/after view for Implausible Values only.
 * This deliberately stays separate from Statistical Anomaly handling and
 * the generic preview used by every other taxonomy.
 *
 * Original values are taken from detector/outlier evidence first. LLM
 * suggestions/applied values are taken from row-level repair data and then
 * from the proposal group value for that row.
 */
function getImplausibleRepairRows(
  result: RepairResult | null,
  previewRows: AffectedRowPreview[],
  groups: ProposalGroup[],
): AffectedRowPreview[] {
  if (!result) return [];

  const metadata = result.metadata ?? {};
  const byRow = new Map<string, AffectedRowPreview>();
  const rowOrder: string[] = [];

  const rowIndexOf = (row: any, fallbackIndex: number) =>
    row?.row_index ?? row?.rowIndex ?? row?.index ?? row?.row ?? fallbackIndex;

  const firstValue = (...values: unknown[]) =>
    values.find((value) => value !== null && value !== undefined && value !== "");

  const upsert = (rowIndex: unknown, patch: Partial<AffectedRowPreview>) => {
    if (rowIndex === null || rowIndex === undefined || rowIndex === "") return;
    const key = String(rowIndex);
    if (!byRow.has(key)) {
      byRow.set(key, { row_index: rowIndex });
      rowOrder.push(key);
    }
    const current = byRow.get(key)!;
    const next = { ...current, ...patch, row_index: rowIndex };

    // Never let an empty placeholder overwrite a real original/suggested value.
    if (patch.original_value === null || patch.original_value === undefined || patch.original_value === "") {
      next.original_value = current.original_value ?? patch.original_value;
    }
    if (patch.repaired_value === null || patch.repaired_value === undefined || patch.repaired_value === "") {
      next.repaired_value = current.repaired_value ?? patch.repaired_value;
    }
    byRow.set(key, next);
  };

  // First collect the preview rows, preserving their row order and explanations.
  previewRows.forEach((row, index) => {
    const rowIndex = rowIndexOf(row, index);
    upsert(rowIndex, {
      ...row,
      original_value: firstValue(
        row.original_value,
        (row as any).before_value,
        (row as any).old_value,
        (row as any).original_outlier_value,
        (row as any).detected_value,
        (row as any).outlier_value,
      ),
      repaired_value: firstValue(
        row.repaired_value,
        row.proposed_value,
        (row as any).final_value,
        (row as any).after_value,
        (row as any).suggested_value,
        (row as any).llm_value,
        (row as any).replacement_value,
      ),
    });
  });

  // Detector-specific sources: these carry the actual implausible values.
  const detectorSources = [
    (result as any).detected_outlier_rows,
    (result as any).outlier_rows,
    (result as any).implausible_rows,
    (result as any).detected_values,
    metadata.detected_outlier_rows,
    metadata.outlier_rows,
    metadata.implausible_rows,
    metadata.detected_implausible_rows,
    metadata.detected_values,
    metadata.outlier_records,
    metadata.affected_rows,
    metadata.repair_details,
    metadata.repair_changes,
    result.repair_changes,
  ];

  detectorSources.forEach((source) => {
    if (!Array.isArray(source)) return;
    source.forEach((row: any, index: number) => {
      if (!row || typeof row !== "object") return;
      const rowIndex = rowIndexOf(row, index);
      const original = firstValue(
        row.original_value,
        row.before_value,
        row.old_value,
        row.original_outlier_value,
        row.detected_value,
        row.outlier_value,
        row.detected_outlier_value,
      );
      const repaired = firstValue(
        row.repaired_value,
        row.final_value,
        row.after_value,
        row.proposed_value,
        row.suggested_value,
        row.llm_suggested_value,
        row.llm_value,
        row.replacement_value,
      );
      upsert(rowIndex, {
        original_value: original,
        repaired_value: repaired,
        explanation: row.explanation ?? row.reason,
        why_this_value: row.why_this_value,
        evidence: row.evidence ?? row.supporting_evidence,
      });
    });
  });

  // Some repair responses provide row values as parallel arrays.
  const originalArrays = [
    result.before_values,
    (result as any).original_values,
    (result as any).outlier_values,
    (result as any).detected_outlier_values,
    metadata.before_values,
    metadata.original_values,
    metadata.outlier_values,
    metadata.detected_outlier_values,
    metadata.detected_implausible_values,
  ];
  const originalArray = originalArrays.find(
    (candidate) => Array.isArray(candidate) && candidate.length > 0,
  ) as unknown[] | undefined;
  if (originalArray) {
    originalArray.forEach((value, index) => {
      const matchingPreview = previewRows[index];
      const rowIndex = matchingPreview
        ? rowIndexOf(matchingPreview, index)
        : index;
      upsert(rowIndex, { original_value: value });
    });
  }

  const repairedArrays = [
    result.after_values,
    metadata.after_values,
    metadata.suggested_values,
    metadata.llm_suggested_values,
    metadata.repaired_values,
  ];
  const repairedArray = repairedArrays.find(
    (candidate) => Array.isArray(candidate) && candidate.length > 0,
  ) as unknown[] | undefined;
  if (repairedArray) {
    repairedArray.forEach((value, index) => {
      const matchingPreview = previewRows[index];
      const rowIndex = matchingPreview
        ? rowIndexOf(matchingPreview, index)
        : index;
      upsert(rowIndex, { repaired_value: value });
    });
  }

  // Attach the LLM's group-level suggested value to every row in that group.
  groups.forEach((group) => {
    group.rows.forEach((row, index) => {
      const rowIndex = rowIndexOf(row, index);
      upsert(rowIndex, {
        ...row,
        repaired_value: firstValue(
          row.repaired_value,
          row.proposed_value,
          (row as any).final_value,
          group.value,
        ),
      });
    });
  });

  // Keep only rows for which at least one real before/after value is available.
  // This avoids rendering unrelated dataset rows as NULL/NULL placeholders.
  return rowOrder
    .map((key) => byRow.get(key)!)
    .filter((row) =>
      (row.original_value !== null && row.original_value !== undefined && row.original_value !== "") ||
      (row.repaired_value !== null && row.repaired_value !== undefined && row.repaired_value !== "")
    );
}

/* ============================================================
   MAIN COMPONENT
============================================================ */


const hybridRepairPageStyles = `
  .hybrid-repair-polished {
    --hr-border: #dbe5f0;
    --hr-border-soft: #e9eff6;
    --hr-text: #172033;
    --hr-muted: #64748b;
    --hr-blue: #1677e8;
    color: var(--hr-text);
  }

  .hybrid-repair-polished > .space-y-6 > * {
    min-width: 0;
  }

  .hybrid-repair-polished h1 {
    letter-spacing: -0.035em;
  }

  .hybrid-repair-polished .rounded-xl,
  .hybrid-repair-polished .rounded-2xl {
    border-color: var(--hr-border);
    box-shadow:
      0 1px 2px rgba(15, 23, 42, 0.025),
      0 8px 24px rgba(15, 23, 42, 0.035);
  }

  .hybrid-repair-polished .summary-card {
    background: linear-gradient(180deg, #ffffff 0%, #fbfdff 100%);
  }

  .hybrid-repair-polished .review-shell {
    overflow: hidden;
    border: 1px solid #d7e3ef;
    border-radius: 18px;
    background: #ffffff;
    box-shadow:
      0 2px 4px rgba(15, 23, 42, 0.03),
      0 14px 36px rgba(15, 23, 42, 0.055);
  }

  .hybrid-repair-polished .review-hero {
    background:
      radial-gradient(circle at 88% 15%, rgba(37, 99, 235, 0.09), transparent 30%),
      linear-gradient(135deg, #f8fbff 0%, #ffffff 58%, #f8fbff 100%);
  }

  .hybrid-repair-polished .review-metric {
    min-height: 92px;
    border: 1px solid #e1e9f2;
    border-radius: 13px;
    background: rgba(255, 255, 255, 0.92);
    padding: 15px 17px;
  }

  .hybrid-repair-polished .review-table-wrap {
    overflow: hidden;
    border: 1px solid #dbe5f0;
    border-radius: 15px;
    background: #fff;
  }

  .hybrid-repair-polished .review-table {
    border-collapse: separate;
    border-spacing: 0;
    table-layout: fixed;
  }

  .hybrid-repair-polished .review-table thead th {
    background: #f6f9fd;
    border-bottom: 1px solid #dbe5f0;
    color: #52657c;
    font-size: 0.66rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    line-height: 1.2;
    text-transform: uppercase;
    white-space: nowrap;
  }

  .hybrid-repair-polished .review-table tbody tr {
    transition: background-color 150ms ease;
  }

  .hybrid-repair-polished .review-table tbody tr:hover {
    background: #fbfdff;
  }

  .hybrid-repair-polished .review-table tbody td {
    border-bottom: 1px solid #edf2f7;
    vertical-align: middle;
  }

  .hybrid-repair-polished .review-table tbody tr:last-child td {
    border-bottom: 0;
  }

  .hybrid-repair-polished .row-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    border: 1px solid #d6e4f5;
    border-radius: 8px;
    background: #f7fbff;
    color: #245a91;
    padding: 5px 8px;
    font-size: 0.72rem;
    font-weight: 700;
  }

  .hybrid-repair-polished .value-pill {
    display: inline-flex;
    max-width: 100%;
    align-items: center;
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 0.76rem;
    font-weight: 750;
    line-height: 1.35;
    overflow-wrap: anywhere;
  }

  .hybrid-repair-polished .proposal-card {
    border: 1px solid #bfe8cf;
    border-radius: 11px;
    background: linear-gradient(135deg, #f2fff6 0%, #f8fffa 100%);
    padding: 11px 13px;
  }

  .hybrid-repair-polished .action-choice {
    min-width: 92px;
    justify-content: center;
    border-radius: 9px;
    padding: 7px 11px;
    transition: all 140ms ease;
  }

  .hybrid-repair-polished .action-choice:hover:not(:disabled) {
    transform: translateY(-1px);
  }

  .hybrid-repair-polished .modify-input {
    width: 100%;
    min-height: 38px;
    border: 1px solid #b9d3f2;
    border-radius: 9px;
    background: #ffffff;
    padding: 8px 10px;
    font-size: 0.75rem;
  }

  .hybrid-repair-polished .modify-input:focus {
    border-color: #60a5fa;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.10);
    outline: none;
  }

  .hybrid-repair-polished .apply-bar {
    border-top: 1px solid #dbe5f0;
    background: linear-gradient(180deg, #f8fbff 0%, #f4f8fc 100%);
  }

  .hybrid-repair-polished .apply-button {
    min-height: 42px;
    border-radius: 10px;
    padding-inline: 18px;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.18);
  }

  .hybrid-repair-polished .workflow-stepper {
    position: relative;
  }

  .hybrid-repair-polished button {
    transition:
      transform 150ms ease,
      box-shadow 150ms ease,
      border-color 150ms ease,
      background-color 150ms ease;
  }

  .hybrid-repair-polished button:hover:not(:disabled) {
    transform: translateY(-1px);
  }

  .hybrid-repair-polished button:active:not(:disabled) {
    transform: translateY(0);
  }

  .hybrid-repair-polished input,
  .hybrid-repair-polished textarea,
  .hybrid-repair-polished select {
    border-color: var(--hr-border);
  }

  .hybrid-repair-polished .overflow-x-auto {
    scrollbar-width: thin;
    scrollbar-color: #cbd5e1 transparent;
  }

  .hybrid-repair-polished .overflow-x-auto::-webkit-scrollbar {
    height: 7px;
  }

  .hybrid-repair-polished .overflow-x-auto::-webkit-scrollbar-thumb {
    background: #cbd5e1;
    border-radius: 999px;
  }

  @media (max-width: 900px) {
    .hybrid-repair-polished {
      padding-bottom: 1rem;
    }
  }
`

export default function HybridRepair() {
  const navigate =
    useNavigate();

  const [
    loading,
    setLoading,
  ] = useState(false);

  const [
    result,
    setResult,
  ] = useState<RepairResult | null>(
    null
  );

  const [
    assessmentContext,
    setAssessmentContext,
  ] =
    useState<AssessmentContext | null>(
      null
    );

  const [
    datasetName,
    setDatasetName,
  ] = useState(
    "Uploaded Dataset"
  );


  const [
    initialized,
    setInitialized,
  ] = useState(false);

  const [
    hasStarted,
    setHasStarted,
  ] = useState(false);

  const [
    groupStates,
    setGroupStates,
  ] =
    useState<
      Record<
        string,
        GroupState
      >
    >({});

  /*
   * CRITICAL FIX:
   *
   * React state `loading` is asynchronous.
   *
   * If a user double-clicks Apply very quickly,
   * two calls can enter applyGroupAction before
   * loading becomes true in the next render.
   *
   * This ref blocks that race condition.
   */
  const reviewRequestInFlight =
    useRef(false);

  /* ============================================================
     LOAD SESSION CONTEXT
  ============================================================ */

  useEffect(() => {
    try {
      const storedAssessment =
        sessionStorage.getItem(
          ASSESSMENT_STORAGE_KEY
        );

      if (storedAssessment) {
        setAssessmentContext(
          JSON.parse(
            storedAssessment
          )
        );
      }

      const storedDataset =
        sessionStorage.getItem(
          DATASET_STORAGE_KEY
        );

      if (storedDataset) {
        setDatasetName(
          storedDataset
        );
      }
    } catch (error) {
      console.error(
        "Failed to load repair context:",
        error
      );
    } finally {
      setInitialized(true);
    }
  }, []);

  /* ============================================================
     START REPAIR
  ============================================================ */

  useEffect(() => {
    if (
      !initialized ||
      !assessmentContext ||
      hasStarted
    ) {
      return;
    }

    setHasStarted(true);

    void handleRunRepair();

    // Intentionally only runs when the initial context
    // becomes available.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    initialized,
    assessmentContext,
    hasStarted,
  ]);

  /* ============================================================
     PROPOSAL GROUPS
  ============================================================ */

  const proposalGroups =
    useMemo(() => {
      if (!result) {
        return [];
      }

      const explicit =
        normalizeGroups(
          result.repair_groups,
          result.affected_rows_preview ?? []
        );

      if (
        explicit.length > 0
      ) {
        return explicit;
      }

      return groupRowsByValue(
        result.affected_rows_preview ??
          []
      );
    }, [result]);

  /* ============================================================
     INITIALIZE GROUP STATE
  ============================================================ */

  useEffect(() => {
    if (
      proposalGroups.length === 0
    ) {
      return;
    }

    setGroupStates(
      (previous) => {
        const next = {
          ...previous,
        };

        proposalGroups.forEach(
          (group) => {
            if (
              !next[group.id]
            ) {
              next[group.id] = {
                selectedRows:
                  new Set(
                    group.rows.map(
                      (
                        row,
                        index
                      ) =>
                        normalizeRowKey(
                          row,
                          index
                        )
                    )
                  ),

                action: null,

                modifiedValue:
                  "",

                repairStrategy:
                  null,

                completed:
                  false,
              };
            }
          }
        );

        /*
         * Remove state for groups that no longer
         * exist in the backend response.
         */
        Object.keys(next).forEach(
          (key) => {
            if (
              !proposalGroups.some(
                (group) =>
                  group.id ===
                  key
              )
            ) {
              delete next[key];
            }
          }
        );

        return next;
      }
    );
  }, [proposalGroups]);

  /* ============================================================
     SAVE SUCCESSFUL OPERATION
  ============================================================ */

  useEffect(() => {
    const mode =
      formatExecutionMode(
        result?.execution_mode ??
          result?.metadata
            ?.execution_mode
      );

    if (
      !result?.success ||
      !isAppliedStatus(
        result.status
      )
    ) {
      return;
    }

    const column =
      result.selected_column ??
      result.column_name ??
      assessmentContext?.selected_column ??
      "Selected Column";

    const taxonomy =
      result.taxonomy ??
      result.detected_taxonomy ??
      assessmentContext
        ?.detected_taxonomies?.[0]
        ?.taxonomy ??
      "Detected Issue";

    saveRepairOperation({
      column,

      taxonomy,

      repair_method:
        result.repair_method ??
        result.recommended_method ??
        "LLM-Based Repair",

      execution_mode:
        mode ||
        "Human-in-the-Loop",

      repaired_count:
        result.repaired_count ??
        result.repaired_rows ??
        0,

      before_value:
        result.before_value ??
        null,

      after_value:
        result.after_value ??
        result.user_value ??
        result.proposed_value ??
        result.replacement_value ??
        null,

      reasoning:
        result.reasoning,

      status:
        "Successful",

      timestamp:
        new Date().toISOString(),

      metadata: {
        ...(result.metadata ?? {}),
        // Persist the row-level evidence with the session operation.
        // Audit must not depend on the backend's scalar before_value.
        affected_rows_preview: result.affected_rows_preview ?? result.metadata?.affected_rows_preview ?? [],
        repair_changes: result.repair_changes ?? result.metadata?.repair_changes ?? [],
        repair_details: result.metadata?.repair_details ?? [],
        before_values: result.before_values ?? result.metadata?.before_values ?? [],
        after_values: result.after_values ?? result.metadata?.after_values ?? [],
        original_values: result.metadata?.original_values ?? [],
        outlier_values: result.metadata?.outlier_values ?? [],
        detected_outlier_values: result.metadata?.detected_outlier_values ?? [],
        detected_outlier_rows: getDetectedOutlierRows(result),
      },
    });
  }, [
    result,
    assessmentContext,
  ]);

  /* ============================================================
     DISPLAY VALUES
  ============================================================ */

  const selectedColumn =
    result?.selected_column ??
    result?.column_name ??
    assessmentContext?.selected_column ??
    "Selected Column";

  const taxonomy =
    result?.taxonomy ??
    result?.detected_taxonomy ??
    assessmentContext
      ?.detected_taxonomies?.[0]
      ?.taxonomy ??
    "Detected Issue";

  const repairMethod =
    result?.repair_method ??
    result?.recommended_method ??
    "LLM-Based Repair";

  const previewRows =
    result?.affected_rows_preview ??
    [];

  const detectedOutlierRows = getDetectedOutlierRows(result);

  const evidenceItems =
    normalizeEvidenceItems(
      result?.evidence ??
        result?.metadata
          ?.evidence ??
        result?.metadata
          ?.supporting_evidence
    );

  const explanation =
    result?.repair_explanation ??
    result?.reasoning ??
    result?.reason ??
    result?.metadata
      ?.repair_explanation ??
    result?.metadata
      ?.llm_explanation;

  const whyThisValue = normalizeWhyPoints(
    result?.why_this_value ??
      result?.metadata?.why_this_value ??
      previewRows?.[0]?.why_this_value
  );

  const affectedRows =
    result?.total_affected_rows ??
    result?.metadata?.total_affected_rows ??
    result?.metadata?.affected_rows_count ??
    (
      Array.isArray(
        result?.metadata?.affected_rows
      )
        ? result.metadata.affected_rows.length
        : undefined
    ) ??
    previewRows.length ??
    result?.repaired_count ??
    0;

  const repairedRows =
    result?.repaired_rows ??
    (
      isAppliedStatus(
        result?.status
      )
        ? result?.repaired_count ??
          0
        : 0
    );

  const executionMode =
    formatExecutionMode(
      result?.execution_mode ??
        result?.metadata
          ?.execution_mode
    );

  const normalizedTaxonomy = String(taxonomy ?? "")
    .toLowerCase()
    .trim();

  const isImplausibleValue = normalizedTaxonomy.includes("implausible");
  const implausibleRepairRows = isImplausibleValue
    ? getImplausibleRepairRows(result, previewRows, proposalGroups)
    : [];

  const unitExplanationGroups =
    normalizedTaxonomy.includes("unit inconsistency") &&
    Array.isArray(
      result?.metadata?.unit_explanation_groups
    )
      ? result.metadata.unit_explanation_groups
      : [];

  const isStatisticalAnomaly =
    normalizedTaxonomy.includes("statistical anomal");

  const statisticalCandidates = {
  mean: roundMeanValue(
    result?.metadata?.mean_replacement_value ??
      result?.metadata?.replacement_candidates?.mean
  ),

  median:
    result?.metadata?.median_replacement_value ??
    result?.metadata?.replacement_candidates?.median ??
    result?.metadata?.replacement_value,
};


  const isAutomaticMode =
    executionMode ===
    "Fully Automatic";

  const automaticSemanticConfirmationRequired =
    result?.automatic_confirmation_required === true ||
    result?.metadata?.automatic_confirmation_required === true;

  const isAutomaticStatisticalRepair =
    isStatisticalAnomaly &&
    (
      isAutomaticMode ||
      result?.automatic_execution === true ||
      result?.metadata?.automatic_execution === true
    );

  /*
   * HUMAN REVIEW:
   *
   * Only show it when there is actually a pending
   * proposal.
   */
  /*
   * Statistical Anomalies have an explicit pending-review status.
   * Do not hide that review panel based on the execution-mode label.
   * The backend status is authoritative: a pending statistical proposal
   * must always expose the Mean / Median / Custom controls.
   */
  const isStatisticalPendingReview =
    String(result?.status ?? "")
      .trim()
      .toLowerCase() ===
    "pending_statistical_review";

  const proposalPending =
    !isAutomaticStatisticalRepair &&
    (
      isStatisticalPendingReview ||
      (!isAutomaticMode &&
        hasVisibleProposal(result))
    );

  const readyOnly =
    isReadyOnlyResult(
      result
    );

  /*
   * IMPORTANT:
   *
   * Successful Human-in-the-Loop responses are
   * considered applied only when backend explicitly
   * returns an applied/success status.
   *
   * This prevents a pending proposal from being
   * incorrectly shown as completed.
   */
  const applied =
    Boolean(
      result?.success &&
        isAppliedStatus(
          result.status
        )
    );

  const repairFailed =
    isRepairFailedResult(
      result
    ) &&
    !proposalPending &&
    !isAutomaticMode &&
    !isAutomaticStatisticalRepair;

  /* ============================================================
     RUN REPAIR
  ============================================================ */

  async function handleRunRepair() {
    if (loading) {
      return;
    }

    try {
      setLoading(true);

      const response =
        await runRepair();

      const normalized =
        normalizeRepairResponse(
          response
        );

      setResult(
        normalized
      );

      if (
        normalized.repair_groups
          ?.length
      ) {
        setGroupStates(
          {}
        );
      }
    } catch (error: any) {
      console.error(
        "Hybrid repair failed:",
        error
      );

      setResult({
        success: false,
        status: "failed",

        message:
          error?.response?.data
            ?.detail ??
          error?.response?.data
            ?.message ??
          error?.message ??
          "Repair failed.",

        error:
          error?.response?.data
            ?.detail ??
          error?.message ??
          "Unknown repair error.",
      });
    } finally {
      setLoading(false);
    }
  }

  /* ============================================================
     FULLY AUTOMATIC SEMANTIC / CONTEXTUAL CONFIRMATION
  ============================================================ */

  async function handleAutomaticSuggestionDecision(
    decision: "approve" | "keep_nan"
  ) {
    if (!result || loading) return;

    try {
      setLoading(true);
      const response = await reviewRepair(
        decision,
        undefined,
        undefined,
        undefined,
        undefined,
        undefined,
        result.proposal_id
      );
      const normalized = normalizeRepairResponse(response);
      setResult(normalized);
    } catch (error: any) {
      console.error("Unable to submit LLM suggestion decision:", error);
      setResult((previous) => previous ? {
        ...previous,
        message: error?.message ?? "Unable to save your decision.",
      } : previous);
    } finally {
      setLoading(false);
    }
  }

  /* ============================================================
     ROW SELECTION
  ============================================================ */

  function toggleRow(
    groupId: string,
    rowKey: string
  ) {
    setGroupStates(
      (previous) => {
        const current =
          previous[groupId];

        if (
          !current ||
          current.completed
        ) {
          return previous;
        }

        const selectedRows =
          new Set(
            current.selectedRows
          );

        if (
          selectedRows.has(
            rowKey
          )
        ) {
          selectedRows.delete(
            rowKey
          );
        } else {
          selectedRows.add(
            rowKey
          );
        }

        return {
          ...previous,

          [groupId]: {
            ...current,
            selectedRows,
          },
        };
      }
    );
  }

  function toggleAllRows(
    group: ProposalGroup
  ) {
    setGroupStates(
      (previous) => {
        const current =
          previous[group.id];

        if (
          !current ||
          current.completed
        ) {
          return previous;
        }

        const allKeys =
          group.rows.map(
            (
              row,
              index
            ) =>
              normalizeRowKey(
                row,
                index
              )
          );

        const allSelected =
          allKeys.length > 0 &&
          allKeys.every(
            (key) =>
              current.selectedRows.has(
                key
              )
          );

        return {
          ...previous,

          [group.id]: {
            ...current,

            selectedRows:
              allSelected
                ? new Set<
                    string
                  >()
                : new Set(
                    allKeys
                  ),
          },
        };
      }
    );
  }

  /* ============================================================
     ACTION SELECTION
  ============================================================ */

  function acceptAllPendingGroups() {
    setGroupStates((previous) => {
      const next = { ...previous };

      proposalGroups.forEach((group) => {
        const current = next[group.id];

        if (current?.completed) {
          return;
        }

        next[group.id] = {
          ...(current ?? {
            selectedRows: new Set<string>(),
            action: null,
            modifiedValue: "",
            repairStrategy: null,
            completed: false,
          }),
          selectedRows: new Set(
            group.rows.map((row, index) =>
              normalizeRowKey(row, index)
            )
          ),
          action: "accept",
        };
      });

      return next;
    });
  }

  function selectAction(
    groupId: string,
    action: ProposalAction
  ) {
    setGroupStates(
      (previous) => {
        const current =
          previous[groupId];

        if (
          !current ||
          current.completed
        ) {
          return previous;
        }

        return {
          ...previous,

          [groupId]: {
            ...current,
            action,
          },
        };
      }
    );
  }

  /* ============================================================
     MODIFY VALUE
  ============================================================ */

  function setModifiedValue(
    groupId: string,
    value: string
  ) {
    setGroupStates(
      (previous) => {
        const current =
          previous[groupId];

        if (
          !current ||
          current.completed
        ) {
          return previous;
        }

        return {
          ...previous,

          [groupId]: {
            ...current,

            /*
             * IMPORTANT:
             * No validation against the LLM value.
             *
             * User can enter:
             * Aspirin
             * Paracetamol
             * ABC123
             * anything else
             *
             * The backend receives exactly this value.
             */
            modifiedValue:
              value,
          },
        };
      }
    );
  }

  function selectStatisticalStrategy(
    groupId: string,
    strategy: Exclude<StatisticalRepairStrategy, null>,
    candidateValue?: unknown
  ) {
    setGroupStates(
      (previous) => {
        const current = previous[groupId];

        if (!current || current.completed) {
          return previous;
        }

        return {
          ...previous,
          [groupId]: {
            ...current,
            action: "modify",
            repairStrategy: strategy,
            modifiedValue:
              strategy === "custom"
                ? current.modifiedValue
                : candidateValue !== undefined &&
                    candidateValue !== null
                  ? String(candidateValue)
                  : current.modifiedValue,
          },
        };
      }
    );
  }

  /* ============================================================
     GET SELECTED ROW INDICES
  ============================================================ */

  function getSelectedRowIndices(
    group: ProposalGroup,
    state: GroupState
  ): number[] {
    return group.rows
      .filter(
        (
          row,
          index
        ) =>
          state.selectedRows.has(
            normalizeRowKey(
              row,
              index
            )
          )
      )
      .map(
        (row) =>
          row.row_index
      )
      .filter(
        (
          value
        ): value is
          number | string =>
          value !==
            undefined &&
          value !== null &&
          value !== ""
      )
      .map(
        (value) =>
          Number(value)
      )
      .filter(
        (value) =>
          !Number.isNaN(
            value
          )
      );
  }

  /* ============================================================
     APPLY ALL REVIEW ACTIONS

     The user makes all Accept / Modify decisions first.
     ONE button at the bottom submits all selected groups.

     Fully Automated mode never enters this function.
  ============================================================ */

  async function applyAllActions() {
    /*
     * ONE UI ACTION / ONE BATCH WORKFLOW
     *
     * The existing backend review endpoint accepts one decision and
     * one row-index list per request. Different value groups can have
     * different Accept/Modify decisions, so the frontend submits those
     * requests sequentially under this ONE button.
     *
     * IMPORTANT FIX:
     * Every backend response is MERGED into one cumulative result.
     * We never replace the result with only the last group's response.
     * This is what prevents the UI from showing only the final repaired
     * row/group when several groups were reviewed.
     */
    if (
      loading ||
      reviewRequestInFlight.current
    ) {
      return;
    }

    if (proposalGroups.length === 0) {
      window.alert(
        "There are no proposed values available to review."
      );
      return;
    }

    /* ------------------------------------------------------------
       VALIDATE EVERYTHING BEFORE THE FIRST REQUEST
    ------------------------------------------------------------ */
    for (const group of proposalGroups) {
      const state = groupStates[group.id];

      if (!state || state.completed) {
        continue;
      }

      if (isStatisticalAnomaly) {
        if (!state.repairStrategy) {
          window.alert("Please select a statistical repair strategy.");
          return;
        }

        if (
          state.repairStrategy === "custom" &&
          !state.modifiedValue.trim()
        ) {
          window.alert("Please enter a custom numerical replacement value.");
          return;
        }
      } else {
        if (state.selectedRows.size === 0) {
          window.alert(
            `Please select at least one row for the value "${formatValue(
              group.value
            )}".`
          );
          return;
        }

        if (!state.action) {
          window.alert(
            `Please choose Accept or Modify for the value "${formatValue(
              group.value
            )}".`
          );
          return;
        }

        /* Modify accepts any non-empty user-entered value. */
        if (
          state.action === "modify" &&
          !state.modifiedValue.trim()
        ) {
          window.alert(
            `Please enter a replacement value for the value "${formatValue(
              group.value
            )}".`
          );
          return;
        }
      }

      const rowIndices = isStatisticalAnomaly
        ? group.rows
            .map((row) => row.row_index)
            .filter(
              (value): value is number | string =>
                value !== undefined && value !== null && value !== ""
            )
            .map((value) => Number(value))
            .filter((value) => !Number.isNaN(value))
        : getSelectedRowIndices(
            group,
            state
          );

      if (rowIndices.length === 0) {
        window.alert(
          `The selected rows for "${formatValue(
            group.value
          )}" do not contain valid row indices.`
        );
        return;
      }
    }

    /* Snapshot the pending groups before any async work begins. */
    const pendingGroups = proposalGroups.filter(
      (group) => !groupStates[group.id]?.completed
    );

    if (pendingGroups.length === 0) {
      window.alert(
        "All proposed value groups have already been reviewed."
      );
      return;
    }

    reviewRequestInFlight.current = true;
    setLoading(true);

    try {
      let currentProposalId = result?.proposal_id;

      /*
       * Start with the original proposal response and accumulate every
       * successful review response into it.
       */
      let cumulativeResult: RepairResult = {
        ...(result ?? {}),
        affected_rows_preview: [
          ...(result?.affected_rows_preview ?? []),
        ],
        repair_changes: [
          ...(result?.repair_changes ?? []),
        ],
        before_values: [
          ...(result?.before_values ?? []),
        ],
        after_values: [
          ...(result?.after_values ?? []),
        ],
      };

      /*
       * Rows explicitly submitted by the user are the authoritative set
       * of rows that this batch has applied. This also works when the
       * backend response contains only the current/last group.
       */
      const appliedRowKeys = new Set<string>();

      /* Existing successful rows, if any, are retained. */
      if (
        isAppliedStatus(
          cumulativeResult.status
        )
      ) {
        for (const row of cumulativeResult.affected_rows_preview ?? []) {
          if (
            row.row_index !== undefined &&
            row.row_index !== null
          ) {
            appliedRowKeys.add(
              String(row.row_index)
            );
          }
        }
      }

      /* ----------------------------------------------------------
         SMALL LOCAL MERGE HELPERS
      ---------------------------------------------------------- */
      const rowKey = (row: AffectedRowPreview, index: number) => {
        if (
          row.row_index !== undefined &&
          row.row_index !== null
        ) {
          return String(row.row_index);
        }
        return `fallback-${index}-${formatValue(
          row.original_value
        )}-${formatValue(row.repaired_value)}`;
      };

      const mergeRows = (
        existing: AffectedRowPreview[],
        incoming: AffectedRowPreview[]
      ): AffectedRowPreview[] => {
        const merged = [...existing];
        const positions = new Map<string, number>();

        merged.forEach((row, index) => {
          positions.set(rowKey(row, index), index);
        });

        incoming.forEach((row, index) => {
          const key = rowKey(row, index);
          const existingIndex = positions.get(key);

          if (existingIndex === undefined) {
            positions.set(key, merged.length);
            merged.push(row);
          } else {
            /*
             * Prefer the newest backend information for a row while
             * retaining fields that the newest response omitted.
             */
            merged[existingIndex] = {
              ...merged[existingIndex],
              ...row,
            };
          }
        });

        return merged;
      };

      const changeKey = (change: any, index: number) => {
        if (
          change?.row_index !== undefined &&
          change?.row_index !== null
        ) {
          return String(change.row_index);
        }
        return `change-${index}-${formatValue(
          change?.before_value ?? change?.original_value
        )}-${formatValue(
          change?.after_value ?? change?.repaired_value ?? change?.replacement_value
        )}`;
      };

      const mergeChanges = (
        existing: Array<any>,
        incoming: Array<any>
      ): Array<any> => {
        const merged = [...existing];
        const positions = new Map<string, number>();

        merged.forEach((change, index) => {
          positions.set(changeKey(change, index), index);
        });

        incoming.forEach((change, index) => {
          const key = changeKey(change, index);
          const existingIndex = positions.get(key);

          if (existingIndex === undefined) {
            positions.set(key, merged.length);
            merged.push(change);
          } else {
            merged[existingIndex] = {
              ...merged[existingIndex],
              ...change,
            };
          }
        });

        return merged;
      };

      const mergeUnknownArray = (
        existing: unknown[],
        incoming: unknown[]
      ): unknown[] => [
        ...existing,
        ...incoming,
      ];

      if (!isStatisticalAnomaly) {
        /*
         * Medical LLM review is submitted as ONE backend transaction.
         * The server validates all row IDs against the pending proposal before
         * applying any changes, then clears the proposal once at the end.
         */
        const reviewGroups = pendingGroups.map((group) => {
          const state = groupStates[group.id];
          if (!state) {
            throw new Error(`Review state is missing for group ${group.id}.`);
          }
          const rowIndices = getSelectedRowIndices(group, state);
          const decision = state.action === "accept" ? "approve" as const : "modify" as const;
          return {
            decision,
            row_indices: rowIndices,
            ...(decision === "modify"
              ? { new_value: state.modifiedValue.trim() }
              : {}),
          };
        });

        const response = await reviewRepairBatch(
          reviewGroups,
          currentProposalId,
        );
        const normalized = normalizeRepairResponse(response);

        if (
          normalized.success === false ||
          normalized.status === "failed" ||
          normalized.status === "repair_failed"
        ) {
          setResult({
            ...cumulativeResult,
            ...normalized,
            status: "failed",
            success: false,
          });
          return;
        }

        for (const group of pendingGroups) {
          const state = groupStates[group.id];
          getSelectedRowIndices(group, state).forEach((index) => {
            appliedRowKeys.add(String(index));
          });
        }

        cumulativeResult = {
          ...cumulativeResult,
          ...normalized,
          proposal_id: normalized.proposal_id ?? currentProposalId,
          affected_rows_preview: mergeRows(
            cumulativeResult.affected_rows_preview ?? [],
            normalized.affected_rows_preview ?? [],
          ),
          repair_changes: mergeChanges(
            cumulativeResult.repair_changes ?? [],
            normalized.repair_changes ?? [],
          ),
        };

        setGroupStates((previous) => {
          const next = { ...previous };
          for (const group of pendingGroups) {
            next[group.id] = {
              ...(next[group.id] ?? groupStates[group.id]),
              completed: true,
            };
          }
          return next;
        });
        setResult(cumulativeResult);
      } else {
        for (const group of pendingGroups) {
          const state = groupStates[group.id];

          if (!state) {
            continue;
          }

          const rowIndices = getSelectedRowIndices(
            group,
            state
          );

          const decision = isStatisticalAnomaly
            ? "modify"
            : state.action === "accept"
              ? "approve"
              : "modify";

          /*
           * For Statistical Anomalies, `modifiedValue` is the exact value
           * selected by the reviewer (Mean/Median) or entered as Custom.
           * Send that exact value to the backend. Do not reconstruct it
           * from the raw statistical candidate because the UI intentionally
           * rounds the displayed Mean to a whole number.
           */
          const newValue = isStatisticalAnomaly
            ? state.repairStrategy === "knn"
              ? undefined
              : state.modifiedValue.trim()
            : state.action === "modify"
              ? state.modifiedValue.trim()
              : undefined;

          const response = await reviewRepair(
            decision,
            newValue,
            undefined,
            undefined,
            undefined,
            undefined,
            currentProposalId,
            undefined,
            undefined,
            rowIndices,
            isStatisticalAnomaly
              ? (state.repairStrategy ?? undefined)
              : undefined
          );

          let normalized = normalizeRepairResponse(
            response
          );

          /*
           * HUMAN MODIFY IS AUTHORITATIVE.
           *
           * The backend is the source of truth and should already return the
           * committed value. This small client-side normalization is an
           * additional guard for the cumulative review state: if an older
           * backend response only returns the original LLM proposal, do not
           * let that stale proposal overwrite the value the reviewer just
           * entered. This is especially important for Unit Inconsistency, where
           * the same grouped proposal is reviewed row-by-row.
           */
          if (
            decision === "modify" &&
            newValue !== undefined
          ) {
            const submittedRows = new Set(
              rowIndices.map((index) => String(index))
            );

            const adjustedRows = (
              normalized.affected_rows_preview ?? []
            ).map((row: any) => {
              if (!submittedRows.has(String(row?.row_index))) {
                return row;
              }

              return {
                ...row,
                repaired_value: newValue,
                final_value: newValue,
                user_modified_value: newValue,
                human_decision: "modified",
                repair_source: "Human Reviewer",
              };
            });

            normalized = {
              ...normalized,
              affected_rows_preview: adjustedRows,
              user_value: newValue,
              after_value: newValue,
            };
          }

          /* Never continue after an explicit backend failure. */
          if (
            normalized.success === false ||
            normalized.status === "failed"
          ) {
            /*
             * Preserve everything already applied before the failure and
             * expose the failure message. This is much safer than replacing
             * the complete result with a response containing only one group.
             */
            setResult({
              ...cumulativeResult,
              ...normalized,
              status: "failed",
              success: false,
              proposal_id:
                normalized.proposal_id ??
                currentProposalId,
              total_affected_rows:
                cumulativeResult.total_affected_rows ??
                normalized.total_affected_rows,
              affected_rows_preview:
                cumulativeResult.affected_rows_preview ?? [],
              repair_changes:
                cumulativeResult.repair_changes ?? [],
            });

            return;
          }

          currentProposalId =
            normalized.proposal_id ??
            currentProposalId;

          /*
           * Add the rows that the user actually submitted. Do not infer
           * that every row in the group was selected.
           */
          rowIndices.forEach((index) => {
            appliedRowKeys.add(String(index));
          });

          /* --------------------------------------------------------
             CUMULATIVE RESPONSE MERGE
          -------------------------------------------------------- */
          cumulativeResult = {
            ...cumulativeResult,
            ...normalized,

            /* Keep stable workflow/context fields. */
            selected_column:
              normalized.selected_column ??
              cumulativeResult.selected_column,
            column_name:
              normalized.column_name ??
              cumulativeResult.column_name,
            taxonomy:
              normalized.taxonomy ??
              cumulativeResult.taxonomy,
            detected_taxonomy:
              normalized.detected_taxonomy ??
              cumulativeResult.detected_taxonomy,
            repair_method:
              normalized.repair_method ??
              cumulativeResult.repair_method,
            recommended_method:
              normalized.recommended_method ??
              cumulativeResult.recommended_method,
            execution_mode:
              normalized.execution_mode ??
              cumulativeResult.execution_mode,
            confidence:
              normalized.confidence ??
              cumulativeResult.confidence,
            proposal_id: currentProposalId,

            /*
             * CRITICAL: merge instead of overwrite.
             */
            affected_rows_preview:
              mergeRows(
                cumulativeResult.affected_rows_preview ?? [],
                normalized.affected_rows_preview ?? []
              ),

            repair_changes:
              mergeChanges(
                cumulativeResult.repair_changes ?? [],
                normalized.repair_changes ?? []
              ),

            before_values:
              mergeUnknownArray(
                cumulativeResult.before_values ?? [],
                normalized.before_values ?? []
              ),

            after_values:
              mergeUnknownArray(
                cumulativeResult.after_values ?? [],
                normalized.after_values ?? []
              ),
          };

          /*
           * A successful group is now completed. Keep its decision state
           * so the user can see which group has already been processed.
           */
          setGroupStates((previous) => ({
            ...previous,
            [group.id]: {
              ...(previous[group.id] ?? state),
              completed: true,
            },
          }));

          /*
           * Keep the cumulative result in React state during the batch too.
           * If the next request takes time, the UI still retains all prior
           * repaired rows rather than flashing to only the latest group.
           */
          setResult(cumulativeResult);
        }

      }

      /* ----------------------------------------------------------
         FINAL CUMULATIVE COUNTS
      ---------------------------------------------------------- */
      const cumulativePreview =
        cumulativeResult.affected_rows_preview ?? [];

      const submittedAppliedCount =
        appliedRowKeys.size;

      const backendRepairedCount =
        Number(cumulativeResult.repaired_rows ?? 0);

      const finalRepairedCount =
        Math.max(
          submittedAppliedCount,
          backendRepairedCount,
          Number(cumulativeResult.repaired_count ?? 0)
        );

      cumulativeResult = {
        ...cumulativeResult,
        success:
          cumulativeResult.success ?? true,
        status:
          isAppliedStatus(cumulativeResult.status)
            ? cumulativeResult.status
            : "repair_applied",
        proposal_id: currentProposalId,

        /*
         * Preserve the original total affected count. If it was not
         * supplied, use the cumulative unique preview count.
         */
        total_affected_rows:
          cumulativeResult.total_affected_rows ??
          cumulativePreview.length,

        repaired_count: finalRepairedCount,
        repaired_rows: finalRepairedCount,
        repair_failed_rows:
          cumulativeResult.repair_failed_rows ?? 0,

        affected_rows_preview: cumulativePreview,
      };

      setResult(cumulativeResult);
    } catch (error: any) {
      console.error(
        "Human review batch failed:",
        error
      );

      const message =
        error?.response?.data?.detail ??
        error?.response?.data?.message ??
        error?.message ??
        "Unable to apply the selected review actions.";

      setResult((previous) => ({
        ...(previous ?? {}),
        success: false,
        status: "failed",
        message,
        error: message,
      }));
    } finally {
      reviewRequestInFlight.current = false;
      setLoading(false);
    }
  }

  /* ============================================================
     NAVIGATION
  ============================================================ */

  function repairAnotherColumn() {
    navigate(
      "/columns"
    );
  }

  function finishRepairProcess() {
    navigate(
      "/explainability"
    );
  }

  /* ============================================================
     RENDER
  ============================================================ */

  return (
    <AppLayout>
      <style>{hybridRepairPageStyles}</style>
      <div className="hybrid-repair-polished space-y-6">

        {/* ======================================================
            HEADER
        ====================================================== */}

        <div>
          <div className="mb-1 flex items-center gap-2 text-sm font-medium text-blue-600">
            <span>
              Step 6 of 9
            </span>

            <span className="text-slate-300">
              •
            </span>

            <span>
              Data Quality Workflow
            </span>
          </div>

          <h1 className="text-3xl font-bold tracking-tight">
            Hybrid Repair
          </h1>

          <p className="mt-1 text-slate-500">
            Execute the recommended repair strategy and review the repair outcome.
          </p>
        </div>

        {/* ======================================================
            WORKFLOW
        ====================================================== */}

        <div className="rounded-xl border bg-white px-5 py-5 shadow-sm">
          <div className="flex items-start justify-between">

            {WORKFLOW_STEPS.map(
              (
                step,
                index
              ) => {
                const completed =
                  index < 5;

                const current =
                  index === 5;

                return (
                  <div
                    key={step}
                    className="flex flex-1 items-start"
                  >

                    <div className="flex min-w-[60px] flex-col items-center">

                      <div
                        className={`flex h-8 w-8 items-center justify-center rounded-full border-2 ${
                          completed
                            ? "border-green-500 bg-green-50 text-green-600"
                            : current
                              ? "border-blue-600 bg-blue-600 text-white"
                              : "border-slate-300 bg-white text-slate-400"
                        }`}
                      >
                        {completed ? (
                          <Check
                            size={16}
                          />
                        ) : current ? (
                          <span className="text-xs font-semibold">
                            6
                          </span>
                        ) : (
                          <Circle
                            size={10}
                          />
                        )}
                      </div>

                      <span
                        className={`mt-2 text-center text-xs ${
                          current
                            ? "font-semibold text-blue-600"
                            : "text-slate-600"
                        }`}
                      >
                        {step}
                      </span>

                    </div>

                    {index <
                      WORKFLOW_STEPS.length -
                        1 && (
                      <div
                        className={`mt-4 h-[2px] flex-1 ${
                          index < 5
                            ? "bg-green-500"
                            : "bg-slate-200"
                        }`}
                      />
                    )}

                  </div>
                );
              }
            )}

          </div>
        </div>

        {/* ======================================================
            SUMMARY
        ====================================================== */}

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">

          <SummaryCard
            icon={
              <Database
                size={20}
              />
            }
            iconClass="bg-blue-50 text-blue-600"
            label="Dataset"
            value={datasetName}
          />

          <SummaryCard
            icon={
              <GitCompareArrows
                size={20}
              />
            }
            iconClass="bg-green-50 text-green-600"
            label="Selected Column"
            value={selectedColumn}
          />

          <SummaryCard
            icon={
              <AlertTriangle
                size={20}
              />
            }
            iconClass="bg-orange-50 text-orange-600"
            label="Detected Issue"
            value={taxonomy}
            valueClass="text-orange-600"
          />

          <SummaryCard
            icon={
              <Wrench
                size={20}
              />
            }
            iconClass="bg-purple-50 text-purple-600"
            label="Repair Method"
            value={repairMethod}
          />

        </div>

        {/* ======================================================
            EXECUTION
        ====================================================== */}

        <div className="rounded-xl border bg-white p-6 shadow-sm">

          <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">

            <div>
              <h2 className="text-lg font-semibold">
                Execute Hybrid Repair
              </h2>

              <p className="mt-1 text-sm text-slate-500">
                Generate the evidence-based LLM proposals without changing the dataset until the user reviews them.
              </p>
            </div>

            <Button
              onClick={
                handleRunRepair
              }
              disabled={
                loading
              }
              className="gap-2"
            >
              <Sparkles
                size={16}
              />

              {loading
                ? "Generating..."
                : result
                  ? "Generate / Refresh Proposal"
                  : "Run Hybrid Repair"}
            </Button>

          </div>

          {loading && (
            <div className="mt-5 rounded-lg border border-blue-100 bg-blue-50/60 p-4">

              <div className="flex items-center gap-2 text-sm font-medium text-blue-700">
                <Sparkles
                  size={17}
                  className="animate-pulse"
                />

                Generating evidence-based suggestion...
              </div>

              <div className="mt-3 h-2 overflow-hidden rounded-full bg-blue-100">

                <div className="h-full w-1/3 animate-pulse rounded-full bg-blue-600" />

              </div>

            </div>
          )}

        </div>

        {/* ======================================================
            READY
        ====================================================== */}

        {readyOnly &&
          !loading && (
            <div className="rounded-xl border border-blue-200 bg-blue-50 p-6 shadow-sm">

              <div className="flex items-start gap-4">

                <div className="rounded-full bg-blue-100 p-3 text-blue-600">
                  <Sparkles
                    size={24}
                  />
                </div>

                <div className="flex-1">

                  <h2 className="text-xl font-semibold text-blue-900">
                    Ready to Generate LLM Suggestions
                  </h2>

                  <p className="mt-2 text-sm leading-6 text-blue-800">
                    The repair context is ready, but no value proposal was returned yet. Use the button above to generate the proposal.
                  </p>

                  {result?.message && (
                    <p className="mt-3 rounded-lg bg-white p-3 text-sm text-slate-700">
                      {result.message}
                    </p>
                  )}

                </div>

              </div>

            </div>
          )}

        {/* ======================================================
            FULLY AUTOMATIC SEMANTIC / CONTEXTUAL CONFIRMATION
        ====================================================== */}

        {automaticSemanticConfirmationRequired && !loading && (
          <div className="rounded-xl border border-violet-200 bg-violet-50/70 p-6 shadow-sm">
            <div className="flex items-start gap-3">
              <div className="rounded-full bg-violet-100 p-3 text-violet-700">
                <Sparkles size={22} />
              </div>
              <div className="min-w-0 flex-1">
                <h2 className="text-lg font-semibold text-slate-900">
                  Review the LLM-Suggested Values
                </h2>
                <p className="mt-2 text-sm leading-6 text-slate-700">
                  The Fully Automatic method has generated replacement suggestions for the missing values in <strong>{selectedColumn}</strong>.
                  Should these suggested values be included in the dataset, or should the missing values remain NaN?
                </p>
                {explanation && (
                  <p className="mt-3 rounded-lg border border-violet-100 bg-white p-3 text-sm leading-6 text-slate-700">
                    {formatValue(explanation)}
                  </p>
                )}
                {previewRows.length > 0 && (
                  <div className="mt-4 overflow-hidden rounded-lg border border-violet-100 bg-white">
                    <div className="border-b border-violet-100 px-4 py-3 text-sm font-semibold text-slate-800">
                      LLM Suggested Replacements ({previewRows.length} rows)
                    </div>
                    <div className="max-h-72 overflow-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="sticky top-0 bg-slate-50 text-slate-600">
                          <tr>
                            <th className="px-4 py-2">Row</th>
                            <th className="px-4 py-2">Current Value</th>
                            <th className="px-4 py-2">LLM Suggested Value</th>
                          </tr>
                        </thead>
                        <tbody>
                          {previewRows.map((row, index) => (
                            <tr key={`${String(row.row_index ?? index)}-${index}`} className="border-t border-slate-100">
                              <td className="px-4 py-2">{formatValue(row.row_index ?? index)}</td>
                              <td className="px-4 py-2">{formatValue(row.original_value ?? "NaN")}</td>
                              <td className="px-4 py-2 font-semibold text-violet-700">{formatValue(row.proposed_value ?? row.repaired_value ?? row.final_value ?? "No suggestion")}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
                <div className="mt-5 flex flex-wrap gap-3">
                  <Button
                    onClick={() => void handleAutomaticSuggestionDecision("approve")}
                    disabled={loading}
                    className="gap-2"
                  >
                    <CheckCircle2 size={16} />
                    Include LLM Suggestions
                  </Button>
                  <Button
                    variant="outline"
                    onClick={() => void handleAutomaticSuggestionDecision("keep_nan")}
                    disabled={loading}
                    className="gap-2"
                  >
                    <XCircle size={16} />
                    Keep NaN Values
                  </Button>
                </div>
                <p className="mt-3 text-xs text-slate-500">
                  No dataset values are changed until you choose. Keeping NaN writes the literal NaN value into the affected cells in the selected column.
                </p>
              </div>
            </div>
          </div>
        )}

        {/* ======================================================
            HUMAN REVIEW
        ====================================================== */}

        {proposalPending &&
          !loading && (
            <HumanReviewPanel
              groups={
                proposalGroups
              }
              groupStates={
                groupStates
              }
              loading={
                loading ||
                reviewRequestInFlight.current
              }
              explanation={
                explanation
              }
              whyThisValue={
                whyThisValue
              }
              evidenceItems={
                evidenceItems
              }
              affectedRows={
                affectedRows
              }
              confidence={
                result?.confidence
              }
              isStatisticalAnomaly={
                isStatisticalAnomaly
              }
              statisticalCandidates={
                statisticalCandidates
              }
              knnCandidates={(result?.metadata?.knn_candidates as Record<string, any> | undefined) ?? {}}
              unitExplanationGroups={
                unitExplanationGroups
              }
              onToggleRow={
                toggleRow
              }
              onToggleAllRows={
                toggleAllRows
              }
              onSelectAction={
                selectAction
              }
              onAcceptAllPendingGroups={
                acceptAllPendingGroups
              }
              onSetModifiedValue={
                setModifiedValue
              }
              onSelectStatisticalStrategy={
                selectStatisticalStrategy
              }
              onApplyAllActions={
                applyAllActions
              }
            />
          )}

        {/* ======================================================
            REPAIR_FAILED
        ====================================================== */}

        {repairFailed &&
          !loading && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-6 shadow-sm">

              <div className="flex items-start gap-4">

                <div className="rounded-full bg-amber-100 p-3 text-amber-600">
                  <AlertTriangle
                    size={24}
                  />
                </div>

                <div>

                  <h2 className="text-xl font-semibold text-amber-900">
                    LLM Could Not Determine a Safe Value
                  </h2>

                  <p className="mt-2 text-sm leading-6 text-amber-800">
                    The available record-level evidence was not sufficient to determine a safe replacement.
                  </p>

                  {explanation && (
                    <div className="mt-4 rounded-lg border border-amber-200 bg-white p-4">

                      <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                        Explanation
                      </p>

                      <p className="mt-2 whitespace-pre-wrap text-sm leading-6 text-slate-700">
                        {formatValue(
                          explanation
                        )}
                      </p>

                    </div>
                  )}

                </div>

              </div>

            </div>
          )}

        {/* ======================================================
            FAILED
        ====================================================== */}

        {result?.status ===
          "failed" &&
          !loading && (
            <div className="rounded-xl border border-red-200 bg-red-50 p-6 shadow-sm">

              <div className="flex items-start gap-4">

                <div className="rounded-full bg-red-100 p-3 text-red-600">
                  <XCircle
                    size={24}
                  />
                </div>

                <div>

                  <h2 className="text-xl font-semibold text-red-800">
                    Repair Failed
                  </h2>

                  <p className="mt-2 whitespace-pre-wrap text-sm leading-6 text-red-700">
                    {result.message ??
                      result.error ??
                      "The repair operation could not be completed."}
                  </p>

                </div>

              </div>

            </div>
          )}

        {/* ======================================================
            SUCCESSFUL REPAIR
        ====================================================== */}

        {applied && (
          <div className="space-y-6">

            <div className="rounded-xl border border-green-200 bg-green-50 p-6 shadow-sm">

              <div className="flex items-center gap-4">

                <div className="rounded-full bg-green-100 p-3 text-green-600">
                  <CheckCircle2
                    size={28}
                  />
                </div>

                <div>

                  <h2 className="text-lg font-semibold text-green-800">
                    Repair Completed Successfully
                  </h2>

                  <p className="mt-1 text-sm text-green-700">
                    The selected repair was validated and applied to the dataset.
                  </p>

                </div>

              </div>

            </div>

            {isStatisticalAnomaly ? (
              <StatisticalAnomalySummary
                beforeValue={result?.before_value}
                detectedValues={detectedOutlierRows}
                afterValue={
                  result?.user_value ??
                  result?.metadata?.final_replacement_value ??
                  result?.after_value
                }
                meanValue={statisticalCandidates.mean}
                medianValue={statisticalCandidates.median}
                selectedStrategy={result?.repair_strategy ?? result?.metadata?.repair_strategy}
                affectedRows={affectedRows}
                executionMode={executionMode}
              />
            ) : isImplausibleValue ? (
              implausibleRepairRows.length > 0 ? (
                <AffectedRowsTable
                  rows={implausibleRepairRows}
                  total={implausibleRepairRows.length}
                />
              ) : (
                <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
                  The repair response did not include row-level original outlier values and LLM suggestions for this Implausible Values repair.
                </div>
              )
            ) : previewRows.length > 0 ? (
              <AffectedRowsTable
                rows={previewRows}
                total={affectedRows}
                isUnitInconsistency={normalizedTaxonomy.includes("unit inconsistency")}
              />
            ) : null}

            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">

              <MetricInfo
                icon={
                  <Wrench
                    size={17}
                  />
                }
                label="Repair Method"
                value={
                  repairMethod
                }
              />

              <MetricInfo
                icon={
                  <Rows3
                    size={17}
                  />
                }
                label="Rows Repaired"
                value={String(
                  repairedRows
                )}
              />

              <MetricInfo
                icon={
                  <ShieldCheck
                    size={17}
                  />
                }
                label="Confidence Score"
                value={formatConfidence(
                  result?.confidence
                )}
                valueClass="text-green-600"
              />

              <MetricInfo
                icon={
                  <ShieldCheck
                    size={17}
                  />
                }
                label="Repair Status"
                value="Successful"
                valueClass="text-green-600"
              />

            </div>

            <div className="rounded-xl border border-blue-200 bg-gradient-to-r from-blue-50 to-slate-50 p-6 shadow-sm">

              <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">

                <div className="flex items-start gap-4">

                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-blue-100 text-blue-600">
                    <Wrench
                      size={21}
                    />
                  </div>

                  <div>

                    <h2 className="text-lg font-semibold text-slate-900">
                      Continue Repair Process
                    </h2>

                    <p className="mt-1 max-w-2xl text-sm leading-6 text-slate-600">
                      Review the detailed reasoning in the next layer, or return to the column selection step to repair another column.
                    </p>

                  </div>

                </div>

                <div className="flex shrink-0 flex-col gap-3 sm:flex-row">

                  <Button
                    variant="outline"
                    onClick={
                      repairAnotherColumn
                    }
                    className="gap-2 border-slate-300 bg-white"
                  >
                    <Wrench
                      size={16}
                    />

                    Repair Another Column
                  </Button>

                  <Button
                    onClick={
                      finishRepairProcess
                    }
                    className="gap-2"
                  >
                    Continue to Explainability

                    <ArrowRight
                      size={17}
                    />
                  </Button>

                </div>

              </div>

            </div>

          </div>
        )}

        {/* ======================================================
            FALLBACK RESPONSE
        ====================================================== */}

        {!loading &&
          result &&
          !proposalPending &&
          !readyOnly &&
          !applied &&
          !repairFailed &&
          result.status !==
            "failed" && (
            <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">

              <div className="flex items-start gap-4">

                <div className="rounded-full bg-slate-100 p-3 text-slate-600">
                  <Wrench
                    size={22}
                  />
                </div>

                <div className="flex-1">

                  <h2 className="text-lg font-semibold">
                    Repair Response Received
                  </h2>

                  <p className="mt-1 text-sm text-slate-500">
                    The backend returned a state that does not require an empty screen. You can refresh the proposal using the button above.
                  </p>

                  <div className="mt-4 grid gap-3 md:grid-cols-2">

                    <MetricInfo
                      icon={
                        <ShieldCheck
                          size={17}
                        />
                      }
                      label="Status"
                      value={String(
                        result.status ??
                          "Unknown"
                      )}
                    />

                    <MetricInfo
                      icon={
                        <Rows3
                          size={17}
                        />
                      }
                      label="Affected Rows"
                      value={String(
                        affectedRows
                      )}
                    />

                  </div>

                  {result.message && (
                    <p className="mt-4 rounded-lg bg-slate-50 p-4 text-sm text-slate-700">
                      {result.message}
                    </p>
                  )}

                </div>

              </div>

            </div>
          )}

      </div>
    </AppLayout>
  );
}

/* ============================================================
   HUMAN REVIEW PANEL
============================================================ */

function HumanReviewPanel({
  groups,
  groupStates,
  loading,
  explanation,
  whyThisValue,
  evidenceItems,
  affectedRows,
  confidence,
  isStatisticalAnomaly = false,
  statisticalCandidates,
  knnCandidates = {},
  onToggleRow,
  onToggleAllRows,
  onSelectAction,
  onAcceptAllPendingGroups,
  onSetModifiedValue,
  onSelectStatisticalStrategy,
  onApplyAllActions,
  unitExplanationGroups = [],
}: {
  groups: ProposalGroup[];
  groupStates: Record<string, GroupState>;
  loading: boolean;
  explanation?: unknown;
  whyThisValue: string[];
  evidenceItems: string[];
  affectedRows: number;
  confidence?: string | number;
  isStatisticalAnomaly?: boolean;
  statisticalCandidates?: {
    mean?: unknown;
    median?: unknown;
  };
  knnCandidates?: {
    available?: boolean;
    selected_k?: number;
    validation_mae?: number;
    feature_columns?: string[];
    row_values?: Record<string, number>;
    unavailable_rows?: Array<string | number>;
    message?: string;
  };
  unitExplanationGroups?: any[];
  onToggleRow: (groupId: string, rowKey: string) => void;
  onToggleAllRows: (group: ProposalGroup) => void;
  onSelectAction: (groupId: string, action: ProposalAction) => void;
  onAcceptAllPendingGroups: () => void;
  onSetModifiedValue: (groupId: string, value: string) => void;
  onSelectStatisticalStrategy: (
    groupId: string,
    strategy: Exclude<StatisticalRepairStrategy, null>,
    candidateValue?: unknown
  ) => void;
  onApplyAllActions: () => void;
}) {
  const reviewedCount = groups.filter(
    (group) => groupStates[group.id]?.completed
  ).length;

  const pendingCount = Math.max(groups.length - reviewedCount, 0);

  const hasUnitExplanationGroups = unitExplanationGroups.length > 0;

  const allDecisionsReady = isStatisticalAnomaly
    ? groups.length > 0 && groups.every((group) => {
        const state = groupStates[group.id];
        if (!state || state.completed) return true;
        return (
          state.repairStrategy !== null &&
          (state.repairStrategy !== "custom" || Boolean(state.modifiedValue.trim())) &&
          (state.repairStrategy !== "knn" || knnCandidates?.available === true)
        );
      })
    : groups.every((group) => {
        const state = groupStates[group.id];
        if (!state || state.completed) return true;
        if (state.selectedRows.size === 0 || !state.action) return false;
        return state.action !== "modify" || Boolean(state.modifiedValue.trim());
      });

  if (isStatisticalAnomaly) {
    const group = groups[0];
    const state = group ? groupStates[group.id] : undefined;
    const firstRow = group?.rows?.[0];
    const selectedStrategy = state?.repairStrategy ?? null;

    return (
      <div className="hybrid-repair-polished space-y-5">
        <style>{hybridRepairPageStyles}</style>

        <section className="review-shell">
          <div className="review-hero border-b border-slate-200 px-6 py-5">
            <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-xl font-bold tracking-tight text-slate-900">
                    Statistical Anomaly Review
                  </h2>
                  <span className="rounded-full border border-blue-200 bg-blue-50 px-2.5 py-1 text-[11px] font-bold text-blue-700">
                    IQR Repair
                  </span>
                </div>
                <p className="mt-1.5 max-w-3xl text-sm leading-6 text-slate-500">
                  The system calculated Mean and Median from the non-anomalous numerical values. Select one of them, or provide a Custom value.
                </p>
              </div>

              <div className="rounded-xl border border-blue-100 bg-white px-4 py-3 shadow-sm">
                <p className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
                  Affected anomalies
                </p>
                <p className="mt-1 text-xl font-bold text-slate-900">
                  {affectedRows}
                </p>
              </div>
            </div>

            <div className="mt-5 grid gap-3 md:grid-cols-2">
              <div className="rounded-xl border border-red-100 bg-red-50/60 p-4">
                <p className="text-[10px] font-bold uppercase tracking-wider text-red-500">
                  Before repair · detected anomaly
                </p>
                <p className="mt-2 text-2xl font-bold text-red-700">
                  {formatValue(firstRow?.original_value ?? firstRow?.proposed_value ?? "—")}
                </p>
              </div>

              <div className="rounded-xl border border-green-100 bg-green-50/60 p-4">
                <p className="text-[10px] font-bold uppercase tracking-wider text-green-600">
                  Proposed replacement
                </p>
                <p className="mt-2 text-2xl font-bold text-green-700">
                  {formatValue(
                    selectedStrategy === "mean"
                      ? statisticalCandidates?.mean
                      : selectedStrategy === "median"
                        ? statisticalCandidates?.median
                        : selectedStrategy === "custom"
                          ? state?.modifiedValue || "—"
                          : selectedStrategy === "knn"
                            ? (knnCandidates?.available
                                ? `${Object.keys(knnCandidates.row_values ?? {}).length} row-specific KNN estimates (K=${knnCandidates.selected_k})`
                                : "KNN unavailable")
                            : firstRow?.repaired_value ?? statisticalCandidates?.median ?? "—"
                  )}
                </p>
              </div>
            </div>
          </div>

          <div className="p-5">
            <div className="mb-3">
              <h3 className="text-base font-bold text-slate-900">
                Choose the replacement value
              </h3>
              <p className="mt-1 text-xs leading-5 text-slate-500">
                Mean and Median are calculated automatically using the non-anomalous values. Custom accepts any finite numerical value.
              </p>
            </div>

            <div className="grid gap-3 md:grid-cols-4">
              {([
                ["mean", "Mean", statisticalCandidates?.mean],
                ["median", "Median", statisticalCandidates?.median],
                ["custom", "Custom", undefined],
                ["knn", "KNN (Automatic K)", undefined],
              ] as Array<[
                Exclude<StatisticalRepairStrategy, null>,
                string,
                unknown
              ]>).map(([strategy, label, candidate]) => {
                const selected = selectedStrategy === strategy;
                return (
                  <button
                    key={strategy}
                    type="button"
                    disabled={loading || state?.completed || ((strategy === "mean" || strategy === "median") && (candidate === undefined || candidate === null)) || (strategy === "knn" && knnCandidates?.available !== true)}
                    onClick={() => {
                      if (!group) return;
                      onSelectStatisticalStrategy(group.id, strategy, candidate);
                    }}
                    className={`rounded-xl border p-4 text-left transition ${
                      selected
                        ? "border-blue-400 bg-blue-50 text-blue-700 shadow-sm"
                        : "border-slate-200 bg-white text-slate-700 hover:border-blue-200 hover:bg-slate-50"
                    }`}
                  >
                    <span className="block text-sm font-bold">{label}</span>
                    <span className="mt-1 block text-lg font-semibold">
                      {strategy === "custom"
                        ? "Enter value"
                        : strategy === "knn"
                          ? (knnCandidates?.selected_k != null
                              ? `Automatic K = ${knnCandidates.selected_k}`
                              : "Automatic K")
                          : formatValue(candidate ?? "Unavailable")}
                    </span>
                  </button>
                );
              })}
            </div>

            {knnCandidates?.available !== true && knnCandidates?.selected_k == null && (
              <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2">
                <p className="text-xs font-semibold text-amber-900">
                  KNN is currently unavailable for this dataset
                </p>
                <p className="mt-1 text-xs leading-5 text-amber-800">
                  {knnCandidates?.message ?? "Add suitable supporting patient attributes to the dataset. Patient IDs and the selected target column are not used as predictors."}
                </p>
              </div>
            )}

            {selectedStrategy === "knn" && (
              <div className="mt-3 rounded-lg border border-blue-100 bg-blue-50/50 p-3">
                <p className="text-xs font-semibold text-blue-800">KNN-based statistical replacement</p>
                {knnCandidates?.available ? (
                  <>
                    <p className="mt-1 text-xs text-slate-600">K is selected automatically using held-out validation. No date/time column or manual K setting is required.</p>
                    <p className="mt-1 text-xs text-slate-700">Selected K: <strong>{knnCandidates.selected_k}</strong> · Validation MAE: <strong>{formatValue(knnCandidates.validation_mae)}</strong></p>
                    <p className="mt-1 text-xs text-slate-600">Supporting features: {(knnCandidates.feature_columns ?? []).join(", ") || "None"}</p>
                    <div className="mt-3 overflow-x-auto rounded-lg border border-blue-100 bg-white">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-blue-50 text-blue-800"><tr><th className="px-3 py-2">Row</th><th className="px-3 py-2">Original</th><th className="px-3 py-2">KNN estimate</th></tr></thead>
                        <tbody>{group?.rows.map((row, index) => {
                          const rowKey = String(row.row_index ?? "");
                          const value = knnCandidates.row_values?.[rowKey];
                          return <tr key={`${rowKey}-${index}`} className="border-t border-slate-100"><td className="px-3 py-2">{rowKey || index + 1}</td><td className="px-3 py-2">{formatValue(row.original_value)}</td><td className="px-3 py-2 font-semibold text-green-700">{value === undefined ? "Unavailable" : formatKnnEstimate(value)}</td></tr>;
                        })}</tbody>
                      </table>
                    </div>
                  </>
                ) : <p className="mt-1 text-xs text-amber-700">{knnCandidates?.message ?? "KNN cannot safely estimate every affected row from the available supporting columns."}</p>}
              </div>
            )}

            {selectedStrategy === "custom" && group && (
              <div className="mt-3">
                <input
                  type="number"
                  step="any"
                  inputMode="decimal"
                  value={state?.modifiedValue ?? ""}
                  disabled={loading || state?.completed}
                  onChange={(event) => onSetModifiedValue(group.id, event.target.value)}
                  placeholder="Enter custom numerical replacement"
                  className="modify-input w-full"
                />
              </div>
            )}

            {selectedStrategy && selectedStrategy !== "custom" && selectedStrategy !== "knn" && (
              <p className="mt-3 rounded-lg border border-blue-100 bg-blue-50 px-3 py-2 text-xs font-semibold text-blue-700">
                Selected replacement: {formatValue(state?.modifiedValue ?? "—")}
              </p>
            )}

            <div className="apply-bar mt-5 rounded-xl px-5 py-4">
              <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
                <div>
                  <p className="text-sm font-bold text-slate-900">
                    Ready to apply the statistical repair?
                  </p>
                  <p className="mt-1 text-xs leading-5 text-slate-500">
                    Your selected Mean, Median, Custom, or row-specific KNN estimates will replace the detected IQR anomalies.
                  </p>
                </div>
                <Button
                  disabled={loading || !allDecisionsReady || !group}
                  onClick={onApplyAllActions}
                  className="apply-button shrink-0 gap-2"
                >
                  {loading ? (
                    <>
                      <Sparkles size={16} className="animate-pulse" />
                      Applying Repair...
                    </>
                  ) : (
                    <>
                      <Check size={16} />
                      Apply Statistical Repair
                    </>
                  )}
                </Button>
              </div>
            </div>
          </div>
        </section>
      </div>
    );
  }

  return (
    <div className="hybrid-repair-polished space-y-5">
      <style>{hybridRepairPageStyles}</style>

      {/* ======================================================
          REVIEW OVERVIEW
      ====================================================== */}
      <section className="review-shell">
        <div className="review-hero border-b border-slate-200 px-6 py-5">
          <div className="flex flex-col gap-5 xl:flex-row xl:items-center xl:justify-between">
            <div className="flex min-w-0 items-start gap-4">
              <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-blue-100 text-blue-600 ring-1 ring-blue-200">
                <Sparkles size={21} />
              </div>

              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-xl font-bold tracking-tight text-slate-900">
                    Human-in-the-Loop Review
                  </h2>
                  <span className="rounded-full border border-blue-200 bg-blue-50 px-2.5 py-1 text-[11px] font-bold text-blue-700">
                    Review Required
                  </span>
                </div>

                <p className="mt-1.5 max-w-3xl text-sm leading-6 text-slate-500">
                  Review the proposed values, choose Accept or Modify for each group, and apply all decisions once at the bottom.
                </p>
              </div>
            </div>

            <div className="flex shrink-0 flex-wrap items-center justify-end gap-3">
              {!isStatisticalAnomaly && (
                <Button
                  type="button"
                  disabled={loading || pendingCount === 0}
                  onClick={onAcceptAllPendingGroups}
                  className="gap-2"
                >
                  <Check size={15} />
                  Accept All
                </Button>
              )}

              <div className="rounded-xl border border-blue-100 bg-white px-4 py-3 shadow-sm">
                <div className="flex items-center gap-3">
                <div className="flex h-9 w-9 items-center justify-center rounded-full bg-slate-100 text-slate-600">
                  <Rows3 size={17} />
                </div>
                <div>
                  <p className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
                    Review Progress
                  </p>
                  <p className="mt-0.5 text-sm font-bold text-slate-900">
                    {reviewedCount} of {groups.length} groups reviewed
                  </p>
                </div>
                </div>
              </div>
            </div>
          </div>

          <div className="mt-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <div className="review-metric">
              <p className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                Total Affected Rows
              </p>
              <p className="mt-2 text-2xl font-bold tracking-tight text-slate-900">
                {affectedRows}
              </p>
            </div>

            <div className="review-metric">
              <p className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                Proposed Values
              </p>
              <p className="mt-2 text-2xl font-bold tracking-tight text-blue-600">
                {groups.length}
              </p>
            </div>

            <div className="review-metric">
              <p className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                Pending Review
              </p>
              <p className="mt-2 text-2xl font-bold tracking-tight text-orange-500">
                {pendingCount}
              </p>
            </div>

            <div className="review-metric">
              <p className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                LLM Confidence
              </p>
              <p className="mt-2 text-2xl font-bold tracking-tight text-green-600">
                {formatConfidence(confidence)}
              </p>
            </div>
          </div>
        </div>

        {hasUnitExplanationGroups && (
          <div className="border-b border-slate-200 bg-white p-5">
            <div className="flex items-center gap-2">
              <Lightbulb size={17} className="text-blue-600" />
              <h3 className="text-sm font-bold text-slate-900">
                Unit Normalization Summary
              </h3>
            </div>

            <p className="mt-1 text-xs leading-5 text-slate-500">
              The numerical conversions were performed deterministically.
              The explanations below summarize the repair groups.
            </p>

            <div className="mt-4 grid gap-3 lg:grid-cols-2">
              {unitExplanationGroups.map(
                (group: any, index: number) => (
                  <div
                    key={`${group.group_id ?? index}-${group.canonical_unit ?? "unit"}`}
                    className="rounded-xl border border-blue-100 bg-blue-50/50 p-4"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded-full bg-white px-2.5 py-1 text-[11px] font-bold text-slate-700 ring-1 ring-slate-200">
                        {group.canonical_unit
                          ? `Canonical: ${group.canonical_unit}`
                          : "Unit group"}
                      </span>

                      <span className="text-[11px] font-semibold text-slate-500">
                        {Number(group.converted_records ?? 0)} converted
                      </span>

                      {Number(group.unchanged_records ?? 0) > 0 && (
                        <span className="text-[11px] font-semibold text-slate-500">
                          {Number(group.unchanged_records)} unchanged
                        </span>
                      )}
                    </div>

                    <p className="mt-3 text-xs leading-5 text-slate-700">
                      {String(
                        group.explanation ??
                          "The compatible unit values were normalized to the canonical unit."
                      )}
                    </p>

                    {Array.isArray(group.conversion_operations) &&
                      group.conversion_operations.length > 0 && (
                        <div className="mt-3 flex flex-wrap gap-2">
                          {group.conversion_operations.map(
                            (operation: any, operationIndex: number) => (
                              <span
                                key={`${operation.source_unit}-${operationIndex}`}
                                className="rounded-md bg-white px-2 py-1 text-[10px] font-semibold text-slate-600 ring-1 ring-slate-200"
                              >
                                {operation.source_unit} → {operation.target_unit}
                              </span>
                            )
                          )}
                        </div>
                      )}
                  </div>
                )
              )}
            </div>
          </div>
        )}

        {/* In Human-in-the-Loop mode, users review the proposed values themselves.
            Keep supporting evidence available, but omit the separate "Why This Value?"
            explanation panel to avoid duplicating reasoning in the review workflow. */}
        {!hasUnitExplanationGroups && evidenceItems.length > 0 ? (
          <div className="border-b border-slate-200 bg-white p-5">
            <div className="rounded-xl border border-green-100 bg-green-50/50 p-4">
              <div className="flex items-center gap-2">
                <ShieldCheck size={17} className="text-green-600" />
                <h3 className="text-sm font-bold text-slate-900">
                  Supporting Evidence
                </h3>
              </div>
              <ul className="mt-2 space-y-1.5">
                {evidenceItems.map((item, index) => (
                  <li
                    key={`${item}-${index}`}
                    className="flex items-start gap-2 text-xs leading-5 text-slate-600"
                  >
                    <CheckCircle2 size={13} className="mt-1 shrink-0 text-green-600" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        ) : null}

        {/* ====================================================
            PROPOSAL TABLE
        ==================================================== */}
        <div className="p-5">
          <div className="mb-4 flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h3 className="text-base font-bold text-slate-900">
                Review Proposed Values
              </h3>
              <p className="mt-1 text-xs leading-5 text-slate-500">
                Each group contains the affected rows for the same proposed value. Select rows and choose Accept or Modify.
              </p>
            </div>

            <div className="flex shrink-0 items-center gap-2 text-[11px] font-semibold text-slate-500">
              <span className="inline-flex h-2 w-2 rounded-full bg-green-500" />
              LLM proposal
              <span className="ml-2 inline-flex h-2 w-2 rounded-full bg-blue-500" />
              User decision
            </div>
          </div>

          <div className="review-table-wrap">
            <div className="overflow-x-auto">
              <table className="review-table min-w-[1120px] w-full text-sm">
                <colgroup>
                  <col className="w-[8%]" />
                  <col className="w-[19%]" />
                  <col className="w-[14%]" />
                  <col className="w-[24%]" />
                  <col className="w-[35%]" />
                </colgroup>

                <thead>
                  <tr>
                    <th className="px-4 py-3 text-center">Select</th>
                    <th className="px-4 py-3 text-left">Affected Rows</th>
                    <th className="px-4 py-3 text-left">Original</th>
                    <th className="px-4 py-3 text-left">LLM Proposed Value</th>
                    <th className="px-4 py-3 text-center">Your Decision</th>
                  </tr>
                </thead>

                <tbody>
                  {groups.map((group) => {
                    const state = groupStates[group.id] ?? {
                      selectedRows: new Set<string>(),
                      action: null,
                      modifiedValue: "",
                      repairStrategy: null,
                      completed: false,
                    };

                    const rowKeys = group.rows.map((row, index) =>
                      normalizeRowKey(row, index)
                    );

                    const allSelected =
                      rowKeys.length > 0 &&
                      rowKeys.every((key) => state.selectedRows.has(key));

                    return (
                      <tr
                        key={group.id}
                        className={state.completed ? "bg-green-50/40" : ""}
                      >
                        <td className="px-4 py-4 text-center">
                          <div className="flex flex-col items-center gap-2">
                            <input
                              type="checkbox"
                              checked={allSelected}
                              disabled={state.completed || loading}
                              onChange={() => onToggleAllRows(group)}
                              className="h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                              aria-label={`Select all rows for ${formatValue(group.value)}`}
                            />
                            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-bold text-slate-500">
                              {state.selectedRows.size}/{group.rows.length}
                            </span>
                          </div>
                        </td>

                        <td className="px-4 py-4">
                          <div className="flex flex-wrap gap-1.5">
                            {group.rows.map((row, index) => {
                              const rowKey = normalizeRowKey(row, index);
                              const checked = state.selectedRows.has(rowKey);

                              return (
                                <label
                                  key={rowKey}
                                  className={`row-chip cursor-pointer ${
                                    checked ? "border-blue-300 bg-blue-50 text-blue-700" : "opacity-60"
                                  } ${state.completed || loading ? "cursor-not-allowed" : ""}`}
                                >
                                  <input
                                    type="checkbox"
                                    checked={checked}
                                    disabled={state.completed || loading}
                                    onChange={() => onToggleRow(group.id, rowKey)}
                                    className="h-3.5 w-3.5 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                                  />
                                  Row {formatValue(row.row_index)}
                                </label>
                              );
                            })}
                          </div>
                        </td>

                        <td className="px-4 py-4">
                          <div className="flex flex-wrap gap-1.5">
                            {Array.from(
                              new Set(
                                group.rows.map((row) => formatValue(row.original_value))
                              )
                            ).map((value) => (
                              <span
                                key={value}
                                className="value-pill bg-red-50 text-red-600 ring-1 ring-red-100"
                              >
                                {value}
                              </span>
                            ))}
                          </div>
                        </td>

                        <td className="px-4 py-4">
                          <div className="proposal-card">
                            <div className="flex items-start justify-between gap-3">
                              <div className="min-w-0">
                                <p className="break-words text-sm font-bold leading-5 text-green-700">
                                  {formatValue(group.value)}
                                </p>
                                <p className="mt-1 text-[10px] font-medium text-green-700/70">
                                  {group.rows.length} affected {group.rows.length === 1 ? "row" : "rows"}
                                </p>
                              </div>

                              {group.confidence !== undefined && (
                                <span className="shrink-0 rounded-full bg-white px-2 py-1 text-[10px] font-bold text-green-700 ring-1 ring-green-100">
                                  {formatConfidence(group.confidence)}
                                </span>
                              )}
                            </div>
                          </div>
                        </td>

                        <td className="px-4 py-4">
                          <div className="flex flex-col items-center gap-2.5">
                            {isStatisticalAnomaly ? (
                              <div className="w-full max-w-[430px] rounded-xl border border-blue-100 bg-blue-50/60 p-3">
                                <div className="mb-2 flex items-center justify-between gap-2">
                                  <div>
                                    <p className="text-[11px] font-extrabold uppercase tracking-wider text-blue-700">
                                      Numerical Anomaly Repair
                                    </p>
                                    <p className="mt-0.5 text-[10px] leading-4 text-slate-500">
                                      Select how the detected statistical anomaly should be replaced. KNN chooses its neighbour count automatically.
                                    </p>
                                  </div>
                                  <span className="rounded-full bg-white px-2 py-1 text-[9px] font-bold text-blue-700 ring-1 ring-blue-100">
                                    IQR
                                  </span>
                                </div>

                                <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                                  {([
                                    {
                                      strategy: "mean",
                                      label: "Mean",
                                      candidate: statisticalCandidates?.mean,
                                    },
                                    {
                                      strategy: "median",
                                      label: "Median",
                                      candidate: statisticalCandidates?.median,
                                    },
                                    {
                                      strategy: "custom",
                                      label: "Custom",
                                      candidate: undefined,
                                    },
                                    {
                                      strategy: "knn",
                                      label: "KNN (Automatic K)",
                                      candidate: undefined,
                                    },
                                  ] as Array<{
                                    strategy: Exclude<StatisticalRepairStrategy, null>;
                                    label: string;
                                    candidate?: unknown;
                                  }>).map(({ strategy, label, candidate }) => {
                                    const selected =
                                      state.repairStrategy === strategy;

                                    return (
                                      <button
                                        key={strategy}
                                        type="button"
                                        disabled={
                                          state.completed ||
                                          loading ||
                                          ((strategy === "mean" || strategy === "median") &&
                                            (candidate === undefined || candidate === null)) ||
                                          (strategy === "knn" && knnCandidates?.available !== true)
                                        }
                                        onClick={() =>
                                          onSelectStatisticalStrategy(
                                            group.id,
                                            strategy,
                                            candidate
                                          )
                                        }
                                        className={`rounded-lg border px-2.5 py-2 text-left transition ${
                                          selected
                                            ? "border-blue-400 bg-white text-blue-700 shadow-sm"
                                            : "border-slate-200 bg-white/80 text-slate-600 hover:border-blue-200"
                                        } ${state.completed || loading ? "cursor-not-allowed opacity-60" : ""}`}
                                      >
                                        <span className="block text-[11px] font-bold">
                                          {label}
                                        </span>
                                        {strategy === "knn" ? (
                                          <span className="mt-0.5 block truncate text-[10px] text-slate-400">
                                            {knnCandidates?.selected_k != null ? `Automatic K = ${knnCandidates.selected_k}` : "Automatic K"}
                                          </span>
                                        ) : strategy !== "custom" ? (
                                          <span className="mt-0.5 block truncate text-[10px] text-slate-400">
                                            {candidate !== undefined && candidate !== null
                                              ? formatValue(candidate)
                                              : "Unavailable"}
                                          </span>
                                        ) : (
                                          <span className="mt-0.5 block text-[10px] text-slate-400">
                                            Enter value
                                          </span>
                                        )}
                                      </button>
                                    );
                                  })}
                                </div>

                                {knnCandidates?.available !== true && knnCandidates?.selected_k == null && (
                                  <p className="mt-2 rounded-md bg-amber-50 px-2.5 py-2 text-[10px] leading-4 text-amber-800">
                                    {knnCandidates?.message ?? "KNN requires suitable supporting features beyond the selected column and identifier fields."}
                                  </p>
                                )}

                                {state.repairStrategy === "custom" && (
                                  <input
                                    type="number"
                                    step="any"
                                    inputMode="decimal"
                                    value={state.modifiedValue}
                                    disabled={state.completed || loading}
                                    onChange={(event) =>
                                      onSetModifiedValue(
                                        group.id,
                                        event.target.value
                                      )
                                    }
                                    placeholder="Enter custom numeric replacement"
                                    className="modify-input mt-2"
                                  />
                                )}

                                {state.repairStrategy !== null &&
                                  state.repairStrategy !== "custom" &&
                                  state.repairStrategy !== "knn" &&
                                  state.modifiedValue !== "" && (
                                    <p className="mt-2 text-[10px] font-semibold text-blue-700">
                                      Selected replacement: {state.modifiedValue}
                                    </p>
                                  )}
                              </div>
                            ) : null}

                            {!isStatisticalAnomaly && (
                            <div className="flex flex-wrap items-center justify-center gap-2">
                              <label
                                className={`action-choice inline-flex cursor-pointer items-center gap-2 border text-xs font-bold ${
                                  state.action === "accept"
                                    ? "border-green-300 bg-green-50 text-green-700 shadow-sm"
                                    : "border-slate-200 bg-white text-slate-600"
                                } ${state.completed || loading ? "cursor-not-allowed opacity-60" : ""}`}
                              >
                                <input
                                  type="radio"
                                  name={`action-${group.id}`}
                                  checked={state.action === "accept"}
                                  disabled={state.completed || loading}
                                  onChange={() => onSelectAction(group.id, "accept")}
                                  className="h-3.5 w-3.5 text-green-600 focus:ring-green-500"
                                />
                                Accept
                              </label>

                              <label
                                className={`action-choice inline-flex cursor-pointer items-center gap-2 border text-xs font-bold ${
                                  state.action === "modify"
                                    ? "border-blue-300 bg-blue-50 text-blue-700 shadow-sm"
                                    : "border-slate-200 bg-white text-slate-600"
                                } ${state.completed || loading ? "cursor-not-allowed opacity-60" : ""}`}
                              >
                                <input
                                  type="radio"
                                  name={`action-${group.id}`}
                                  checked={state.action === "modify"}
                                  disabled={state.completed || loading}
                                  onChange={() => onSelectAction(group.id, "modify")}
                                  className="h-3.5 w-3.5 text-blue-600 focus:ring-blue-500"
                                />
                                Modify
                              </label>
                            </div>
                            )}

                            {state.action === "modify" && !state.completed && !isStatisticalAnomaly && (
                              <div className="w-full max-w-md">
                                <input
                                  type="text"
                                  value={state.modifiedValue}
                                  onChange={(event) =>
                                    onSetModifiedValue(group.id, event.target.value)
                                  }
                                  placeholder="Enter any replacement value"
                                  disabled={loading}
                                  className="modify-input"
                                />
                                <p className="mt-1 text-center text-[10px] font-medium text-slate-400">
                                  Any value is allowed.
                                </p>
                              </div>
                            )}

                            {state.completed && (
                              <span className="inline-flex items-center gap-1.5 rounded-full bg-green-50 px-3 py-1.5 text-[11px] font-bold text-green-700 ring-1 ring-green-100">
                                <CheckCircle2 size={13} />
                                Applied
                              </span>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* ==================================================
              SINGLE FINAL APPLY ACTION
          ================================================== */}
          <div className="apply-bar mt-4 rounded-xl px-5 py-4">
            <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <div className="flex h-8 w-8 items-center justify-center rounded-full bg-blue-100 text-blue-600">
                    <Check size={15} />
                  </div>
                  <p className="text-sm font-bold text-slate-900">
                    Ready to apply your review?
                  </p>
                </div>
                <p className="mt-1 pl-10 text-xs leading-5 text-slate-500">
                  {isStatisticalAnomaly
                    ? "Choose Mean, Median, or a custom numeric value for the detected anomalies, then apply all selections together."
                    : "Review all groups first. Your Accept and Modify decisions will be applied together with one action."}
                </p>
              </div>

              <Button
                disabled={loading || !allDecisionsReady || groups.length === 0}
                onClick={onApplyAllActions}
                className="apply-button shrink-0 gap-2"
              >
                {loading ? (
                  <>
                    <Sparkles size={16} className="animate-pulse" />
                    Applying All Decisions...
                  </>
                ) : (
                  <>
                    <Check size={16} />
                    Apply All Decisions
                  </>
                )}
              </Button>
            </div>

            {!allDecisionsReady && !loading && (
              <p className="mt-3 rounded-lg border border-amber-100 bg-amber-50 px-3 py-2 text-[11px] font-medium text-amber-700">
                Complete a selection and choose Accept or Modify for every pending group before applying.
              </p>
            )}
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 px-1 text-[10px] leading-5 text-slate-400">
            <span>
              Review rule: Accept keeps the LLM value. Modify lets you enter any replacement value.
            </span>
            <span className="font-semibold text-slate-500">
              The dataset is unchanged until Apply All Decisions.
            </span>
          </div>
        </div>
      </section>
    </div>
  );
}

/* ============================================================
   SUMMARY CARD
============================================================ */

function SummaryCard({
  icon,
  iconClass,
  label,
  value,
  valueClass =
    "text-slate-900",
}: {
  icon: ReactNode;
  iconClass: string;
  label: string;
  value: string;
  valueClass?: string;
}) {
  return (
    <div className="rounded-xl border bg-white p-5 shadow-sm">

      <div className="flex items-center gap-3">

        <div
          className={`rounded-lg p-2 ${iconClass}`}
        >
          {icon}
        </div>

        <div className="min-w-0">

          <p className="text-xs text-slate-500">
            {label}
          </p>

          <p
            className={`truncate font-semibold ${valueClass}`}
          >
            {value}
          </p>

        </div>

      </div>

    </div>
  );
}

/* ============================================================
   METRIC INFO
============================================================ */

function MetricInfo({
  icon,
  label,
  value,
  valueClass =
    "text-slate-900",
}: {
  icon: ReactNode;
  label: string;
  value: string;
  valueClass?: string;
}) {
  return (
    <div className="rounded-xl border bg-white p-5 shadow-sm">

      <div className="flex items-center gap-2 text-slate-500">

        {icon}

        <p className="text-xs">
          {label}
        </p>

      </div>

      <p
        className={`mt-2 font-semibold ${valueClass}`}
      >
        {value}
      </p>

    </div>
  );
}

/* ============================================================
   STATISTICAL ANOMALY SUMMARY
============================================================ */

function StatisticalAnomalySummary({
  beforeValue,
  detectedValues,
  afterValue,
  meanValue,
  medianValue,
  selectedStrategy,
  affectedRows,
  executionMode,
}: {
  beforeValue?: unknown;
  detectedValues?: Array<{ row_index?: unknown; value: unknown }>;
  afterValue?: unknown;
  meanValue?: unknown;
  medianValue?: unknown;
  selectedStrategy?: string | null;
  affectedRows: number;
  executionMode: string;
}) {
  const strategyLabel =
    String(selectedStrategy ?? "")
      .trim()
      .toLowerCase() === "mean"
      ? "Mean"
      : String(selectedStrategy ?? "")
          .trim()
          .toLowerCase() === "custom"
        ? "Custom"
        : "Median";

  return (
    <section className="overflow-hidden rounded-xl border border-blue-100 bg-white shadow-sm">
      <div className="border-b border-blue-100 bg-blue-50/60 px-5 py-4">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="font-semibold text-slate-900">
              Statistical Anomaly Repair Summary
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              IQR detected the numerical anomalies. Only the representative before and after values are shown.
            </p>
          </div>
          <span className="rounded-full bg-white px-3 py-1 text-[10px] font-bold text-blue-700 ring-1 ring-blue-100">
            {affectedRows} anomal{affectedRows === 1 ? "y" : "ies"}
          </span>
        </div>
      </div>

      <div className="grid gap-4 p-5 md:grid-cols-2">
        <div className="rounded-xl border border-red-100 bg-red-50/60 p-4">
          <p className="text-[10px] font-bold uppercase tracking-wider text-red-500">
            Before value
          </p>
          {detectedValues && detectedValues.length > 0 ? (
            <div className="mt-3 flex flex-wrap gap-2">
              {detectedValues.map((item, index) => (
                <span
                  key={`${String(item.row_index ?? "row")}-${index}`}
                  className="inline-flex items-center gap-2 rounded-lg border border-red-200 bg-white px-3 py-2 text-sm font-bold text-red-700"
                  title={item.row_index === undefined ? "Detected outlier" : `Row ${String(item.row_index)}`}
                >
                  {item.row_index !== undefined && (
                    <span className="text-[10px] font-semibold text-red-500">
                      Row {String(item.row_index)}
                    </span>
                  )}
                  {formatValue(item.value)}
                </span>
              ))}
            </div>
          ) : (
            <p className="mt-2 text-2xl font-bold text-red-700">
              {beforeValue !== null && beforeValue !== undefined
                ? formatValue(beforeValue)
                : "Detected values were not included in the repair response"}
            </p>
          )}
        </div>

        <div className="rounded-xl border border-green-100 bg-green-50/60 p-4">
          <p className="text-[10px] font-bold uppercase tracking-wider text-green-600">
            After value
          </p>
          <p className="mt-2 text-2xl font-bold text-green-700">
            {formatValue(afterValue ?? "—")}
          </p>
        </div>
      </div>

      <div className="border-t border-slate-100 p-5">
        <div className="mb-3 flex items-center justify-between gap-3">
          <div>
            <h4 className="text-sm font-bold text-slate-900">
              System-calculated replacement candidates
            </h4>
            <p className="mt-1 text-[11px] text-slate-500">
              Calculated from non-anomalous numerical observations.
            </p>
          </div>
          <span className="rounded-full bg-green-50 px-2.5 py-1 text-[10px] font-bold text-green-700">
            {executionMode}
          </span>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          <div className={`rounded-xl border p-4 ${strategyLabel === "Mean" ? "border-blue-300 bg-blue-50" : "border-slate-200 bg-slate-50"}`}>
            <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Mean</p>
            <p className="mt-1 text-lg font-bold text-slate-900">{formatValue(meanValue ?? "—")}</p>
          </div>
          <div className={`rounded-xl border p-4 ${strategyLabel === "Median" ? "border-blue-300 bg-blue-50" : "border-slate-200 bg-slate-50"}`}>
            <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Median</p>
            <p className="mt-1 text-lg font-bold text-slate-900">{formatValue(medianValue ?? "—")}</p>
          </div>
        </div>

        <div className="mt-3 rounded-lg border border-green-100 bg-green-50 px-3 py-2 text-xs font-semibold text-green-700">
          System-selected replacement: {strategyLabel} ({formatValue(afterValue ?? (strategyLabel === "Mean" ? meanValue : medianValue) ?? "—")})
        </div>
      </div>
    </section>
  );
}

/* ============================================================
   AFFECTED ROWS TABLE
============================================================ */

function AffectedRowsTable({
  rows,
  total,
  isUnitInconsistency = false,
}: {
  rows: AffectedRowPreview[];
  total: number;
  isUnitInconsistency?: boolean;
}) {
  const PAGE_SIZE = 10;
  const [currentPage, setCurrentPage] = useState(1);

  const totalPages = Math.max(
    1,
    Math.ceil(rows.length / PAGE_SIZE)
  );

  useEffect(() => {
    setCurrentPage((page) =>
      Math.min(Math.max(page, 1), totalPages)
    );
  }, [totalPages]);

  const startIndex = (currentPage - 1) * PAGE_SIZE;
  const pageRows = rows.slice(
    startIndex,
    startIndex + PAGE_SIZE
  );

  const firstShown = rows.length === 0 ? 0 : startIndex + 1;
  const lastShown = Math.min(
    startIndex + PAGE_SIZE,
    rows.length
  );

  const goToPage = (page: number) => {
    setCurrentPage(
      Math.min(
        Math.max(page, 1),
        totalPages
      )
    );
  };

  return (
    <div className="affected-rows-table overflow-hidden rounded-xl border bg-white">

      <div className="border-b bg-slate-50 px-5 py-4">

        <div className="flex items-center justify-between gap-4">

          <div>

            <h3 className="font-semibold">
              Affected Rows Preview
            </h3>

            <p className="mt-1 text-xs text-slate-500">
              Row-level context behind the generated LLM suggestions.
            </p>

          </div>

          <div className="text-right">
            <span className="block text-xs font-semibold text-slate-500">
              Total: {total}
            </span>
            <span className="mt-0.5 block text-[10px] text-slate-400">
              Showing {firstShown}–{lastShown} of {rows.length}
            </span>
          </div>

        </div>

      </div>

      <div className="overflow-x-auto">

        <table className="min-w-[1100px] w-full table-fixed text-sm">

          <colgroup>
            <col className="w-[7%]" />
            <col className="w-[12%]" />
            <col className="w-[14%]" />
            <col className="w-[67%]" />
          </colgroup>

          <thead>

            <tr className="border-b bg-white text-left text-xs uppercase tracking-wide text-slate-500">

              <th className="px-5 py-3">
                Row Index
              </th>

              <th className="px-5 py-3">
                Original Value
              </th>

              <th className="px-5 py-3">
                Final Value
              </th>

              <th className="px-5 py-3">
                Why This Value?
              </th>

            </tr>

          </thead>

          <tbody>

            {pageRows.map(
              (
                row,
                index
              ) => {
                const explanation =
                  row.explanation ??
                  "The selected value was applied based on the reviewed repair action.";

                const displayWhyPoints =
                  buildRowWhyPoints(row as Record<string, unknown>, explanation);

                return (
                  <tr
                    key={`${normalizeRowKey(
                      row,
                      index
                    )}-${index}`}
                    className="border-b align-top last:border-0"
                  >

                    <td className="whitespace-nowrap px-4 py-4 font-medium text-slate-700">
                      {formatValue(
                        row.row_index
                      )}
                    </td>

                    <td className="whitespace-nowrap px-4 py-4 font-semibold text-red-600">
                      <span>
                        {formatBeforeAfterValue(row.original_value)}
                      </span>
                      {isUnitInconsistency && (row.original_unit_value ?? row.before_unit ?? row.original_unit ?? row.source_unit) != null && (
                        <span className="ml-1 text-xs font-medium text-slate-500">
                          {String(row.original_unit_value ?? row.before_unit ?? row.original_unit ?? row.source_unit)}
                        </span>
                      )}
                    </td>

                    <td className="px-4 py-4 align-top font-semibold text-green-600">
                      <div className="flex flex-col items-start gap-1">
                        <span className="whitespace-normal break-words">
                          {isUnitInconsistency
                            ? formatUnitConversionValue(row.repaired_value)
                            : formatBeforeAfterValue(row.repaired_value)}
                          {isUnitInconsistency && (row.repaired_unit_value ?? row.final_unit ?? row.canonical_unit) != null && (
                            <span className="ml-1 text-xs font-medium text-slate-500">
                              {String(row.repaired_unit_value ?? row.final_unit ?? row.canonical_unit)}
                            </span>
                          )}
                        </span>
                        {hasMalformedLookingValue(row.repaired_value) && (
                          <span className="inline-flex items-center gap-1 rounded-md border border-amber-200 bg-amber-50 px-2 py-1 text-[10px] font-bold text-amber-800">
                            <AlertTriangle size={11} />
                            Check value
                          </span>
                        )}
                      </div>
                    </td>

                    <td className="px-4 py-4 text-slate-700">
                      <div className="why-value-box rounded-lg border border-blue-100 bg-blue-50/60 px-3 py-2.5">
                        <ul className="space-y-1">
                          {displayWhyPoints.slice(0, 3).map((item, whyIndex) => (
                            <li
                              key={`${normalizeRowKey(row, index)}-why-${whyIndex}`}
                              className="flex items-start gap-2 text-xs leading-4 text-slate-700"
                            >
                              <Lightbulb size={12} className="mt-0.5 shrink-0 text-blue-600" />
                              <span className="whitespace-normal break-words">{item}</span>
                            </li>
                          ))}
                        </ul>

                      </div>
                    </td>

                  </tr>
                );
              }
            )}

          </tbody>

        </table>

      </div>

      {rows.length > PAGE_SIZE && (
        <div className="flex items-center justify-between gap-3 border-t bg-slate-50 px-5 py-3">
          <button
            type="button"
            onClick={() => goToPage(currentPage - 1)}
            disabled={currentPage === 1}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-600 transition hover:border-slate-300 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Previous
          </button>

          <div className="flex items-center gap-1.5">
            {Array.from({ length: totalPages }, (_, index) => index + 1).map(
              (page) => (
                <button
                  key={page}
                  type="button"
                  onClick={() => goToPage(page)}
                  className={`min-w-8 rounded-lg px-2.5 py-1.5 text-xs font-bold transition ${
                    page === currentPage
                      ? "bg-blue-600 text-white"
                      : "border border-slate-200 bg-white text-slate-600 hover:border-blue-200"
                  }`}
                >
                  {page}
                </button>
              )
            )}
          </div>

          <button
            type="button"
            onClick={() => goToPage(currentPage + 1)}
            disabled={currentPage === totalPages}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-600 transition hover:border-slate-300 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Next
          </button>
        </div>
      )}

    </div>
  );
}
