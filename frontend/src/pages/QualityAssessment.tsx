import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Columns3,
  AlertTriangle,
  SearchCheck,
  ArrowRight,
  CheckCircle2,
  Activity,
  FileSearch,
  Database,
} from "lucide-react";

import AppLayout from "@/components/layout/AppLayout";
import WorkflowProgress from "@/components/workflow/WorkflowProgress";
import { Button } from "@/components/ui/button";
import {
  assessDataset,
  type AssessmentRequest,
} from "@/services/assessmentService";
import { getColumns } from "@/services/columnService";

/* ==========================================================================
   TYPES
   ========================================================================== */

interface ColumnInfo {
  name: string;
  type: string;
}

interface AffectedRecord {
  row_index: number;
  [key: string]: unknown;
}

interface TaxonomyItem {
  taxonomy: string;
  count?: number;
  affected_rows?: number;
  affected_row_indices?: number[];
  affected_rate?: number;
  affected_records?: AffectedRecord[];
  details?: Record<string, unknown>;
  [key: string]: unknown;
}

interface AssessmentResult {
  selected_column: string;
  selected_taxonomy?: string;
  total_rows: number;
  affected_rows?: number;
  affected_rate?: number;
  detected_taxonomies: TaxonomyItem[];
  related_columns?: string[];
  unit_column?: string | null;
  grouping_column?: string | null;
  combined_value_unit?: boolean;
  message?: string;
  iqr_multiplier?: number;
  [key: string]: unknown;
}

/* ==========================================================================
   TAXONOMY
   ========================================================================== */

type IqrSensitivity = "high" | "balanced" | "low" | "custom";

const IQR_MULTIPLIERS: Record<Exclude<IqrSensitivity, "custom">, number> = {
  high: 1.0,
  balanced: 1.5,
  low: 2.0,
};

type SelectedTaxonomy =
  | "Placeholder Values"
  | "Duplicate Records"
  | "Statistical Anomalies"
  | "Implausible Values"
  | "Temporal Inconsistencies"
  | "Unit Inconsistencies"
  | "Semantic & Contextual Inconsistencies";

const VALID_TAXONOMIES: SelectedTaxonomy[] = [
  "Placeholder Values",
  "Duplicate Records",
  "Statistical Anomalies",
  "Implausible Values",
  "Temporal Inconsistencies",
  "Unit Inconsistencies",
  "Semantic & Contextual Inconsistencies",
];

/* ==========================================================================
   STORAGE
   ========================================================================== */

const ASSESSMENT_STORAGE_KEY =
  "quality_assessment_context";

const DATASET_NAME_STORAGE_KEY =
  "dataset_name";

/**
 * Persist only the small amount of assessment metadata required by later
 * workflow pages. The full API response (including affected_records,
 * row-index arrays and detailed evidence) remains in React state on this
 * page and is deliberately not copied into sessionStorage.
 */
function buildPersistedAssessmentContext(
  assessment: AssessmentResult
): AssessmentResult {
  const compactTaxonomies = (
    assessment.detected_taxonomies ?? []
  ).map((item) => ({
    taxonomy: item.taxonomy,
    count: toNumber(item.count, toNumber(item.affected_rows)),
    affected_rows: toNumber(item.affected_rows, toNumber(item.count)),
    affected_rate: toNumber(item.affected_rate),
  }));

  // Keep the explicitly selected taxonomy first. Downstream pages that use
  // the first item as the primary issue must never inherit another taxonomy.
  compactTaxonomies.sort((a, b) => {
    if (a.taxonomy === assessment.selected_taxonomy) return -1;
    if (b.taxonomy === assessment.selected_taxonomy) return 1;
    return 0;
  });

  return {
    selected_column: assessment.selected_column,
    selected_taxonomy: assessment.selected_taxonomy,
    total_rows: toNumber(assessment.total_rows),
    affected_rows: toNumber(assessment.affected_rows),
    affected_rate: toNumber(assessment.affected_rate),
    detected_taxonomies: compactTaxonomies,
    related_columns: assessment.related_columns ?? [],
    unit_column: assessment.unit_column ?? null,
    grouping_column: assessment.grouping_column ?? null,
    combined_value_unit: Boolean(assessment.combined_value_unit),
    ...(assessment.iqr_multiplier !== undefined
      ? { iqr_multiplier: assessment.iqr_multiplier }
      : {}),
    ...(assessment.message ? { message: assessment.message } : {}),
  };
}

function safelySetSessionItem(key: string, value: string): boolean {
  try {
    sessionStorage.setItem(key, value);
    return true;
  } catch (error) {
    console.warn(`Unable to persist session item '${key}'.`, error);
    return false;
  }
}

function safelyRemoveSessionItem(key: string): void {
  try {
    sessionStorage.removeItem(key);
  } catch (error) {
    console.warn(`Unable to remove session item '${key}'.`, error);
  }
}

/* ==========================================================================
   HELPERS
   ========================================================================== */

function isSelectedTaxonomy(
  value: string
): value is SelectedTaxonomy {
  return VALID_TAXONOMIES.includes(
    value as SelectedTaxonomy
  );
}

function toNumber(
  value: unknown,
  fallback = 0
): number {
  const parsed = Number(value);

  return Number.isFinite(parsed)
    ? parsed
    : fallback;
}

function formatValue(value: unknown): string {
  if (
    value === null ||
    value === undefined ||
    value === ""
  ) {
    return "—";
  }

  return String(value);
}


/* ==========================================================================
   COMPONENT
   ========================================================================== */

export default function QualityAssessment() {
  const navigate = useNavigate();

  const [loading, setLoading] =
    useState(false);

  const [assessment, setAssessment] =
    useState<AssessmentResult | null>(null);

  const [columns, setColumns] =
    useState<ColumnInfo[]>([]);

  const [datasetName, setDatasetName] =
    useState("Uploaded Dataset");

  const [selectedColumn, setSelectedColumn] =
    useState("");

  const [selectedTaxonomy, setSelectedTaxonomy] =
    useState("");

  const [relatedColumns, setRelatedColumns] =
    useState<string[]>([]);

  const [unitColumn, setUnitColumn] =
    useState<string | null>(null);

  const [groupingColumn, setGroupingColumn] =
    useState<string | null>(null);

  const [combinedValueUnit, setCombinedValueUnit] =
    useState(false);

  const [iqrSensitivity, setIqrSensitivity] =
    useState<IqrSensitivity>("balanced");

  const [customIqrMultiplier, setCustomIqrMultiplier] =
    useState("1.5");

  // Keep the Implausible Values sensitivity independent from
  // the existing Statistical Anomalies configuration.
  const [
    implausibleIqrSensitivity,
    setImplausibleIqrSensitivity,
  ] = useState<IqrSensitivity>("balanced");

  const [
    implausibleCustomIqrMultiplier,
    setImplausibleCustomIqrMultiplier,
  ] = useState("1.5");

  const [expandedTaxonomy, setExpandedTaxonomy] =
    useState<string | null>(null);

  /* ==========================================================================
     LOAD DATASET + COLUMN + USER SELECTIONS
     ========================================================================== */

  useEffect(() => {
    async function loadPageData() {
      try {
        const storedDatasetName =
          sessionStorage.getItem(
            DATASET_NAME_STORAGE_KEY
          );

        if (storedDatasetName) {
          setDatasetName(storedDatasetName);
        }

        const storedColumn =
          sessionStorage.getItem(
            "selected_primary_column"
          ) ?? "";

        const storedTaxonomy =
          sessionStorage.getItem(
            "selected_taxonomy"
          ) ?? "";

        const storedRelatedColumns =
          sessionStorage.getItem(
            "selected_related_columns"
          );

        const storedUnitColumn =
          sessionStorage.getItem(
            "selected_unit_column"
          );

        const storedGroupingColumn =
          sessionStorage.getItem(
            "selected_grouping_column"
          );

        const storedCombinedValueUnit =
          sessionStorage.getItem(
            "combined_value_unit"
          );

        if (storedColumn) {
          setSelectedColumn(storedColumn);
        }

        if (storedTaxonomy) {
          setSelectedTaxonomy(storedTaxonomy);
        }

        if (storedUnitColumn) {
          setUnitColumn(storedUnitColumn);
        }

        if (storedGroupingColumn) {
          setGroupingColumn(storedGroupingColumn);
        }

        if (
          storedCombinedValueUnit !== null
        ) {
          setCombinedValueUnit(
            storedCombinedValueUnit === "true"
          );
        }

        if (storedRelatedColumns) {
          try {
            const parsed =
              JSON.parse(
                storedRelatedColumns
              );

            if (Array.isArray(parsed)) {
              setRelatedColumns(
                parsed.filter(
                  (
                    value
                  ): value is string =>
                    typeof value ===
                    "string"
                )
              );
            }
          } catch {
            setRelatedColumns([]);
          }
        }

        const result =
          await getColumns();

        if (Array.isArray(result?.columns)) {
          setColumns(result.columns);
        }

        if (result?.dataset_name) {
          const backendDatasetName =
            String(
              result.dataset_name
            );

          setDatasetName(
            backendDatasetName
          );

          safelySetSessionItem(
            DATASET_NAME_STORAGE_KEY,
            backendDatasetName
          );
        }
      } catch (error) {
        console.error(
          "Failed to load assessment context:",
          error
        );
      }
    }

    loadPageData();
  }, []);

  const usesIqrConfiguration =
    selectedTaxonomy === "Statistical Anomalies" ||
    selectedTaxonomy === "Implausible Values";

  const activeIqrSensitivity =
    selectedTaxonomy === "Implausible Values"
      ? implausibleIqrSensitivity
      : iqrSensitivity;

  const activeCustomIqrMultiplier =
    selectedTaxonomy === "Implausible Values"
      ? implausibleCustomIqrMultiplier
      : customIqrMultiplier;

  function setActiveIqrSensitivity(value: IqrSensitivity) {
    if (selectedTaxonomy === "Implausible Values") {
      setImplausibleIqrSensitivity(value);
    } else {
      setIqrSensitivity(value);
    }
  }

  function setActiveCustomIqrMultiplier(value: string) {
    if (selectedTaxonomy === "Implausible Values") {
      setImplausibleCustomIqrMultiplier(value);
    } else {
      setCustomIqrMultiplier(value);
    }
  }

  const resolvedIqrMultiplier =
    activeIqrSensitivity === "custom"
      ? Number(activeCustomIqrMultiplier)
      : IQR_MULTIPLIERS[activeIqrSensitivity];

  const validIqrMultiplier =
    Number.isFinite(resolvedIqrMultiplier) &&
    resolvedIqrMultiplier >= 0.5 &&
    resolvedIqrMultiplier <= 3.0;

  /* ==========================================================================
     RUN QUALITY ASSESSMENT
     ========================================================================== */

  async function runAssessment() {
    if (!selectedColumn) {
      alert(
        "No column was selected. Please return to Column Selection and choose a column."
      );

      return;
    }

    if (
      !selectedTaxonomy ||
      !isSelectedTaxonomy(selectedTaxonomy)
    ) {
      alert(
        "No valid error taxonomy was selected. Please return to Column Selection and choose an error taxonomy."
      );

      return;
    }

    if (usesIqrConfiguration && !validIqrMultiplier) {
      alert("Please enter a valid IQR multiplier between 0.5 and 3.0.");
      return;
    }

    if (
      selectedTaxonomy ===
        "Unit Inconsistencies" &&
      !unitColumn &&
      !combinedValueUnit
    ) {
      alert(
        "Unit Inconsistencies requires either a separate unit column or combined value-and-unit mode."
      );

      return;
    }

    const request: AssessmentRequest & { grouping_column?: string | null } = {
      selected_taxonomy:
        selectedTaxonomy,

      related_columns:
        relatedColumns,

      unit_column:
        unitColumn,

      grouping_column:
        groupingColumn,

      combined_value_unit:
        combinedValueUnit,

      ...(usesIqrConfiguration
        ? { iqr_multiplier: resolvedIqrMultiplier }
        : {}),
    };

    try {
      setLoading(true);
      setExpandedTaxonomy(null);
      setAssessment(null);

      // Remove the previous run before starting a new one. If this request
      // fails, downstream pages must not silently reuse an older taxonomy.
      safelyRemoveSessionItem(ASSESSMENT_STORAGE_KEY);
      safelyRemoveSessionItem("assessment_taxonomy");
      safelyRemoveSessionItem("assessment_iqr_multiplier");
      safelyRemoveSessionItem("assessment_related_columns");
      safelyRemoveSessionItem("assessment_unit_column");
      safelyRemoveSessionItem("assessment_grouping_column");
      safelyRemoveSessionItem("assessment_combined_value_unit");

      /*
       * IMPORTANT:
       * The user's selected column is already stored in the backend
       * through Column Selection. The selected taxonomy and its
       * supporting configuration are explicitly sent here.
       */
      const result =
        await assessDataset(request);

      const completeResult: AssessmentResult = {
        ...result,

        selected_column:
          result?.selected_column ??
          selectedColumn,

        selected_taxonomy:
          selectedTaxonomy,

        total_rows:
          toNumber(
            result?.total_rows
          ),

        affected_rows:
          toNumber(
            result?.affected_rows
          ),

        affected_rate:
          toNumber(
            result?.affected_rate
          ),

        detected_taxonomies:
          Array.isArray(
            result?.detected_taxonomies
          )
            ? result.detected_taxonomies
            : [],

        related_columns:
          relatedColumns,

        unit_column:
          unitColumn,

        grouping_column:
          groupingColumn,

        combined_value_unit:
          combinedValueUnit,

        ...(usesIqrConfiguration
          ? { iqr_multiplier: resolvedIqrMultiplier }
          : {}),
      };

      setAssessment(
        completeResult
      );

      /*
       * Persist a compact workflow context only. The complete assessment
       * response stays in component state so the user can still inspect all
       * returned affected records without exhausting browser storage.
       */
      const persistedContext =
        buildPersistedAssessmentContext(completeResult);

      const contextSaved = safelySetSessionItem(
        ASSESSMENT_STORAGE_KEY,
        JSON.stringify(persistedContext)
      );

      // Keep these small compatibility keys for existing workflow pages.
      safelySetSessionItem("assessment_taxonomy", selectedTaxonomy);

      if (usesIqrConfiguration) {
        safelySetSessionItem(
          "assessment_iqr_multiplier",
          String(resolvedIqrMultiplier)
        );
      }

      safelySetSessionItem(
        "assessment_related_columns",
        JSON.stringify(relatedColumns)
      );

      if (unitColumn) {
        safelySetSessionItem("assessment_unit_column", unitColumn);
      }

      if (groupingColumn) {
        safelySetSessionItem("assessment_grouping_column", groupingColumn);
      }

      safelySetSessionItem(
        "assessment_combined_value_unit",
        String(combinedValueUnit)
      );

      if (!contextSaved) {
        // Do not report the assessment itself as failed: the backend request
        // completed and the full result is still available on this page.
        console.error(
          "Assessment completed, but its compact workflow context could not be saved to sessionStorage."
        );
      }
    } catch (error: any) {
      console.error(
        "Assessment failed:",
        error
      );

      alert(
        error?.response?.data?.detail ??
          error?.message ??
          "Assessment failed."
      );
    } finally {
      setLoading(false);
    }
  }

  /* ==========================================================================
     DERIVED VALUES
     ========================================================================== */

  const selectedColumnInfo =
    useMemo(() => {
      if (!selectedColumn) {
        return null;
      }

      return (
        columns.find(
          (column) =>
            column.name ===
            selectedColumn
        ) ?? null
      );
    }, [
      columns,
      selectedColumn,
    ]);

  const assessmentTaxonomy =
    assessment?.selected_taxonomy ??
    selectedTaxonomy;

  const detectedTaxonomies =
    assessment?.detected_taxonomies ??
    [];

  /*
   * Find the result belonging to the taxonomy
   * explicitly selected by the user.
   */
  const selectedTaxonomyResult =
    detectedTaxonomies.find(
      (item) =>
        item.taxonomy ===
        assessmentTaxonomy
    ) ?? null;

  /*
   * Prefer the backend's direct affected-row
   * information when available. Otherwise use
   * the selected taxonomy result.
   */
  const affectedRows =
    toNumber(
      assessment?.affected_rows,
      toNumber(
        selectedTaxonomyResult?.affected_rows,
        toNumber(
          selectedTaxonomyResult?.count
        )
      )
    );

  const affectedRate =
    assessment?.affected_rate !==
      undefined
      ? toNumber(
          assessment.affected_rate
        )
      : selectedTaxonomyResult
          ?.affected_rate !==
        undefined
      ? toNumber(
          selectedTaxonomyResult.affected_rate
        )
      : assessment?.total_rows
      ? (affectedRows /
          assessment.total_rows) *
        100
      : 0;

  /*
   * IMPORTANT:
   * Empty detected_taxonomies does NOT mean
   * "the user's selection was wrong".
   *
   * It only means the backend did not return
   * a detected taxonomy result.
   */
  const hasDetectedIssue =
    affectedRows > 0;

  const totalRows =
    toNumber(
      assessment?.total_rows
    );

  // Unit Inconsistency is assessed globally over the selected
  // numerical-column + unit-column pair. The backend exposes
  // complete-pair coverage and observed-unit counts inside
  // the taxonomy details. Keep this separate from `affectedRows`,
  // which means records that actually require normalization.
  const unitDetails =
    assessmentTaxonomy === "Unit Inconsistencies"
      ? ((selectedTaxonomyResult?.details ?? {}) as Record<string, unknown>)
      : {};

  const unitScannedRows = toNumber(
    unitDetails.scanned_rows
  );

  const unitNonNullValueCount = toNumber(
    unitDetails.non_null_value_count
  );

  const unitNonNullUnitCount = toNumber(
    unitDetails.non_null_unit_count
  );

  const unitCompletePairCount = toNumber(
    unitDetails.complete_pair_count
  );

  const unitObservedCounts =
    (unitDetails.observed_unit_counts as Record<string, unknown> | undefined) ?? {};

  const unitRepairFailedRows = Array.isArray(
    unitDetails.repair_failed_rows
  )
    ? unitDetails.repair_failed_rows.length
    : 0;

  const unitConversionCandidates =
    assessmentTaxonomy === "Unit Inconsistencies"
      ? affectedRows
      : 0;

  const unitCanonicalRows =
    assessmentTaxonomy === "Unit Inconsistencies"
      ? Math.max(
          0,
          unitCompletePairCount -
            unitConversionCandidates -
            unitRepairFailedRows
        )
      : 0;

  const assessmentCompleted =
    assessment !== null;

  const assessmentMetadata = [
    {
      label: "Dataset",
      value: datasetName,
      icon: Database,
    },
    {
      label: "Selected Column",
      value:
        assessment?.selected_column ??
        selectedColumn,
      icon: Columns3,
    },
    {
      label: "Column Type",
      value:
        selectedColumnInfo?.type ??
        "—",
      icon: Activity,
    },
    {
      label: "Selected Taxonomy",
      value:
        assessmentTaxonomy ||
        "—",
      icon: FileSearch,
    },
    ...(usesIqrConfiguration
      ? [{
          label: "IQR Multiplier",
          value: String(assessment?.iqr_multiplier ?? resolvedIqrMultiplier),
          icon: SearchCheck,
        }]
      : []),
  ];

  /* ==========================================================================
     RENDER
     ========================================================================== */

  return (
    <AppLayout>
      <div className="space-y-8">
        {/* ================================================================
            PAGE HEADER
        ================================================================ */}

        <div>
          <div className="mb-1 text-sm font-medium text-primary">
            Step 3 of 9 • Data Quality Workflow
          </div>

          <h1 className="text-4xl font-bold">
            Quality Assessment
          </h1>

          <p className="mt-2 max-w-3xl text-sm text-muted-foreground">
            Assess the column and error taxonomy
            explicitly selected by the user and
            present the resulting data-quality
            evidence and metadata.
          </p>
        </div>

        {/* ================================================================
            WORKFLOW
        ================================================================ */}

        <WorkflowProgress current={3} />

        {/* ================================================================
            ASSESSMENT CONFIGURATION
        ================================================================ */}

        <div className="rounded-xl border bg-background p-6 shadow-sm">
          <div className="mb-5">
            <h2 className="text-lg font-bold">
              Assessment Configuration
            </h2>

            <p className="mt-1 text-sm text-muted-foreground">
              These are the exact selections provided
              by the user in Column Selection and used
              as the assessment target.
            </p>
          </div>

          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            {assessmentMetadata.map(
              (item) => {
                const Icon = item.icon;

                return (
                  <div
                    key={item.label}
                    className="rounded-lg bg-muted/40 p-4"
                  >
                    <div className="flex items-start gap-3">
                      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-background">
                        <Icon
                          size={18}
                          className="text-primary"
                          aria-hidden="true"
                        />
                      </div>

                      <div className="min-w-0">
                        <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                          {item.label}
                        </p>

                        <p
                          className="mt-1 break-words text-sm font-semibold"
                          title={item.value}
                        >
                          {item.value}
                        </p>
                      </div>
                    </div>
                  </div>
                );
              }
            )}
          </div>

          {relatedColumns.length > 0 && (
            <div className="mt-4 rounded-lg border bg-muted/20 p-4">
              <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                Related Columns
              </p>

              <div className="mt-2 flex flex-wrap gap-2">
                {relatedColumns.map(
                  (column) => (
                    <span
                      key={column}
                      className="rounded-full bg-background px-3 py-1 text-xs font-medium ring-1 ring-border"
                    >
                      {column}
                    </span>
                  )
                )}
              </div>
            </div>
          )}

          {assessmentTaxonomy ===
            "Unit Inconsistencies" && (
            <div className="mt-4 space-y-4">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <div className="rounded-lg bg-muted/40 p-4">
                  <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                    Unit Column
                  </p>

                  <p className="mt-1 text-sm font-semibold">
                    {unitColumn || "Combined value-and-unit mode"}
                  </p>
                </div>

                <div className="rounded-lg bg-muted/40 p-4">
                  <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                    Grouping Identifier
                  </p>
                  <p className="mt-1 text-sm font-semibold">
                    {groupingColumn || "Not selected"}
                  </p>
                  <p className="mt-1 text-xs text-muted-foreground">
                    Context only; values within a group are not assumed equal.
                  </p>
                </div>

                <div className="rounded-lg bg-muted/40 p-4">
                  <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                    Non-null Values
                  </p>

                  <p className="mt-1 text-sm font-semibold">
                    {unitNonNullValueCount.toLocaleString()}
                  </p>
                </div>

                <div className="rounded-lg bg-muted/40 p-4">
                  <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                    Non-null Units
                  </p>

                  <p className="mt-1 text-sm font-semibold">
                    {unitNonNullUnitCount.toLocaleString()}
                  </p>
                </div>

                <div className="rounded-lg bg-muted/40 p-4">
                  <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                    Complete Value + Unit Pairs
                  </p>

                  <p className="mt-1 text-sm font-semibold">
                    {unitCompletePairCount.toLocaleString()}
                  </p>
                </div>
              </div>

              <div className="rounded-lg border bg-muted/20 p-4">
                <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                      Global Unit Scan
                    </p>
                    <p className="mt-1 text-sm text-muted-foreground">
                      Every complete non-null value + unit pair is scanned.
                      Only non-canonical or unrecognized units are counted as
                      repair candidates.
                    </p>
                  </div>
                  <span className="text-sm font-semibold">
                    {unitScannedRows.toLocaleString()} pairs scanned
                  </span>
                </div>

                <div className="mt-4 grid gap-3 sm:grid-cols-3">
                  <div className="rounded-lg bg-background p-3">
                    <p className="text-xs text-muted-foreground">
                      Pairs Analyzed
                    </p>
                    <p className="mt-1 text-lg font-bold">
                      {unitCompletePairCount.toLocaleString()}
                    </p>
                  </div>

                  <div className="rounded-lg bg-background p-3">
                    <p className="text-xs text-muted-foreground">
                      Conversion Candidates
                    </p>
                    <p className="mt-1 text-lg font-bold">
                      {unitConversionCandidates.toLocaleString()}
                    </p>
                  </div>

                  <div className="rounded-lg bg-background p-3">
                    <p className="text-xs text-muted-foreground">
                      Already Canonical
                    </p>
                    <p className="mt-1 text-lg font-bold">
                      {unitCanonicalRows.toLocaleString()}
                    </p>
                  </div>
                </div>

                {Object.keys(unitObservedCounts).length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-2">
                    {Object.entries(unitObservedCounts).map(([unit, count]) => (
                      <span
                        key={unit}
                        className="rounded-full bg-background px-3 py-1 text-xs font-medium ring-1 ring-border"
                      >
                        {unit}: {toNumber(count).toLocaleString()}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {usesIqrConfiguration && (
          <div className="rounded-xl border bg-background p-6 shadow-sm">
            <div className="mb-4">
              <h2 className="text-lg font-bold">Outlier Detection Sensitivity</h2>
              <p className="mt-1 max-w-3xl text-sm text-muted-foreground">
                Choose how sensitive the IQR-based screening should be. The
                selected multiplier changes the IQR boundaries; it does not
                change the dataset values. Implausible Values also retains its
                clinical plausibility checks and existing repair strategy.
              </p>
              {assessmentCompleted && (
                <p className="mt-3 rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
                  An assessment has already been completed. You can change the
                  sensitivity below and select <strong>Re-run Assessment</strong>
                  to calculate the results using the new multiplier.
                </p>
              )}
            </div>

            <div className="grid gap-3 md:grid-cols-3">
              <button
                type="button"
                onClick={() => setActiveIqrSensitivity("high")}
                className={`rounded-lg border p-4 text-left transition-colors ${activeIqrSensitivity === "high" ? "border-primary bg-primary/5 ring-1 ring-primary" : "hover:bg-muted/40"}`}
                aria-pressed={activeIqrSensitivity === "high"}
              >
                <span className="block font-semibold">High sensitivity</span>
                <span className="mt-1 block text-sm text-muted-foreground">Flags more potential outliers.</span>
                <span className="mt-3 block text-sm font-medium">IQR multiplier: 1.0</span>
              </button>

              <button
                type="button"
                onClick={() => setActiveIqrSensitivity("balanced")}
                className={`rounded-lg border p-4 text-left transition-colors ${activeIqrSensitivity === "balanced" ? "border-primary bg-primary/5 ring-1 ring-primary" : "hover:bg-muted/40"}`}
                aria-pressed={activeIqrSensitivity === "balanced"}
              >
                <span className="block font-semibold">Balanced sensitivity</span>
                <span className="mt-1 block text-sm text-muted-foreground">Uses the standard IQR threshold.</span>
                <span className="mt-3 block text-sm font-medium">IQR multiplier: 1.5</span>
                <span className="mt-1 inline-block text-xs font-medium text-primary">Recommended default</span>
              </button>

              <button
                type="button"
                onClick={() => setActiveIqrSensitivity("low")}
                className={`rounded-lg border p-4 text-left transition-colors ${activeIqrSensitivity === "low" ? "border-primary bg-primary/5 ring-1 ring-primary" : "hover:bg-muted/40"}`}
                aria-pressed={activeIqrSensitivity === "low"}
              >
                <span className="block font-semibold">Low sensitivity</span>
                <span className="mt-1 block text-sm text-muted-foreground">Flags mainly more extreme values.</span>
                <span className="mt-3 block text-sm font-medium">IQR multiplier: 2.0</span>
              </button>
            </div>

            <div className="mt-4 rounded-lg border p-4">
              <label htmlFor="custom-iqr-multiplier" className="block text-sm font-semibold">
                Advanced: custom IQR multiplier
              </label>
              <p className="mt-1 text-xs text-muted-foreground">
                Choose this option if you want to provide your own multiplier (0.5–3.0).
              </p>
              <div className="mt-3 flex flex-col gap-3 sm:flex-row sm:items-center">
                <button
                  type="button"
                  onClick={() =>
                    setActiveIqrSensitivity(
                      activeIqrSensitivity === "custom" ? "balanced" : "custom"
                    )
                  }
                  className="h-10 rounded-md border border-input px-4 text-sm font-medium transition-colors hover:bg-muted/50"
                  aria-pressed={activeIqrSensitivity === "custom"}
                >
                  {activeIqrSensitivity === "custom"
                    ? "Use balanced preset instead"
                    : "Enter a custom multiplier"}
                </button>

                {activeIqrSensitivity === "custom" && (
                  <input
                    id="custom-iqr-multiplier"
                    type="number"
                    min="0.5"
                    max="3"
                    step="0.1"
                    value={activeCustomIqrMultiplier}
                    onChange={(event) => setActiveCustomIqrMultiplier(event.target.value)}
                    className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm sm:max-w-[180px]"
                    aria-invalid={!validIqrMultiplier}
                    placeholder="e.g. 1.8"
                  />
                )}
              </div>

              {activeIqrSensitivity === "custom" && !validIqrMultiplier && (
                <p className="mt-2 text-sm text-destructive">
                  Enter a number between 0.5 and 3.0.
                </p>
              )}
              <p className="mt-3 text-xs text-muted-foreground">
                Current multiplier: {validIqrMultiplier ? resolvedIqrMultiplier : "Invalid value"}.
                This setting applies only to Statistical Anomalies. Implausible
                Values uses clinical plausibility rules independently.
              </p>
            </div>
          </div>
        )}

        {/* ================================================================
            RUN ASSESSMENT
        ================================================================ */}

        <div className="rounded-xl border bg-background p-7 shadow-sm">
          <div className="flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-xl font-semibold">
                {assessmentCompleted
                  ? "Quality Assessment Complete"
                  : "Run Quality Assessment"}
              </h2>

              <p className="mt-1 text-sm text-muted-foreground">
                {assessmentCompleted
                  ? "The selected column and taxonomy have been assessed. The findings and affected records are shown below."
                  : "Run the assessment against the exact column and error taxonomy selected by the user."}
              </p>
            </div>

            <Button
              onClick={runAssessment}
              disabled={loading || (usesIqrConfiguration && !validIqrMultiplier)}
              className="min-w-[220px] px-7"
            >
              {loading
                ? "Running Assessment..."
                : assessmentCompleted
                  ? "Re-run Assessment"
                  : "Run Quality Assessment"}
            </Button>
          </div>

          {loading && (
            <div className="mt-7 rounded-lg border border-primary/20 bg-primary/5 p-5">
              <div className="mb-3 flex items-center gap-2 text-primary">
                <SearchCheck
                  className="animate-pulse"
                  size={19}
                  aria-hidden="true"
                />

                <span className="text-sm font-medium">
                  Assessing{" "}
                  {selectedColumn ||
                    "selected column"}{" "}
                  using{" "}
                  {selectedTaxonomy ||
                    "selected taxonomy"}
                  ...
                </span>
              </div>

              <p className="mb-4 text-xs text-muted-foreground">
                The system is evaluating the
                selected data according to the
                selected error taxonomy.
              </p>

              <div className="h-2 overflow-hidden rounded-full bg-primary/10">
                <div className="h-full w-1/3 animate-pulse rounded-full bg-primary" />
              </div>
            </div>
          )}
        </div>

        {/* ================================================================
            ASSESSMENT RESULT
        ================================================================ */}

        {assessment && (
          <div className="rounded-xl border bg-background p-7 shadow-sm">
            <div className="mb-7 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="text-2xl font-bold">
                  Assessment Result
                </h2>

                <p className="mt-1 text-sm text-muted-foreground">
                  Results for{" "}
                  <span className="font-semibold">
                    {assessment.selected_column}
                  </span>{" "}
                  using{" "}
                  <span className="font-semibold">
                    {assessmentTaxonomy}
                  </span>
                  .
                </p>
              </div>

              <div
                className={`rounded-full px-4 py-2 text-sm font-semibold ${
                  hasDetectedIssue
                    ? "bg-red-50 text-red-700"
                    : "bg-primary/10 text-primary"
                }`}
              >
                {hasDetectedIssue
                  ? "Issues Found"
                  : "Assessment Completed"}
              </div>
            </div>

            {/* ============================================================
                FINDINGS
            ============================================================ */}

            <div className="mt-6">
              <div className="mb-4 flex items-center gap-2">
                {hasDetectedIssue ? (
                  <AlertTriangle
                    size={18}
                    className="text-red-600"
                    aria-hidden="true"
                  />
                ) : (
                  <CheckCircle2
                    size={18}
                    className="text-primary"
                    aria-hidden="true"
                  />
                )}

                <h3 className="text-lg font-semibold">
                  Assessment Findings
                </h3>
              </div>

              {selectedTaxonomyResult ? (
                <div className="rounded-xl border border-red-100 bg-red-50/50 p-6">
                  <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
                    <div>
                      <h4 className="text-lg font-semibold text-red-700">
                        {selectedTaxonomyResult.taxonomy}
                      </h4>

                      <p className="mt-1 text-sm text-muted-foreground">
                        Findings identified for the
                        selected taxonomy.
                      </p>
                    </div>

                    <span className="w-fit rounded-full bg-red-600 px-4 py-2 text-xs font-semibold text-white">
                      {assessmentTaxonomy === "Unit Inconsistencies"
                        ? `${unitConversionCandidates.toLocaleString()} Conversion Candidate${unitConversionCandidates !== 1 ? "s" : ""}`
                        : `${affectedRows.toLocaleString()} Affected Row${affectedRows !== 1 ? "s" : ""}`}
                    </span>
                  </div>

                  {assessmentTaxonomy === "Unit Inconsistencies" ? (
                    <div className="mt-5 rounded-lg bg-background p-4">
                      <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                        Conversion Candidates
                      </p>
                      <p className="mt-2 text-xl font-bold">
                        {unitConversionCandidates.toLocaleString()}
                      </p>
                    </div>
                  ) : (
                    <div className="mt-5 grid gap-4 sm:grid-cols-3">
                      <div className="rounded-lg bg-background p-4">
                        <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">Total Rows</p>
                        <p className="mt-2 text-xl font-bold">{totalRows.toLocaleString()}</p>
                      </div>
                      <div className="rounded-lg bg-background p-4">
                        <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">Affected Rows</p>
                        <p className="mt-2 text-xl font-bold">{affectedRows.toLocaleString()}</p>
                      </div>
                      <div className="rounded-lg bg-background p-4">
                        <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">Affected Rate</p>
                        <p className="mt-2 text-xl font-bold">{`${affectedRate.toFixed(2)}%`}</p>
                      </div>
                    </div>
                  )}

                  {((selectedTaxonomyResult?.affected_records?.length ?? 0) > 0 ||
                    (selectedTaxonomyResult?.affected_row_indices?.length ?? 0) > 0) && (
                    <div className="mt-4 rounded-lg border bg-background">
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedTaxonomy(
                            expandedTaxonomy === "selected-taxonomy"
                              ? null
                              : "selected-taxonomy"
                          )
                        }
                        className="flex w-full items-center justify-between px-5 py-4 text-left"
                      >
                        <div>
                          <p className="text-sm font-semibold">
                            {assessmentTaxonomy === "Unit Inconsistencies"
                              ? "View Conversion Candidates"
                              : "View Affected Records"}
                          </p>

                          <p className="mt-1 text-xs text-muted-foreground">
                            {assessmentTaxonomy === "Unit Inconsistencies"
                              ? `${unitConversionCandidates.toLocaleString()} record${unitConversionCandidates !== 1 ? "s" : ""} require unit normalization.`
                              : `${affectedRows.toLocaleString()} affected record${affectedRows !== 1 ? "s" : ""} returned by the assessment.`}
                          </p>
                        </div>

                        <ArrowRight
                          size={17}
                          className={`text-muted-foreground transition-transform ${
                            expandedTaxonomy === "selected-taxonomy"
                              ? "rotate-90"
                              : ""
                          }`}
                          aria-hidden="true"
                        />
                      </button>

                      {expandedTaxonomy === "selected-taxonomy" && (
                        <div className="border-t px-5 py-4">
                          {(selectedTaxonomyResult?.affected_records?.length ?? 0) > 0 ? (
                            <div className="max-h-[520px] overflow-auto rounded-lg border">
                              <table className="min-w-max w-full border-collapse text-sm">
                                <thead className="sticky top-0 z-10 bg-muted">
                                  <tr>
                                    <th className="sticky left-0 z-20 border-b border-r bg-muted px-4 py-3 text-left text-xs font-semibold uppercase tracking-wide">
                                      Row
                                    </th>

                                    {Object.keys(
                                      selectedTaxonomyResult.affected_records![0]
                                    )
                                      .filter((key) => key !== "row_index")
                                      .map((columnName) => (
                                        <th
                                          key={columnName}
                                          className={`border-b px-4 py-3 text-left text-xs font-semibold uppercase tracking-wide ${
                                            columnName === selectedColumn
                                              ? "bg-red-100 text-red-700"
                                              : ""
                                          }`}
                                        >
                                          {columnName}
                                        </th>
                                      ))}
                                  </tr>
                                </thead>

                                <tbody>
                                  {selectedTaxonomyResult.affected_records!.map(
                                    (record, recordIndex) => (
                                      <tr
                                        key={`${record.row_index}-${recordIndex}`}
                                        className="border-b last:border-b-0 hover:bg-muted/40"
                                      >
                                        <td className="sticky left-0 border-r bg-background px-4 py-3 font-semibold">
                                          {record.row_index}
                                        </td>

                                        {Object.keys(record)
                                          .filter((key) => key !== "row_index")
                                          .map((columnName) => (
                                            <td
                                              key={`${recordIndex}-${columnName}`}
                                              className={`whitespace-nowrap px-4 py-3 ${
                                                columnName === selectedColumn
                                                  ? "bg-red-50 font-semibold text-red-700"
                                                  : ""
                                              }`}
                                            >
                                              {formatValue(record[columnName])}
                                            </td>
                                          ))}
                                      </tr>
                                    )
                                  )}
                                </tbody>
                              </table>
                            </div>
                          ) : (
                            <div className="flex flex-wrap gap-2">
                              {selectedTaxonomyResult?.affected_row_indices?.map(
                                (rowIndex) => (
                                  <span
                                    key={rowIndex}
                                    className="rounded-full bg-muted px-3 py-1 text-xs font-medium"
                                  >
                                    Row {rowIndex}
                                  </span>
                                )
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ) : (
                /*
                 * IMPORTANT:
                 * Do NOT display "No Issues Detected".
                 *
                 * The user explicitly selected the taxonomy.
                 * An empty backend taxonomy list only means that
                 * no finding details were returned for display.
                 */
                <div className="rounded-xl border border-primary/20 bg-primary/5 p-6">
                  <div className="flex items-start gap-3">
                    <CheckCircle2
                      size={22}
                      className="mt-0.5 shrink-0 text-primary"
                      aria-hidden="true"
                    />

                    <div>
                      <h4 className="text-base font-semibold">
                        Assessment Completed
                      </h4>

                      <p className="mt-1 text-sm leading-6 text-muted-foreground">
                        The selected column was assessed
                        using the selected error taxonomy.
                        No separate finding record was
                        returned by the assessment response.
                      </p>

                      <div className="mt-4 grid gap-3 sm:grid-cols-3">
                        <div className="rounded-lg bg-background p-3">
                          <p className="text-xs text-muted-foreground">
                            Column
                          </p>

                          <p className="mt-1 text-sm font-semibold">
                            {assessment.selected_column}
                          </p>
                        </div>

                        <div className="rounded-lg bg-background p-3">
                          <p className="text-xs text-muted-foreground">
                            Taxonomy
                          </p>

                          <p className="mt-1 text-sm font-semibold">
                            {assessmentTaxonomy}
                          </p>
                        </div>

                        <div className="rounded-lg bg-background p-3">
                          <p className="text-xs text-muted-foreground">
                            Rows Assessed
                          </p>

                          <p className="mt-1 text-sm font-semibold">
                            {totalRows.toLocaleString()}
                          </p>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* ============================================================
                CONTINUE TO EXECUTION
            ============================================================ */}

            <div className="mt-8 flex justify-end">
              <Button
                onClick={() =>
                  navigate("/execution")
                }
                className="min-w-[240px] px-7"
              >
                Continue to Execution Mode

                <ArrowRight
                  className="ml-2"
                  size={18}
                  aria-hidden="true"
                />
              </Button>
            </div>
          </div>
        )}
      </div>
    </AppLayout>
  );
}