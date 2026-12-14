import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import {
  CheckCircle2,
  Database,
  Columns3,
  Search,
  SlidersHorizontal,
  ArrowUpDown,
  Tag,
  Hash,
  CalendarDays,
  Info,
  ArrowRight,
  ToggleLeft,
  Check,
  Eye,
  EyeOff,
} from "lucide-react";

import AppLayout from "@/components/layout/AppLayout";
import { Button } from "@/components/ui/button";
import { getColumns, getDatasetPreview, selectColumn } from "@/services/columnService";
import WorkflowProgress from "@/components/workflow/WorkflowProgress";
import {
  getDatasetDiagnosis,
  type ColumnDiagnosis,
} from "@/services/diagnosisService";


/* ==========================================================================
   TYPES
   ========================================================================== */

type ColumnType =
  | "Categorical"
  | "Integer"
  | "Float"
  | "Datetime"
  | "Boolean"
  | "Unknown";

type ColumnInfo = {
  name: string;
  type: ColumnType;
};

type RepairOperation = {
  column: string;
  taxonomy?: string;
  repair_method?: string;
  execution_mode?: string;
  confidence?: number;
  repaired_count?: number;
  before_value?: unknown;
  after_value?: unknown;
  reasoning?: string;
  status?: string;
  timestamp?: string;
  metadata?: Record<string, unknown>;
};


/* ==========================================================================
   CONSTANTS
   ========================================================================== */

const REPAIR_OPERATIONS_STORAGE_KEY = "repair_operations";


/* ==========================================================================
   HELPERS
   ========================================================================== */

function normalizeColumnType(type: unknown): ColumnType {
  if (!type) {
    return "Unknown";
  }

  const value = String(type).toLowerCase();

  if (
    value.includes("datetime") ||
    value.includes("timestamp") ||
    value.includes("date")
  ) {
    return "Datetime";
  }

  if (
    value === "bool" ||
    value.includes("boolean")
  ) {
    return "Boolean";
  }

  if (
    value.includes("int") ||
    value.includes("integer")
  ) {
    return "Integer";
  }

  if (
    value.includes("float") ||
    value.includes("double") ||
    value.includes("decimal") ||
    value.includes("number")
  ) {
    return "Float";
  }

  if (
    value.includes("object") ||
    value.includes("string") ||
    value.includes("category") ||
    value.includes("categorical")
  ) {
    return "Categorical";
  }

  return "Unknown";
}


function normalizeColumns(data: any): ColumnInfo[] {
  const rawColumns = data?.columns ?? data ?? [];

  if (!Array.isArray(rawColumns)) {
    return [];
  }

  return rawColumns
    .map((column) => {
      if (typeof column === "string") {
        return {
          name: column,
          type: "Unknown" as ColumnType,
        };
      }

      return {
        name:
          column?.name ??
          column?.column_name ??
          "",
        type: normalizeColumnType(
          column?.type ??
          column?.data_type ??
          column?.dtype
        ),
      };
    })
    .filter((column) => column.name);
}


function getColumnIcon(type: ColumnType) {
  if (type === "Datetime") {
    return CalendarDays;
  }

  if (
    type === "Integer" ||
    type === "Float"
  ) {
    return Hash;
  }

  if (type === "Boolean") {
    return ToggleLeft;
  }

  return Tag;
}


function getColumnIconClass(type: ColumnType) {
  if (type === "Datetime") {
    return "bg-violet-50 text-violet-600";
  }

  if (
    type === "Integer" ||
    type === "Float"
  ) {
    return "bg-emerald-50 text-emerald-600";
  }

  if (type === "Boolean") {
    return "bg-amber-50 text-amber-600";
  }

  return "bg-purple-50 text-purple-600";
}


/* ==========================================================================
   REPAIR SESSION
   ========================================================================== */

function getRepairOperations(): RepairOperation[] {
  try {
    const stored = sessionStorage.getItem(
      REPAIR_OPERATIONS_STORAGE_KEY
    );

    if (!stored) {
      return [];
    }

    const parsed = JSON.parse(stored);

    return Array.isArray(parsed)
      ? parsed
      : [];
  } catch (error) {
    console.error(
      "Failed to read repair operations:",
      error
    );

    return [];
  }
}


/* ==========================================================================
   USER-GUIDED ERROR TAXONOMY
   ========================================================================== */

const ERROR_TAXONOMIES = [
  {
    value: "Placeholder Values",
    label: "Placeholder Values",
    description: "Detect placeholder values such as N/A or Unknown.",
    needsRelatedColumns: false,
  },
  {
    value: "Duplicate Records",
    label: "Duplicate Records",
    description: "Identify duplicate records.",
    needsRelatedColumns: true,
  },
  {
    value: "Statistical Anomalies",
    label: "Statistical Anomalies",
    description: "Unusual numerical values of non medical data.",
    needsRelatedColumns: false,
  },
  {
    value: "Implausible Values",
    label: "Implausible Values",
    description: "Unusual numerical values of medical data.",
    needsRelatedColumns: false,
  },
  {
    value: "Temporal Inconsistencies",
    label: "Temporal Inconsistencies",
    description: "Conflicting dates and time relationships.",
    needsRelatedColumns: true,
  },
  {
    value: "Unit Inconsistencies",
    label: "Unit Inconsistencies",
    description: "Inconsistent measurement units.",
    needsRelatedColumns: false,
  },
  {
    value: "Semantic & Contextual Inconsistencies",
    label: "Semantic & Contextual Inconsistencies",
    description: "Unusual textual values of medical data.",
    needsRelatedColumns: false,
  },
] as const;

function getTaxonomyConfig(taxonomy: string) {
  return ERROR_TAXONOMIES.find(
    (item) => item.value === taxonomy
  );
}

function getLikelyRelatedColumns(
  dataframeColumns: ColumnInfo[],
  primaryColumn: string,
  taxonomy: string
): ColumnInfo[] {
  const primary = primaryColumn.toLowerCase();

  return dataframeColumns.filter((column) => {
    if (column.name === primaryColumn) {
      return false;
    }

    const name = column.name.toLowerCase();

    if (taxonomy === "Temporal Inconsistencies") {
      return (
        column.type === "Datetime" ||
        /date|time|datetime|timestamp|admission|admit|discharge|arrival|departure|start|end|event|visit/i.test(
          name
        )
      );
    }

    if (taxonomy === "Duplicate Records") {
      return true;
    }

    return !name.includes(primary);
  });
}

/* ==========================================================================
   COMPONENT
   ========================================================================== */

export default function ColumnSelection() {
  const [columns, setColumns] =
    useState<ColumnInfo[]>([]);

  // Stored AI diagnosis is reused here to show column-specific taxonomy suggestions.
  const [diagnosisColumns, setDiagnosisColumns] =
    useState<ColumnDiagnosis[]>([]);
  const [diagnosisLoading, setDiagnosisLoading] = useState(true);

  const [selected, setSelected] =
    useState("");

  const [search, setSearch] =
    useState("");

  const [typeFilter, setTypeFilter] =
    useState<"All" | ColumnType>("All");

  const [sortBy, setSortBy] =
    useState<"name" | "type">("name");

  const [loading, setLoading] =
    useState(true);

  const [selecting, setSelecting] =
    useState(false);

  const [error, setError] =
    useState("");

  const [repairedColumns, setRepairedColumns] =
    useState<string[]>([]);

  const [selectedTaxonomy, setSelectedTaxonomy] =
    useState("");

  const [relatedColumns, setRelatedColumns] =
    useState<string[]>([]);

  const [unitColumn, setUnitColumn] =
    useState("");

  // Optional grouping identifier for Unit Inconsistencies.
  // It is contextual evidence only; it must never imply that
  // values within the same group should be equal.
  const [groupingColumn, setGroupingColumn] =
    useState("");

  const [combinedValueUnit, setCombinedValueUnit] =
    useState(false);

  const [showPreview, setShowPreview] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState("");
  const [preview, setPreview] = useState<{
    columns: string[];
    rows: (string | number | boolean | null)[][];
    indices: (string | number)[];
    total_rows: number;
  } | null>(null);

  async function togglePreview() {
    if (showPreview) {
      setShowPreview(false);
      return;
    }
    setShowPreview(true);
    setPreviewLoading(true);
    setPreviewError("");
    try {
      setPreview(await getDatasetPreview());
    } catch (err) {
      console.error(err);
      setPreviewError("Unable to load the dataset preview.");
    } finally {
      setPreviewLoading(false);
    }
  }

  const navigate = useNavigate();

  /*
   * The dataset itself is uploaded by the user.
   * Do not use a hard-coded dataset name as the source of truth.
   */
  const [datasetName, setDatasetName] =
    useState("Uploaded Dataset");


  /* --------------------------------------------------------------------------
     INITIAL LOAD
     -------------------------------------------------------------------------- */

  useEffect(() => {
    loadRepairSession();
    loadColumns();
    loadDiagnosisSuggestions();

    const storedDatasetName =
      sessionStorage.getItem("dataset_name");

    if (storedDatasetName) {
      setDatasetName(storedDatasetName);
    }
  }, []);


  /* --------------------------------------------------------------------------
     LOAD REPAIR SESSION
     -------------------------------------------------------------------------- */

  function loadRepairSession() {
    const operations =
      getRepairOperations();

    const uniqueColumns = Array.from(
      new Set(
        operations
          .map(
            (operation) =>
              operation?.column
          )
          .filter(Boolean)
      )
    );

    setRepairedColumns(
      uniqueColumns
    );
  }


  /* --------------------------------------------------------------------------
     LOAD COLUMNS
     -------------------------------------------------------------------------- */

  async function loadColumns() {
    try {
      setLoading(true);
      setError("");

      const data =
        await getColumns();

      const normalized =
        normalizeColumns(data);

      setColumns(normalized);

      /*
       * If the backend already returns a dataset name,
       * use it without overriding the user's uploaded dataset.
       */
      if (data?.dataset_name) {
        setDatasetName(
          String(data.dataset_name)
        );

        sessionStorage.setItem(
          "dataset_name",
          String(data.dataset_name)
        );
      }
    } catch (error) {
      console.error(error);

      setError(
        "Unable to load dataset columns."
      );
    } finally {
      setLoading(false);
    }
  }


  /* --------------------------------------------------------------------------
     LOAD AI DIAGNOSIS SUGGESTIONS
     -------------------------------------------------------------------------- */

  async function loadDiagnosisSuggestions() {
    try {
      setDiagnosisLoading(true);
      const diagnosis = await getDatasetDiagnosis();
      setDiagnosisColumns(Array.isArray(diagnosis?.columns) ? diagnosis.columns : []);
    } catch (diagnosisError: any) {
      // A diagnosis may not exist yet (for example, before the user runs
      // Dataset Diagnosis). Manual taxonomy selection must remain available.
      if (diagnosisError?.response?.status !== 404) {
        console.error("Unable to load AI taxonomy suggestions:", diagnosisError);
      }
      setDiagnosisColumns([]);
    } finally {
      setDiagnosisLoading(false);
    }
  }


  /* --------------------------------------------------------------------------
     COLUMN SELECTION
     -------------------------------------------------------------------------- */

  function handleSelectColumn(
    column: ColumnInfo
  ) {
    // Repaired columns remain selectable so the user can
    // reopen and review/reprocess them when needed.
    setSelected(column.name);
    setSelectedTaxonomy("");
    setRelatedColumns([]);
    setUnitColumn("");
    setGroupingColumn("");
    setCombinedValueUnit(false);
    setError("");
  }


  /* --------------------------------------------------------------------------
     CONTINUE
     -------------------------------------------------------------------------- */

  async function handleContinue() {
    if (!selected || selecting) {
      return;
    }

    if (!selectedTaxonomy) {
      setError("Please select an error taxonomy.");
      return;
    }

    const taxonomyConfig =
      getTaxonomyConfig(selectedTaxonomy);

    if (
      taxonomyConfig?.needsRelatedColumns &&
      relatedColumns.length === 0
    ) {
      setError(
        selectedTaxonomy === "Duplicate Records"
          ? "Please select at least one related column to compare for duplicate records."
          : "Please select at least one related date/time column to compare."
      );
      return;
    }

    if (
      selectedTaxonomy === "Unit Inconsistencies" &&
      !unitColumn &&
      !combinedValueUnit
    ) {
      setError(
        "Please select a unit column or indicate that value and unit are combined."
      );
      return;
    }

    try {
      setSelecting(true);
      setError("");

      await selectColumn(selected);

      /*
       * Persist the user's explicit quality-assessment choices.
       * Downstream assessment/detection code can consume these values
       * instead of trying to infer the taxonomy automatically.
       */
      sessionStorage.setItem(
        "selected_taxonomy",
        selectedTaxonomy
      );

      sessionStorage.setItem(
        "selected_primary_column",
        selected
      );

      sessionStorage.setItem(
        "selected_related_columns",
        JSON.stringify(relatedColumns)
      );

      sessionStorage.setItem(
        "selected_unit_column",
        unitColumn
      );

      sessionStorage.setItem(
        "selected_grouping_column",
        selectedTaxonomy === "Unit Inconsistencies"
          ? groupingColumn
          : ""
      );

      sessionStorage.setItem(
        "combined_value_unit",
        String(combinedValueUnit)
      );

      navigate("/assessment");
    } catch (error) {
      console.error(error);

      setError(
        "Failed to save the quality-assessment selection. Please try again."
      );
    } finally {
      setSelecting(false);
    }
  }


  /* --------------------------------------------------------------------------
     SELECTED COLUMN
     -------------------------------------------------------------------------- */

  const selectedColumn = useMemo(() => {
    return columns.find(
      (column) =>
        column.name === selected
    );
  }, [columns, selected]);

  const selectedTaxonomyConfig = useMemo(
    () => getTaxonomyConfig(selectedTaxonomy),
    [selectedTaxonomy]
  );

  const selectedColumnDiagnosis = useMemo(
    () =>
      diagnosisColumns.find(
        (item) => item.column_name === selected
      ),
    [diagnosisColumns, selected]
  );

  // Match the diagnosis dashboard: only evidence-backed findings are suggestions.
  const selectedAiSuggestions = useMemo(
    () =>
      (selectedColumnDiagnosis?.taxonomy_results ?? []).filter((result) => {
        const hasEvidence =
          Array.isArray(result.evidence) && result.evidence.length > 0;
        return (
          (result.evidence_status === "confirmed" ||
            result.evidence_status === "potential") &&
          (Number(result.issue_count ?? 0) > 0 || hasEvidence)
        );
      }),
    [selectedColumnDiagnosis]
  );

  const candidateRelatedColumns = useMemo(
    () =>
      selected && selectedTaxonomy
        ? getLikelyRelatedColumns(
            columns,
            selected,
            selectedTaxonomy
          )
        : [],
    [columns, selected, selectedTaxonomy]
  );

  const isUnitTaxonomy =
    selectedTaxonomy === "Unit Inconsistencies";

  /* --------------------------------------------------------------------------
     FILTERING + SORTING
     -------------------------------------------------------------------------- */

  const filteredColumns = useMemo(() => {
    const query =
      search.trim().toLowerCase();

    const filtered =
      columns.filter((column) => {
        const matchesSearch =
          column.name
            .toLowerCase()
            .includes(query);

        const matchesType =
          typeFilter === "All" ||
          column.type === typeFilter;

        return (
          matchesSearch &&
          matchesType
        );
      });

    return [...filtered].sort(
      (a, b) => {
        if (sortBy === "type") {
          return a.type.localeCompare(
            b.type
          );
        }

        return a.name.localeCompare(
          b.name
        );
      }
    );
  }, [
    columns,
    search,
    typeFilter,
    sortBy,
  ]);


  /* ==========================================================================
     RENDER
     ========================================================================== */

  return (
    <AppLayout>
      <div className="space-y-6 pb-8">

        {/* ================================================================
            PAGE HEADER
        ================================================================ */}

        <div>
          <div className="mb-1 flex items-center gap-2 text-sm font-medium text-blue-600">
            <span>Step 2 of 9</span>

            <span className="text-slate-300">
              •
            </span>

            <span>
              Data Quality Workflow
            </span>
          </div>

          <h1 className="text-3xl font-bold tracking-tight text-slate-900">
            Column Selection
          </h1>

          <p className="mt-1 text-sm text-slate-500">
            Select a primary column, choose the error taxonomy
            you want to investigate, and provide related columns
            when the selected taxonomy requires comparison.
          </p>
        </div>


        {/* ================================================================
            WORKFLOW
        ================================================================ */}

        <WorkflowProgress current={2} />


        {/* ================================================================
            DATASET SUMMARY
        ================================================================ */}

        <div className="rounded-2xl border border-slate-200 bg-white px-6 py-5 shadow-sm">

          <div className="grid gap-6 md:grid-cols-3">

            {/* Dataset */}

            <div className="flex items-center gap-4">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-blue-50">
                <Database
                  size={21}
                  className="text-blue-600"
                />
              </div>

              <div>
                <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                  Dataset
                </p>

                <p className="mt-0.5 truncate text-sm font-semibold text-slate-900">
                  {datasetName}
                </p>
              </div>
            </div>


            {/* Total Columns */}

            <div className="flex items-center gap-4">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-emerald-50">
                <Columns3
                  size={21}
                  className="text-emerald-600"
                />
              </div>

              <div>
                <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                  Total Columns
                </p>

                <p className="mt-0.5 text-sm font-semibold text-slate-900">
                  {columns.length}
                </p>
              </div>
            </div>


            {/* Repaired Columns */}

            <div className="flex items-center gap-4">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-green-50">
                <Check
                  size={21}
                  className="text-green-600"
                />
              </div>

              <div>
                <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                  Repaired Columns
                </p>

                <p className="mt-0.5 text-sm font-semibold text-green-600">
                  {repairedColumns.length}
                </p>
              </div>
            </div>


          </div>

        </div>


        {/* ================================================================
            DATASET PREVIEW (first 10 rows)
        ================================================================ */}
        <div className="rounded-2xl border border-slate-200 bg-white shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3 px-6 py-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Dataset Preview</h2>
              <p className="mt-1 text-xs text-slate-500">Inspect the first 10 rows before selecting a column.</p>
            </div>
            <Button type="button" variant="outline" onClick={togglePreview}>
              {showPreview ? <EyeOff size={16} className="mr-2" /> : <Eye size={16} className="mr-2" />}
              {showPreview ? "Hide Preview" : "View Dataset Preview"}
            </Button>
          </div>
          {showPreview && (
            <div className="border-t border-slate-100 px-6 py-4">
              {previewLoading ? (
                <p className="text-sm text-slate-500">Loading preview...</p>
              ) : previewError ? (
                <p role="alert" className="text-sm text-red-600">{previewError}</p>
              ) : preview ? (
                <>
                  <p className="mb-3 text-xs text-slate-500">
                    Showing {preview.rows.length} of {preview.total_rows.toLocaleString()} rows · {preview.columns.length} columns
                  </p>
                  <div className="max-w-full overflow-x-auto rounded-lg border border-slate-200">
                    <table className="w-max min-w-full border-collapse text-left text-xs">
                      <thead className="bg-slate-100 text-slate-700">
                        <tr>
                          <th className="sticky left-0 z-10 border-b border-r border-slate-200 bg-slate-100 px-3 py-2 font-semibold">Index</th>
                          {preview.columns.map((column, index) => (
                            <th key={`${column}-${index}`} className="whitespace-nowrap border-b border-r border-slate-200 px-3 py-2 font-semibold">{column}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {preview.rows.map((row, rowIndex) => (
                          <tr key={rowIndex} className="even:bg-slate-50 hover:bg-blue-50/40">
                            <th className="sticky left-0 border-r border-b border-slate-100 bg-inherit px-3 py-2 font-medium text-slate-500">{preview.indices[rowIndex]}</th>
                            {row.map((value, colIndex) => (
                              <td key={colIndex} className="max-w-[300px] truncate whitespace-nowrap border-r border-b border-slate-100 px-3 py-2 text-slate-700" title={value === null ? "NaN" : String(value)}>
                                {value === null ? <span className="italic text-slate-400">NaN</span> : String(value)}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : null}
            </div>
          )}
        </div>

        {/* ================================================================
            REPAIR SESSION STATUS
        ================================================================ */}

        {repairedColumns.length > 0 && (
          <div className="rounded-xl border border-green-200 bg-green-50/70 px-5 py-4">

            <div className="flex items-start gap-3">

              <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-green-100">
                <CheckCircle2
                  size={17}
                  className="text-green-600"
                />
              </div>

              <div className="min-w-0">

                <p className="text-sm font-semibold text-green-800">
                  Repair Session In Progress
                </p>

                <p className="mt-1 text-xs leading-5 text-green-700">
                  {repairedColumns.length}{" "}
                  {repairedColumns.length === 1
                    ? "column has"
                    : "columns have"}{" "}
                  already been successfully processed.
                  Select another available column to
                  continue the repair session.
                </p>

                <div className="mt-3 flex flex-wrap gap-2">
                  {repairedColumns.map(
                    (column) => (
                      <span
                        key={column}
                        className="inline-flex items-center gap-1.5 rounded-full border border-green-200 bg-white px-2.5 py-1 text-[11px] font-medium text-green-700"
                      >
                        <Check size={12} />
                        {column}
                      </span>
                    )
                  )}
                </div>

              </div>

            </div>

          </div>
        )}


        {/* ================================================================
            ERROR
        ================================================================ */}

        {error && (
          <div className="flex items-center gap-3 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">

            <Info size={18} />

            <span>
              {error}
            </span>

          </div>
        )}


        {/* ================================================================
            AI-SUGGESTED TAXONOMIES (full-width, above column selection)
        ================================================================ */}
        {selectedColumn && (
          <section className="rounded-2xl border border-violet-200 bg-violet-50/50 p-5 shadow-sm">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold text-violet-950">
                  AI-Suggested Taxonomies
                </h2>
                <p className="mt-1 text-xs text-slate-600">
                  Evidence-backed suggestions for the selected column:{" "}
                  <span className="font-semibold text-slate-800">{selectedColumn.name}</span>
                </p>
              </div>
              <span className="rounded-full border border-violet-200 bg-white px-3 py-1 text-[11px] font-semibold text-violet-700">
                {diagnosisLoading
                  ? "Loading suggestions..."
                  : `${selectedAiSuggestions.length} suggestion${selectedAiSuggestions.length === 1 ? "" : "s"}`}
              </span>
            </div>
            <div className="rounded-xl">
                    {diagnosisLoading ? (
                      <p className="mt-2 text-[11px] text-slate-500">
                        Retrieving the diagnosis for this column...
                      </p>
                    ) : selectedAiSuggestions.length > 0 ? (
                      <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
                        {selectedAiSuggestions.map((suggestion) => {
                          const isCurrentSelection =
                            selectedTaxonomy === suggestion.taxonomy;
                          const statusLabel =
                            suggestion.evidence_status === "confirmed"
                              ? "Confirmed finding"
                              : "Potential finding";

                          return (
                            <div
                              key={suggestion.taxonomy}
                              className="h-full rounded-lg border border-violet-100 bg-white p-3"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <p className="text-xs font-semibold text-slate-800">
                                  {suggestion.taxonomy}
                                </p>
                                <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                                  suggestion.evidence_status === "confirmed"
                                    ? "bg-red-50 text-red-700"
                                    : "bg-amber-50 text-amber-700"
                                }`}>
                                  {statusLabel}
                                </span>
                              </div>
                              {suggestion.recommended_method && (
                                <p className="mt-1 text-[11px] leading-4 text-slate-600">
                                  Suggested method: {suggestion.recommended_method}
                                </p>
                              )}
                              {suggestion.reasoning && (
                                <p className="mt-1 text-[11px] leading-4 text-slate-500">
                                  {suggestion.reasoning}
                                </p>
                              )}
                              <button
                                type="button"
                                onClick={() => {
                                  setSelectedTaxonomy(suggestion.taxonomy);

                                  // Unit Inconsistencies is the exception:
                                  // the user must explicitly choose the unit column.
                                  // Do not let AI-related columns hide that choice
                                  // from the Unit Configuration dropdown.
                                  if (suggestion.taxonomy === "Unit Inconsistencies") {
                                    setRelatedColumns([]);
                                  } else {
                                    setRelatedColumns(
                                      Array.isArray(suggestion.related_columns)
                                        ? suggestion.related_columns.filter((name) =>
                                            columns.some((column) => column.name === name && column.name !== selected)
                                          )
                                        : []
                                    );
                                  }

                                  setUnitColumn("");
                                  setGroupingColumn("");
                                  setCombinedValueUnit(false);
                                  setError("");
                                }}
                                className={`mt-2 rounded-lg px-3 py-1.5 text-[11px] font-semibold transition ${
                                  isCurrentSelection
                                    ? "border border-violet-200 bg-violet-50 text-violet-700"
                                    : "bg-violet-600 text-white hover:bg-violet-700"
                                }`}
                              >
                                {isCurrentSelection ? "Selected taxonomy" : "Use AI suggestion"}
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <p className="mt-2 text-[11px] leading-5 text-slate-500">
                        {selectedColumnDiagnosis
                          ? "The AI diagnosis did not return an evidence-backed taxonomy for this column. You can still choose a taxonomy manually below."
                          : "No stored AI diagnosis is available for this column. You can still choose a taxonomy manually below."}
                      </p>
                    )}
            </div>
          </section>
        )}

        {/* ================================================================
            MAIN CONTENT
        ================================================================ */}

        <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_300px]">

          {/* =============================================================
              AVAILABLE COLUMNS
          ============================================================= */}

          <div className="rounded-2xl border border-slate-200 bg-white shadow-sm">

            {/* Header */}

            <div className="border-b border-slate-100 px-6 py-5">

              <div className="flex items-start justify-between gap-4">

                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    Available Columns
                  </h2>

                  <p className="mt-1 text-xs text-slate-500">
                    Choose the primary column for the quality
                    assessment.
                  </p>
                </div>

                <span className="shrink-0 rounded-full bg-blue-50 px-3 py-1.5 text-xs font-semibold text-blue-700">
                  {filteredColumns.length}{" "}
                  {filteredColumns.length === 1
                    ? "Column"
                    : "Columns"}
                </span>

              </div>


              {/* Search + Filters */}

              <div className="mt-5 flex flex-col gap-3 lg:flex-row">

                {/* Search */}

                <div className="relative flex-1">

                  <Search
                    size={17}
                    className="absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-400"
                  />

                  <input
                    type="text"
                    placeholder="Search columns by name..."
                    value={search}
                    onChange={(e) =>
                      setSearch(
                        e.target.value
                      )
                    }
                    className="h-10 w-full rounded-lg border border-slate-200 bg-white pl-10 pr-4 text-sm text-slate-700 outline-none transition placeholder:text-slate-400 focus:border-blue-400 focus:ring-2 focus:ring-blue-100"
                  />

                </div>


                {/* Type Filter */}

                <div className="relative">

                  <SlidersHorizontal
                    size={15}
                    className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-slate-400"
                  />

                  <select
                    value={typeFilter}
                    onChange={(e) =>
                      setTypeFilter(
                        e.target.value as
                          | "All"
                          | ColumnType
                      )
                    }
                    className="h-10 min-w-[140px] appearance-none rounded-lg border border-slate-200 bg-white pl-9 pr-9 text-sm text-slate-600 outline-none transition focus:border-blue-400 focus:ring-2 focus:ring-blue-100"
                  >
                    <option value="All">
                      All Types
                    </option>

                    <option value="Categorical">
                      Categorical
                    </option>

                    <option value="Integer">
                      Integer
                    </option>

                    <option value="Float">
                      Float
                    </option>

                    <option value="Datetime">
                      Datetime
                    </option>

                    <option value="Boolean">
                      Boolean
                    </option>

                    <option value="Unknown">
                      Unknown
                    </option>
                  </select>

                </div>


                {/* Sort */}

                <div className="relative">

                  <ArrowUpDown
                    size={15}
                    className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-slate-400"
                  />

                  <select
                    value={sortBy}
                    onChange={(e) =>
                      setSortBy(
                        e.target.value as
                          | "name"
                          | "type"
                      )
                    }
                    className="h-10 min-w-[140px] appearance-none rounded-lg border border-slate-200 bg-white pl-9 pr-9 text-sm text-slate-600 outline-none transition focus:border-blue-400 focus:ring-2 focus:ring-blue-100"
                  >
                    <option value="name">
                      Sort by Name
                    </option>

                    <option value="type">
                      Sort by Type
                    </option>
                  </select>

                </div>

              </div>

            </div>


            {/* Column List */}

            <div className="p-5">

              {loading ? (

                <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
                  {[...Array(9)].map(
                    (_, index) => (
                      <div
                        key={index}
                        className="h-[82px] animate-pulse rounded-xl border border-slate-200 bg-slate-50"
                      />
                    )
                  )}
                </div>

              ) : filteredColumns.length === 0 ? (

                <div className="flex min-h-[220px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/50 text-center">

                  <Search
                    size={25}
                    className="text-slate-300"
                  />

                  <p className="mt-3 text-sm font-medium text-slate-600">
                    No columns found
                  </p>

                  <p className="mt-1 text-xs text-slate-400">
                    Try changing your search
                    or filter.
                  </p>

                </div>

              ) : (

                <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">

                  {filteredColumns.map(
                    (column) => {

                      const isSelected =
                        selected ===
                        column.name;

                      const isRepaired =
                        repairedColumns.includes(
                          column.name
                        );

                      const Icon =
                        getColumnIcon(
                          column.type
                        );

                      return (
                        <button
                          key={column.name}
                          type="button"
                          onClick={() =>
                            handleSelectColumn(
                              column
                            )
                          }
                          className={`group relative min-h-[82px] rounded-xl border p-4 text-left transition-all duration-200 ${
                            isSelected
                              ? "border-blue-500 bg-blue-50/60 shadow-sm ring-1 ring-blue-500"
                              : isRepaired
                              ? "border-green-200 bg-green-50/40 hover:-translate-y-0.5 hover:border-green-400 hover:shadow-sm"
                              : "border-slate-200 bg-white hover:-translate-y-0.5 hover:border-blue-300 hover:shadow-sm"
                          }`}
                        >

                          <div className="flex items-start gap-3">

                            {/* Type Icon */}

                            <div
                              className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
                                isRepaired
                                  ? "bg-green-100 text-green-600"
                                  : getColumnIconClass(
                                      column.type
                                    )
                              }`}
                            >
                              <Icon size={17} />
                            </div>


                            {/* Column Information */}

                            <div className="min-w-0 flex-1 pr-2">

                              <div className="flex items-center gap-2">
                                <p className="truncate text-sm font-semibold text-slate-800">
                                  {column.name}
                                </p>
                              </div>

                              <p className="mt-1 text-[11px] font-medium text-slate-500">
                                {column.type}
                              </p>

                              {isRepaired && (
                                <div className="mt-2 inline-flex items-center gap-1.5 rounded-md border border-green-200 bg-green-50 px-2 py-1 text-[10px] font-semibold text-green-700">
                                  <Check size={11} />
                                  Repaired — click to open
                                </div>
                              )}

                            </div>


                            {/* Status */}

                            {isRepaired ? (

                              <CheckCircle2
                                size={18}
                                className="shrink-0 text-green-600"
                              />

                            ) : isSelected ? (

                              <CheckCircle2
                                size={18}
                                className="shrink-0 text-blue-600"
                              />

                            ) : null}

                          </div>

                        </button>
                      );
                    }
                  )}

                </div>

              )}

            </div>

          </div>


          {/* =============================================================
              SELECTED COLUMN OVERVIEW
          ============================================================= */}

          <div className="h-fit rounded-2xl border border-slate-200 bg-white shadow-sm">

            <div className="border-b border-slate-100 px-5 py-4">

              <h2 className="text-sm font-semibold text-slate-900">
                Selected Column
              </h2>

              <p className="mt-1 text-xs leading-5 text-slate-500">
                Review your selection before
                starting the assessment.
              </p>

            </div>


            <div className="p-5">

              {!selectedColumn ? (

                <div className="flex min-h-[220px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/50 px-5 text-center">

                  <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-purple-50">
                    <Tag
                      size={22}
                      className="text-purple-500"
                    />
                  </div>

                  <p className="mt-4 text-sm font-semibold text-slate-700">
                    No column selected
                  </p>

                  <p className="mt-1 max-w-[210px] text-xs leading-5 text-slate-400">
                    Select an available column
                    from the list to review it
                    before continuing.
                  </p>

                </div>

              ) : (

                <div className="space-y-5">

                  {/* Selected Column */}

                  <div className="rounded-xl border border-blue-200 bg-blue-50/50 p-4">

                    <div className="flex items-start gap-3">

                      <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-white shadow-sm">

                        {(() => {
                          const Icon =
                            getColumnIcon(
                              selectedColumn.type
                            );

                          return (
                            <Icon
                              size={19}
                              className="text-blue-600"
                            />
                          );
                        })()}

                      </div>

                      <div className="min-w-0">

                        <div className="flex items-center gap-2">

                          <p className="truncate text-sm font-semibold text-blue-700">
                            {selectedColumn.name}
                          </p>

                          <CheckCircle2
                            size={15}
                            className="shrink-0 text-blue-600"
                          />

                        </div>

                        <p className="mt-1 text-xs text-slate-500">
                          {selectedColumn.type}
                        </p>

                      </div>

                    </div>

                  </div>


                  </div>

              )}

            </div>

          </div>

        </div>


        {/* ================================================================
            ERROR TAXONOMY
        ================================================================ */}

        <div className="rounded-2xl border border-slate-200 bg-white shadow-sm">
          <div className="border-b border-slate-100 px-6 py-5">
            <h2 className="text-base font-semibold text-slate-900">
              Select Error Taxonomy
            </h2>

            <p className="mt-1 text-xs text-slate-500">
              Choose the type of quality issue you want the system to investigate
              for the selected column.
            </p>
          </div>

          <div className="p-5">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
              {ERROR_TAXONOMIES.map((taxonomy) => {
                const isSelected =
                  selectedTaxonomy === taxonomy.value;

                return (
                  <button
                    key={taxonomy.value}
                    type="button"
                    onClick={() => {
                      setSelectedTaxonomy(taxonomy.value);
                      setRelatedColumns([]);
                      setUnitColumn("");
                      setGroupingColumn("");
                      setCombinedValueUnit(false);
                      setError("");
                    }}
                    className={`group relative flex min-h-[118px] flex-col rounded-xl border p-4 text-left transition-all duration-200 ${
                      isSelected
                        ? "border-blue-500 bg-blue-50/60 shadow-sm ring-1 ring-blue-500"
                        : "border-slate-200 bg-white hover:-translate-y-0.5 hover:border-blue-300 hover:shadow-sm"
                    }`}
                    aria-pressed={isSelected}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div
                        className={`flex h-9 w-9 items-center justify-center rounded-lg ${
                          isSelected
                            ? "bg-blue-100 text-blue-600"
                            : "bg-slate-50 text-slate-500 group-hover:bg-blue-50 group-hover:text-blue-600"
                        }`}
                      >
                        {taxonomy.value === "Placeholder Values" && (
                          <Info size={17} />
                        )}

                        {taxonomy.value === "Duplicate Records" && (
                          <Database size={17} />
                        )}

                        {taxonomy.value === "Statistical Anomalies" && (
                          <Columns3 size={17} />
                        )}

                        {taxonomy.value === "Implausible Values" && (
                          <Info size={17} />
                        )}

                        {taxonomy.value === "Temporal Inconsistencies" && (
                          <CalendarDays size={17} />
                        )}

                        {taxonomy.value === "Unit Inconsistencies" && (
                          <SlidersHorizontal size={17} />
                        )}

                        {taxonomy.value ===
                          "Semantic & Contextual Inconsistencies" && (
                          <Tag size={17} />
                        )}
                      </div>

                      <div
                        className={`flex h-5 w-5 items-center justify-center rounded-full border ${
                          isSelected
                            ? "border-blue-500 bg-blue-500 text-white"
                            : "border-slate-300 bg-white"
                        }`}
                      >
                        {isSelected && (
                          <Check size={12} strokeWidth={3} />
                        )}
                      </div>
                    </div>

                    <div className="mt-3">
                      <p
                        className={`text-xs font-semibold leading-4 ${
                          isSelected
                            ? "text-blue-800"
                            : "text-slate-800"
                        }`}
                      >
                        {taxonomy.label}
                      </p>

                      <p className="mt-1.5 text-[10px] leading-4 text-slate-500">
                        {taxonomy.description}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Related Columns */}

            {selectedTaxonomyConfig?.needsRelatedColumns && (
              <div className="mt-5 rounded-xl border border-slate-200 bg-slate-50/50 p-4">
                <div className="mb-3">
                  <p className="text-xs font-semibold text-slate-800">
                    Related Columns
                  </p>

                  <p className="mt-1 text-[11px] leading-5 text-slate-500">
                    {selectedTaxonomy === "Duplicate Records"
                      ? "Select one or more columns to compare together with the primary column."
                      : "Select one or more related date/time columns for temporal comparison."}
                  </p>
                </div>

                <div className="max-h-48 space-y-2 overflow-y-auto rounded-lg border border-slate-200 bg-white p-2">
                  {candidateRelatedColumns.map((column) => {
                    const checked =
                      relatedColumns.includes(column.name);

                    return (
                      <label
                        key={column.name}
                        className={`flex cursor-pointer items-center gap-3 rounded-lg border px-3 py-2.5 transition ${
                          checked
                            ? "border-blue-300 bg-blue-50"
                            : "border-slate-100 bg-white hover:border-blue-200"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) => {
                            setRelatedColumns((current) =>
                              e.target.checked
                                ? [...current, column.name]
                                : current.filter(
                                    (name) =>
                                      name !== column.name
                                  )
                            );
                            setError("");
                          }}
                          className="h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                        />

                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-xs font-semibold text-slate-700">
                            {column.name}
                          </span>

                          <span className="block text-[10px] text-slate-400">
                            {column.type}
                          </span>
                        </span>
                      </label>
                    );
                  })}
                </div>

                {candidateRelatedColumns.length === 0 && (
                  <p className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] leading-5 text-amber-700">
                    No suitable related columns were detected. You can
                    continue only after selecting a related column.
                  </p>
                )}
              </div>
            )}

            {/* Unit Configuration */}

            {isUnitTaxonomy && (
              <div className="mt-5 rounded-xl border border-slate-200 bg-slate-50/50 p-4">
                <div className="mb-3">
                  <p className="text-xs font-semibold text-slate-800">
                    Unit Configuration
                  </p>

                  <p className="mt-1 text-[11px] leading-5 text-slate-500">
                    Select the unit column when measurement values and
                    units are stored separately, or indicate that the
                    selected column contains both value and unit.
                  </p>
                </div>

                <select
                  value={unitColumn}
                  disabled={combinedValueUnit}
                  onChange={(e) => {
                    const nextUnitColumn = e.target.value;
                    setUnitColumn(nextUnitColumn);
                    if (groupingColumn === nextUnitColumn) {
                      setGroupingColumn("");
                    }
                    setError("");
                  }}
                  className="h-10 w-full rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-700 outline-none transition focus:border-blue-400 focus:ring-2 focus:ring-blue-100 disabled:bg-slate-100 disabled:text-slate-400"
                >
                  <option value="">
                    Select unit column
                  </option>

                  {columns
                    .filter(
                      (column) =>
                        column.name !== selected &&
                        !relatedColumns.includes(column.name)
                    )
                    .map((column) => (
                      <option
                        key={column.name}
                        value={column.name}
                      >
                        {column.name}
                      </option>
                    ))}
                </select>

                <div className="mt-4">
                  <label
                    htmlFor="unit-grouping-column"
                    className="mb-1.5 block text-xs font-semibold text-slate-700"
                  >
                    Optional Grouping Identifier
                  </label>

                  <p className="mb-2 text-[11px] leading-5 text-slate-500">
                    Choose a column such as itemid or a measurement name to provide context
                    for related measurements. This identifier is context only; values in the
                    same group are not assumed to be equal.
                  </p>

                  <select
                    id="unit-grouping-column"
                    value={groupingColumn}
                    onChange={(e) => {
                      setGroupingColumn(e.target.value);
                      setError("");
                    }}
                    className="h-10 w-full rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-700 outline-none transition focus:border-blue-400 focus:ring-2 focus:ring-blue-100"
                  >
                    <option value="">No grouping identifier (optional)</option>
                    {columns
                      .filter(
                        (column) =>
                          column.name !== selected &&
                          column.name !== unitColumn
                      )
                      .map((column) => (
                        <option key={column.name} value={column.name}>
                          {column.name}
                        </option>
                      ))}
                  </select>
                </div>

                <label className="mt-3 flex cursor-pointer items-center gap-3 rounded-lg border border-slate-200 bg-white px-3 py-3">
                  <input
                    type="checkbox"
                    checked={combinedValueUnit}
                    onChange={(e) => {
                      const checked = e.target.checked;

                      setCombinedValueUnit(checked);

                      if (checked) {
                        setUnitColumn("");
                      }

                      setError("");
                    }}
                    className="h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                  />

                  <span className="min-w-0 flex-1">
                    <span className="block text-xs font-semibold text-slate-700">
                      Value and unit are combined
                    </span>

                    <span className="mt-0.5 block text-[10px] leading-4 text-slate-400">
                      Example: &quot;120 mg/dL&quot; in the selected value column.
                    </span>
                  </span>
                </label>
              </div>
            )}

            {/* Ready State */}

            {selectedTaxonomy && (
              <div className="mt-5 flex items-start gap-3 rounded-xl border border-emerald-100 bg-emerald-50/60 p-4">
                <CheckCircle2
                  size={18}
                  className="mt-0.5 shrink-0 text-emerald-600"
                />

                <div>
                  <p className="text-xs font-semibold text-emerald-800">
                    Ready for Quality Assessment
                  </p>

                  <p className="mt-1 text-[11px] leading-5 text-emerald-700/80">
                    The system will process the selected taxonomy
                    instead of automatically guessing the error type.
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>


        {/* ================================================================
            CONTINUE ACTION
        ================================================================ */}

        <div className="flex justify-center pt-2">

          <Button
            type="button"
            onClick={handleContinue}
            disabled={
              !selected ||
              selecting
            }
            className="h-11 min-w-[260px] rounded-lg px-6 text-sm font-semibold shadow-sm"
          >

            {selecting ? (
              "Starting Assessment..."
            ) : (
              <>
                Continue to Error Assessment

                <ArrowRight
                  size={17}
                  className="ml-2"
                />
              </>
            )}

          </Button>

        </div>

      </div>
    </AppLayout>
  );
}