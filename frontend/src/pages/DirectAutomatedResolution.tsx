import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import {
  Database,
  Columns,
  ShieldCheck,
  PlayCircle,
  Wrench,
  Sparkles,
  ClipboardList,
  FileBarChart2,
  Download,
  Zap,
  CheckCircle2,
  ArrowRight,
  Calculator,
  Trash2,
  AlertTriangle,
  RotateCcw,
} from "lucide-react";

import AppLayout from "@/components/layout/AppLayout";
import { Button } from "@/components/ui/button";
import api from "@/services/api";

/* ==========================================================================
   TYPES
   ========================================================================== */

interface AssessmentContext {
  selected_column: string;
  selected_taxonomy?: string;
  total_rows: number;
  affected_rows?: number;
  affected_rate?: number;
  detected_taxonomies?: unknown[];
  related_columns?: string[];
  unit_column?: string | null;
  combined_value_unit?: boolean;
  [key: string]: unknown;
}

interface PlaceholderOption {
  value: string;
  label: string;
}

interface PlaceholderContext {
  success: boolean;
  taxonomy: string;
  selected_column: string;
  column_type: "numerical" | "categorical";
  affected_rows: number;
  affected_row_indices: Array<string | number>;
  options: PlaceholderOption[];
  defaults: {
    mean?: number | string | null;
    median?: number | string | null;
    mode?: unknown;
  };
}

interface DuplicateGroup {
  group: number;
  row_index: string | number;
}

interface DuplicateContext {
  success: boolean;
  taxonomy: string;
  selected_column: string;
  affected_rows: number;
  duplicate_row_indices: Array<string | number>;
  duplicate_groups: DuplicateGroup[];
  action: string;
  description: string;
}

interface ResolutionResponse {
  success: boolean;
  status: string;
  taxonomy?: string;
  selected_column?: string;
  strategy?: string;
  replacement_value?: unknown;
  column_type?: string;
  affected_rows?: number;
  affected_row_indices?: Array<string | number>;
  duplicates_removed?: number;
  removed_row_indices?: Array<string | number>;
  original_row_count?: number;
  final_row_count?: number;
  next_step?: string;
  message?: string;
}

/* ==========================================================================
   STORAGE
   ========================================================================== */

const ASSESSMENT_STORAGE_KEY =
  "quality_assessment_context";

const DATASET_NAME_STORAGE_KEY =
  "dataset_name";

/* ==========================================================================
   WORKFLOW
   ========================================================================== */

const workflow = [
  {
    icon: Database,
    label: "Upload",
    done: true,
  },
  {
    icon: Columns,
    label: "Column",
    done: true,
  },
  {
    icon: ShieldCheck,
    label: "Assessment",
    done: true,
  },
  {
    icon: PlayCircle,
    label: "Execution",
    done: true,
  },
  {
    icon: Zap,
    label: "Direct Resolution",
    active: true,
  },
  {
    icon: Download,
    label: "Download",
  },
];

/* ==========================================================================
   COMPONENT
   ========================================================================== */

export default function DirectAutomatedResolution() {
  const navigate = useNavigate();

  /* ------------------------------------------------------------------------
     Workflow context
     ------------------------------------------------------------------------ */

  const [assessmentContext, setAssessmentContext] =
    useState<AssessmentContext | null>(null);

  const [datasetName, setDatasetName] =
    useState("Uploaded Dataset");

  /* ------------------------------------------------------------------------
     DAR context
     ------------------------------------------------------------------------ */

  const [placeholderContext, setPlaceholderContext] =
    useState<PlaceholderContext | null>(null);

  const [duplicateContext, setDuplicateContext] =
    useState<DuplicateContext | null>(null);

  /* ------------------------------------------------------------------------
     UI state
     ------------------------------------------------------------------------ */

  const [loading, setLoading] =
    useState(true);

  const [resolving, setResolving] =
    useState(false);

  const [selectedStrategy, setSelectedStrategy] =
    useState<string>("");

  const [customValue, setCustomValue] =
    useState<string>("");

  const [error, setError] =
    useState<string | null>(null);

  const [successMessage, setSuccessMessage] =
    useState<string | null>(null);

  /* ==========================================================================
     LOAD CONTEXT
     ========================================================================== */

  useEffect(() => {
    async function loadContext() {
      try {
        setLoading(true);
        setError(null);

        /* -----------------------------------------------------
           Load assessment context
           ----------------------------------------------------- */

        const storedAssessment =
          sessionStorage.getItem(
            ASSESSMENT_STORAGE_KEY
          );

        let parsedAssessment:
          | AssessmentContext
          | null = null;

        if (storedAssessment) {
          parsedAssessment =
            JSON.parse(
              storedAssessment
            );

          setAssessmentContext(
            parsedAssessment
          );
        }

        const storedDatasetName =
          sessionStorage.getItem(
            DATASET_NAME_STORAGE_KEY
          );

        if (storedDatasetName) {
          setDatasetName(
            storedDatasetName
          );
        }

        /* -----------------------------------------------------
           Validate assessment context
           ----------------------------------------------------- */

        if (!parsedAssessment) {
          throw new Error(
            "Quality Assessment context is not available."
          );
        }

        /* -----------------------------------------------------
           Load DAR context from the backend

           The backend application state is authoritative for
           the active column and taxonomy. Do not route using
           sessionStorage alone: it can contain an older
           assessment selection and send Placeholder Values to
           the Duplicate Records endpoint (or vice versa).
           ----------------------------------------------------- */

        const contextResponse =
          await api.get(
            "/api/direct-resolution/"
          );

        const darContext =
          contextResponse.data;

        const taxonomy =
          String(
            darContext?.taxonomy ??
              parsedAssessment.selected_taxonomy ??
              ""
          ).trim();

        if (
          taxonomy !== "Placeholder Values" &&
          taxonomy !== "Duplicate Records"
        ) {
          throw new Error(
            "Direct Automated Resolution is available only for Placeholder Values and Duplicate Records."
          );
        }

        /* Keep the displayed context aligned with the backend. */
        const synchronizedAssessment = {
          ...parsedAssessment,
          selected_taxonomy: taxonomy,
          selected_column:
            darContext?.selected_column ??
            parsedAssessment.selected_column,
        };

        setAssessmentContext(
          synchronizedAssessment
        );

        sessionStorage.setItem(
          ASSESSMENT_STORAGE_KEY,
          JSON.stringify(
            synchronizedAssessment
          )
        );

        /* -----------------------------------------------------
           Load taxonomy-specific operation
           ----------------------------------------------------- */

        if (
          taxonomy ===
          "Placeholder Values"
        ) {
          const data:
            PlaceholderContext =
            darContext;

          setPlaceholderContext(
            data
          );

          setDuplicateContext(null);

          const firstOption =
            data.options?.[0]?.value;

          if (firstOption) {
            setSelectedStrategy(
              firstOption
            );
          }
        } else {
          const data:
            DuplicateContext =
            darContext;

          setDuplicateContext(
            data
          );

          setPlaceholderContext(null);
        }
      } catch (err: any) {
        console.error(
          "Failed to load Direct Automated Resolution context:",
          err
        );

        setError(
          err?.response?.data?.detail ??
            err?.message ??
            "Unable to load Direct Automated Resolution."
        );
      } finally {
        setLoading(false);
      }
    }

    loadContext();
  }, []);

  /* ==========================================================================
     DERIVED VALUES
     ========================================================================== */

  const selectedColumn =
    assessmentContext?.selected_column ??
    placeholderContext?.selected_column ??
    duplicateContext?.selected_column ??
    "—";

  const selectedTaxonomy =
    assessmentContext?.selected_taxonomy ??
    placeholderContext?.taxonomy ??
    duplicateContext?.taxonomy ??
    "—";

  const isPlaceholder =
    selectedTaxonomy ===
    "Placeholder Values";

  const isDuplicate =
    selectedTaxonomy ===
    "Duplicate Records";

  const affectedRows =
    isPlaceholder
      ? placeholderContext?.affected_rows ?? 0
      : duplicateContext?.affected_rows ?? 0;

  const selectedOption =
    useMemo(
      () =>
        placeholderContext?.options?.find(
          (option) =>
            option.value ===
            selectedStrategy
        ),
      [
        placeholderContext,
        selectedStrategy,
      ]
    );

  /* ==========================================================================
     DISPLAY HELPERS
     ========================================================================== */

  function formatCalculatedValue(
    strategy: string,
    value: unknown
  ): string {
    // The backend has already rounded calculated replacements to match
    // the selected column's precision (integer -> whole number, float ->
    // one decimal place). Do not round the display value again here.
    return value === null || value === undefined
      ? "—"
      : String(value);
  }

  /* ==========================================================================
     DAR SESSION HISTORY
     ========================================================================== */

  function storeDAROperation(
    result: ResolutionResponse,
    operationType: string
  ) {
    try {
      const stored =
        sessionStorage.getItem("repair_operations");

      const parsed =
        stored ? JSON.parse(stored) : [];

      const operations =
        Array.isArray(parsed)
          ? parsed
          : [];

      operations.push({
        ...result,
        operation_type: operationType,
        column:
          result.selected_column ??
          selectedColumn,
        affected_rows:
          Number(
            result.affected_rows ??
              result.duplicates_removed ??
              0
          ),
        execution_mode:
          "Direct Automated Resolution",
        timestamp:
          new Date().toISOString(),
      });

      sessionStorage.setItem(
        "repair_operations",
        JSON.stringify(operations)
      );
    } catch (storageError) {
      console.error(
        "Failed to update DAR operation history:",
        storageError
      );
    }
  }

  /* ==========================================================================
     PLACEHOLDER RESOLUTION
     ========================================================================== */

  async function handlePlaceholderResolution() {
    if (!placeholderContext) {
      return;
    }

    if (!selectedStrategy) {
      setError(
        "Please select a replacement method."
      );

      return;
    }

    if (
      selectedStrategy === "custom" &&
      !customValue.trim()
    ) {
      setError(
        "Please enter a custom replacement value."
      );

      return;
    }

    try {
      setResolving(true);
      setError(null);
      setSuccessMessage(null);

      let parsedCustomValue:
        | number
        | string
        | undefined;

      if (
        selectedStrategy ===
        "custom"
      ) {
        if (
          placeholderContext.column_type ===
          "numerical"
        ) {
          const numericValue =
            Number(
              customValue.trim()
            );

          if (
            !Number.isFinite(
              numericValue
            )
          ) {
            setError(
              "Please enter a valid numeric value."
            );

            setResolving(false);

            return;
          }

          parsedCustomValue =
            numericValue;
        } else {
          parsedCustomValue =
            customValue.trim();
        }
      }

      const response =
        await api.post<ResolutionResponse>(
          "/api/direct-resolution/placeholder",
          {
            strategy:
              selectedStrategy,
            custom_value:
              parsedCustomValue,
          }
        );

      const result =
        response.data;

      if (!result.success) {
        throw new Error(
          result.message ??
            "Placeholder resolution failed."
        );
      }

      setSuccessMessage(
        result.message ??
          "Placeholder values were resolved successfully."
      );

      sessionStorage.setItem(
        "dar_last_resolution",
        JSON.stringify(
          result
        )
      );

      storeDAROperation(
        result,
        "placeholder_resolution"
      );

      /* -----------------------------------------------------
         Go directly to download
         ----------------------------------------------------- */

      navigate(
        "/download"
      );
    } catch (err: any) {
      console.error(
        "Placeholder resolution failed:",
        err
      );

      setError(
        err?.response?.data?.detail ??
          err?.message ??
          "Unable to resolve placeholder values."
      );
    } finally {
      setResolving(false);
    }
  }

  /* ==========================================================================
     DUPLICATE RESOLUTION
     ========================================================================== */

  async function handleClearDuplicates() {
    if (!duplicateContext) {
      return;
    }

    const duplicateCount =
      duplicateContext.affected_rows;

    if (duplicateCount <= 0) {
      try {
        setResolving(true);
        setError(null);

        const response =
          await api.post<ResolutionResponse>(
            "/api/direct-resolution/duplicates/clear"
          );

        const result =
          response.data;

        sessionStorage.setItem(
          "dar_last_resolution",
          JSON.stringify(
            result
          )
        );

        storeDAROperation(
          result,
          "duplicate_resolution"
        );

        navigate(
          "/download"
        );
      } catch (err: any) {
        console.error(
          "Duplicate resolution failed:",
          err
        );

        setError(
          err?.response?.data?.detail ??
            err?.message ??
            "Unable to clear duplicate records."
        );
      } finally {
        setResolving(false);
      }

      return;
    }

    const confirmed =
      window.confirm(
        `Clear ${duplicateCount.toLocaleString()} duplicate record${
          duplicateCount === 1
            ? ""
            : "s"
        }?\n\nThe first occurrence of each duplicate record will be retained.`
      );

    if (!confirmed) {
      return;
    }

    try {
      setResolving(true);
      setError(null);
      setSuccessMessage(null);

      const response =
        await api.post<ResolutionResponse>(
          "/api/direct-resolution/duplicates/clear"
        );

      const result =
        response.data;

      if (!result.success) {
        throw new Error(
          result.message ??
            "Duplicate resolution failed."
        );
      }

      setSuccessMessage(
        result.message ??
          "Duplicate records were cleared successfully."
      );

      sessionStorage.setItem(
        "dar_last_resolution",
        JSON.stringify(
          result
        )
      );

      /* -----------------------------------------------------
         Go directly to download
         ----------------------------------------------------- */

      navigate(
        "/download"
      );
    } catch (err: any) {
      console.error(
        "Duplicate resolution failed:",
        err
      );

      setError(
        err?.response?.data?.detail ??
          err?.message ??
          "Unable to clear duplicate records."
      );
    } finally {
      setResolving(false);
    }
  }

  /* ==========================================================================
     RENDER - LOADING
     ========================================================================== */

  if (loading) {
    return (
      <AppLayout>
        <div className="flex min-h-[500px] items-center justify-center">
          <div className="flex flex-col items-center gap-3">
            <RotateCcw
              size={28}
              className="animate-spin text-violet-600"
              aria-hidden="true"
            />

            <p className="text-sm text-slate-500">
              Loading Direct Automated Resolution...
            </p>
          </div>
        </div>
      </AppLayout>
    );
  }

  /* ==========================================================================
     RENDER - ERROR
     ========================================================================== */

  if (error && !placeholderContext && !duplicateContext) {
    return (
      <AppLayout>
        <div className="space-y-6">

          <div>
            <div className="mb-1 text-sm font-medium text-violet-600">
              Direct Automated Resolution
            </div>

            <h1 className="text-3xl font-bold text-slate-900">
              Unable to Load Resolution
            </h1>

            <p className="mt-1 text-sm text-slate-500">
              The direct resolution context could not be loaded.
            </p>
          </div>

          <div className="rounded-xl border border-red-200 bg-red-50 p-5">
            <div className="flex items-start gap-3">
              <AlertTriangle
                size={20}
                className="mt-0.5 shrink-0 text-red-600"
                aria-hidden="true"
              />

              <p className="text-sm leading-6 text-red-700">
                {error}
              </p>
            </div>
          </div>

          <div className="flex justify-end">
            <Button
              onClick={() =>
                navigate("/execution")
              }
              variant="outline"
            >
              Back to Execution Mode
            </Button>
          </div>

        </div>
      </AppLayout>
    );
  }

  /* ==========================================================================
     RENDER
     ========================================================================== */

  return (
    <AppLayout>
      <div className="space-y-6">

        {/* ================================================================
            HEADER
            ================================================================ */}

        <div>
          <div className="mb-1 text-sm font-medium text-violet-600">
            Direct Automated Resolution
          </div>

          <h1 className="text-3xl font-bold text-slate-900">
            Resolve Selected Data Issue
          </h1>

          <p className="mt-1 max-w-3xl text-sm leading-6 text-slate-500">
            Resolve this low-impact data quality issue directly. No
            repair proposal review, explainability, audit, or report
            generation is required for this execution path.
          </p>
        </div>

        {/* ================================================================
            WORKFLOW
            ================================================================ */}

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="grid grid-cols-6 gap-2 text-center">
            {workflow.map(
              (step, index) => {
                const Icon =
                  step.icon;

                return (
                  <div
                    key={index}
                    className="relative flex flex-col items-center"
                  >
                    <div className="flex w-full items-center justify-center">
                      {index > 0 && (
                        <div
                          className={`absolute right-1/2 top-4 h-0.5 w-full -translate-y-1/2 ${
                            step.done ||
                            step.active
                              ? "bg-green-500"
                              : "bg-slate-200"
                          }`}
                        />
                      )}

                      <div
                        className={`relative z-10 flex h-8 w-8 items-center justify-center rounded-full ${
                          step.done
                            ? "bg-green-500 text-white"
                            : step.active
                            ? "bg-violet-600 text-white"
                            : "border border-slate-300 bg-white text-slate-400"
                        }`}
                      >
                        {step.done ? (
                          <CheckCircle2
                            size={16}
                            aria-hidden="true"
                          />
                        ) : (
                          <Icon
                            size={15}
                            aria-hidden="true"
                          />
                        )}
                      </div>
                    </div>

                    <span
                      className={`mt-2 text-[10px] ${
                        step.active
                          ? "font-semibold text-slate-800"
                          : "text-slate-500"
                      }`}
                    >
                      {step.label}
                    </span>
                  </div>
                );
              }
            )}
          </div>
        </div>

        {/* ================================================================
            CONTEXT
            ================================================================ */}

        <div className="grid gap-4 md:grid-cols-4">

          {/* Dataset */}

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-blue-50">
                <Database
                  size={19}
                  className="text-blue-600"
                  aria-hidden="true"
                />
              </div>

              <div className="min-w-0">
                <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
                  Dataset
                </p>

                <p className="mt-1 truncate font-semibold text-slate-800">
                  {datasetName}
                </p>
              </div>
            </div>
          </div>

          {/* Column */}

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-emerald-50">
                <Columns
                  size={19}
                  className="text-emerald-600"
                  aria-hidden="true"
                />
              </div>

              <div className="min-w-0">
                <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
                  Selected Column
                </p>

                <p
                  className="mt-1 truncate font-semibold text-slate-800"
                  title={selectedColumn}
                >
                  {selectedColumn}
                </p>
              </div>
            </div>
          </div>

          {/* Taxonomy */}

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-violet-50">
                <Zap
                  size={19}
                  className="text-violet-600"
                  aria-hidden="true"
                />
              </div>

              <div className="min-w-0">
                <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
                  Error Taxonomy
                </p>

                <p
                  className="mt-1 truncate font-semibold text-violet-600"
                  title={selectedTaxonomy}
                >
                  {selectedTaxonomy}
                </p>
              </div>
            </div>
          </div>

          {/* Affected Rows */}

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-amber-50">
                <ShieldCheck
                  size={19}
                  className="text-amber-600"
                  aria-hidden="true"
                />
              </div>

              <div className="min-w-0">
                <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
                  Affected Rows
                </p>

                <p className="mt-1 font-semibold text-slate-800">
                  {affectedRows.toLocaleString()}
                </p>
              </div>
            </div>
          </div>

        </div>

        {/* ================================================================
            ERROR MESSAGE
            ================================================================ */}

        {error && (
          <div className="rounded-xl border border-red-200 bg-red-50 p-4">
            <div className="flex items-start gap-3">
              <AlertTriangle
                size={19}
                className="mt-0.5 shrink-0 text-red-600"
                aria-hidden="true"
              />

              <p className="text-sm leading-6 text-red-700">
                {error}
              </p>
            </div>
          </div>
        )}

        {/* ================================================================
            SUCCESS MESSAGE
            ================================================================ */}

        {successMessage && (
          <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-4">
            <div className="flex items-start gap-3">
              <CheckCircle2
                size={19}
                className="mt-0.5 shrink-0 text-emerald-600"
                aria-hidden="true"
              />

              <p className="text-sm leading-6 text-emerald-700">
                {successMessage}
              </p>
            </div>
          </div>
        )}

        {/* ================================================================
            PLACEHOLDER VALUES
            ================================================================ */}

        {isPlaceholder &&
          placeholderContext && (
            <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">

              <div className="mb-6 flex items-start justify-between gap-4">

                <div className="flex items-start gap-4">

                  <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-full bg-violet-100">
                    <Calculator
                      size={24}
                      className="text-violet-600"
                      aria-hidden="true"
                    />
                  </div>

                  <div>
                    <h2 className="text-xl font-bold text-slate-800">
                      Resolve Placeholder Values
                    </h2>

                    <p className="mt-1 text-sm leading-6 text-slate-500">
                      Choose the replacement value that should be applied
                      to the affected cells in{" "}
                      <span className="font-semibold text-slate-700">
                        {selectedColumn}
                      </span>
                      .
                    </p>
                  </div>

                </div>

                <span className="shrink-0 rounded-full bg-violet-100 px-3 py-1 text-xs font-semibold text-violet-700">
                  {placeholderContext.column_type ===
                  "numerical"
                    ? "Numerical"
                    : "Categorical"}
                </span>

              </div>

              {/* ----------------------------------------------------------
                  OPTIONS
                  ---------------------------------------------------------- */}

              <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">

                {placeholderContext.options.map(
                  (option) => {
                    const isSelected =
                      selectedStrategy ===
                      option.value;

                    const defaultValue =
                      placeholderContext.defaults[
                        option.value as keyof typeof placeholderContext.defaults
                      ];

                    return (
                      <button
                        key={option.value}
                        type="button"
                        onClick={() => {
                          setSelectedStrategy(
                            option.value
                          );

                          setError(null);
                        }}
                        className={`rounded-xl border-2 p-5 text-left transition-all ${
                          isSelected
                            ? "border-violet-500 bg-violet-50 shadow-sm"
                            : "border-slate-200 bg-white hover:border-violet-300 hover:bg-slate-50"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-3">

                          <div>
                            <h3 className="font-semibold text-slate-800">
                              {option.label}
                            </h3>

                            {option.value ===
                              "mean" && (
                              <p className="mt-1 text-xs leading-5 text-slate-500">
                                Replace placeholders with the
                                arithmetic mean of valid numeric values.
                              </p>
                            )}

                            {option.value ===
                              "median" && (
                              <p className="mt-1 text-xs leading-5 text-slate-500">
                                Replace placeholders with the
                                median of valid numeric values.
                              </p>
                            )}

                            {option.value ===
                              "mode" && (
                              <p className="mt-1 text-xs leading-5 text-slate-500">
                                Replace placeholders with the most
                                frequently occurring valid value.
                              </p>
                            )}

                            {option.value ===
                              "custom" && (
                              <p className="mt-1 text-xs leading-5 text-slate-500">
                                Enter the exact value you want to use.
                              </p>
                            )}

                            {option.value ===
                              "nan" && (
                              <p className="mt-1 text-xs leading-5 text-slate-500">
                                Replace identified placeholders with genuine missing values.
                                Existing missing cells remain unchanged.
                              </p>
                            )}

                            {option.value !==
                              "custom" &&
                              defaultValue !==
                                undefined &&
                              defaultValue !==
                                null && (
                                <div className="mt-3 rounded-lg bg-white px-3 py-2">
                                  <p className="text-[10px] font-medium uppercase tracking-wide text-slate-400">
                                    Calculated Value
                                  </p>

                                  <p className="mt-1 font-semibold text-violet-700">
                                    {formatCalculatedValue(
                                      option.value,
                                      defaultValue
                                    )}
                                  </p>
                                </div>
                              )}
                          </div>

                          <div
                            className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full border-2 ${
                              isSelected
                                ? "border-violet-600"
                                : "border-slate-300"
                            }`}
                          >
                            {isSelected && (
                              <div className="h-2.5 w-2.5 rounded-full bg-violet-600" />
                            )}
                          </div>

                        </div>
                      </button>
                    );
                  }
                )}

              </div>

              {/* ----------------------------------------------------------
                  CUSTOM VALUE
                  ---------------------------------------------------------- */}

              {selectedStrategy ===
                "custom" && (
                <div className="mt-5 rounded-xl border border-violet-100 bg-violet-50/50 p-5">

                  <label
                    htmlFor="dar-custom-value"
                    className="block text-sm font-semibold text-slate-800"
                  >
                    Custom Replacement Value
                  </label>

                  <p className="mt-1 text-xs text-slate-500">
                    {placeholderContext.column_type ===
                    "numerical"
                      ? "Enter a numeric value."
                      : "Enter the categorical/text value to apply."}
                  </p>

                  <input
                    id="dar-custom-value"
                    type={
                      placeholderContext.column_type ===
                      "numerical"
                        ? "number"
                        : "text"
                    }
                    step={
                      placeholderContext.column_type ===
                      "numerical"
                        ? "any"
                        : undefined
                    }
                    value={customValue}
                    onChange={(event) => {
                      setCustomValue(
                        event.target.value
                      );

                      setError(null);
                    }}
                    placeholder={
                      placeholderContext.column_type ===
                      "numerical"
                        ? "e.g. 120.5"
                        : "Enter replacement value"
                    }
                    className="mt-3 h-11 w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-800 outline-none transition focus:border-violet-500 focus:ring-2 focus:ring-violet-100"
                  />

                </div>
              )}

              {/* ----------------------------------------------------------
                  RESOLUTION SUMMARY
                  ---------------------------------------------------------- */}

              <div className="mt-6 rounded-xl border border-slate-200 bg-slate-50 p-4">

                <div className="flex items-start gap-3">

                  <ShieldCheck
                    size={19}
                    className="mt-0.5 shrink-0 text-violet-600"
                    aria-hidden="true"
                  />

                  <div>
                    <p className="text-sm font-semibold text-slate-800">
                      Resolution Summary
                    </p>

                    <p className="mt-1 text-sm leading-6 text-slate-600">
                      {affectedRows.toLocaleString()} affected
                      value
                      {affectedRows === 1
                        ? ""
                        : "s"} in{" "}
                      <span className="font-medium text-slate-800">
                        {selectedColumn}
                      </span>{" "}
                      will be replaced using{" "}
                      <span className="font-semibold text-violet-700">
                        {selectedOption?.label ??
                          "the selected method"}
                      </span>
                      .
                    </p>
                  </div>

                </div>

              </div>

              {/* ----------------------------------------------------------
                  ACTION
                  ---------------------------------------------------------- */}

              <div className="mt-6 flex justify-end">

                <Button
                  onClick={
                    handlePlaceholderResolution
                  }
                  disabled={
                    resolving ||
                    !selectedStrategy ||
                    (
                      selectedStrategy ===
                        "custom" &&
                      !customValue.trim()
                    )
                  }
                  className="bg-violet-600 px-6 hover:bg-violet-700"
                >
                  {resolving
                    ? "Applying Resolution..."
                    : "Apply Resolution"}

                  <ArrowRight
                    size={17}
                    className="ml-2"
                    aria-hidden="true"
                  />
                </Button>

              </div>

            </div>
          )}

        {/* ================================================================
            DUPLICATE RECORDS
            ================================================================ */}

        {isDuplicate &&
          duplicateContext && (
            <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">

              <div className="mb-6 flex items-start gap-4">

                <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-full bg-violet-100">
                  <Trash2
                    size={24}
                    className="text-violet-600"
                    aria-hidden="true"
                  />
                </div>

                <div>
                  <h2 className="text-xl font-bold text-slate-800">
                    Clear Duplicate Records
                  </h2>

                  <p className="mt-1 max-w-3xl text-sm leading-6 text-slate-500">
                    Remove duplicate records from the dataset while
                    retaining the first occurrence of each identical
                    record.
                  </p>
                </div>

              </div>

              {/* ----------------------------------------------------------
                  DUPLICATE SUMMARY
                  ---------------------------------------------------------- */}

              <div className="grid gap-4 md:grid-cols-3">

                <div className="rounded-xl border border-slate-200 bg-slate-50 p-5">
                  <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
                    Duplicate Records
                  </p>

                  <p className="mt-2 text-2xl font-bold text-slate-800">
                    {duplicateContext.affected_rows.toLocaleString()}
                  </p>

                  <p className="mt-1 text-xs text-slate-500">
                    Records scheduled for removal
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50 p-5">
                  <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
                    Retention Rule
                  </p>

                  <p className="mt-2 font-semibold text-emerald-700">
                    Keep First
                  </p>

                  <p className="mt-1 text-xs text-slate-500">
                    The first occurrence remains in the dataset.
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50 p-5">
                  <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
                    Resolution Type
                  </p>

                  <p className="mt-2 font-semibold text-violet-700">
                    Direct
                  </p>

                  <p className="mt-1 text-xs text-slate-500">
                    No manual repair proposal review is required.
                  </p>
                </div>

              </div>

              {/* ----------------------------------------------------------
                  GROUP PREVIEW
                  ---------------------------------------------------------- */}

              {duplicateContext.duplicate_groups.length >
                0 && (
                <div className="mt-6">

                  <div className="mb-3">
                    <h3 className="text-sm font-semibold text-slate-800">
                      Duplicate Rows
                    </h3>

                    <p className="mt-1 text-xs text-slate-500">
                      Only duplicate group and row information is shown;
                      full record details are intentionally omitted.
                    </p>
                  </div>

                  <div className="overflow-hidden rounded-xl border border-slate-200">

                    <div className="grid grid-cols-2 border-b border-slate-200 bg-slate-50 px-4 py-3 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                      <span>
                        Duplicate Group
                      </span>

                      <span>
                        Row
                      </span>
                    </div>

                    <div className="max-h-64 overflow-y-auto">

                      {duplicateContext.duplicate_groups.map(
                        (item, index) => (
                          <div
                            key={`${item.group}-${item.row_index}-${index}`}
                            className="grid grid-cols-2 border-b border-slate-100 px-4 py-3 text-sm last:border-b-0"
                          >
                            <span className="font-medium text-slate-700">
                              Group{" "}
                              {item.group}
                            </span>

                            <span className="text-slate-600">
                              {String(
                                item.row_index
                              )}
                            </span>
                          </div>
                        )
                      )}

                    </div>

                  </div>

                </div>
              )}

              {/* ----------------------------------------------------------
                  WARNING
                  ---------------------------------------------------------- */}

              <div className="mt-6 rounded-xl border border-amber-200 bg-amber-50 p-4">

                <div className="flex items-start gap-3">

                  <AlertTriangle
                    size={19}
                    className="mt-0.5 shrink-0 text-amber-600"
                    aria-hidden="true"
                  />

                  <div>
                    <p className="text-sm font-semibold text-amber-800">
                      Before clearing duplicates
                    </p>

                    <p className="mt-1 text-sm leading-6 text-amber-700">
                      This action removes the subsequent occurrences
                      of identical records. The first occurrence is
                      retained as the canonical record.
                    </p>
                  </div>

                </div>

              </div>

              {/* ----------------------------------------------------------
                  ACTION
                  ---------------------------------------------------------- */}

              <div className="mt-6 flex justify-end">

                <Button
                  onClick={
                    handleClearDuplicates
                  }
                  disabled={
                    resolving
                  }
                  className="bg-violet-600 px-6 hover:bg-violet-700"
                >
                  <Trash2
                    size={17}
                    className="mr-2"
                    aria-hidden="true"
                  />

                  {resolving
                    ? "Clearing Duplicates..."
                    : "Clear Duplicate Records"}

                  <ArrowRight
                    size={17}
                    className="ml-2"
                    aria-hidden="true"
                  />
                </Button>

              </div>

            </div>
          )}

        {/* ================================================================
            DAR INFORMATION
            ================================================================ */}

        <div className="rounded-xl border border-violet-100 bg-violet-50/60 p-5">

          <div className="flex items-start gap-3">

            <Zap
              size={20}
              className="mt-0.5 shrink-0 text-violet-600"
              aria-hidden="true"
            />

            <div>
              <p className="text-sm font-semibold text-slate-800">
                Direct Automated Resolution
              </p>

              <p className="mt-1 text-sm leading-6 text-slate-600">
                This resolution path is intentionally limited to
                low-impact errors. After the selected action is applied,
                the repaired dataset proceeds directly to the Download
                layer.
              </p>
            </div>

          </div>

        </div>

      </div>
    </AppLayout>
  );
}