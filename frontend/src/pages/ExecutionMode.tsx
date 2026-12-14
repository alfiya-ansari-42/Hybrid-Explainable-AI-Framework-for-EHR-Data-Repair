import { useEffect, useState } from "react";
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
  UserCheck,
  Cpu,
  Zap,
  CheckCircle2,
  ArrowRight,
  Settings2,
} from "lucide-react";

import AppLayout from "@/components/layout/AppLayout";
import { Button } from "@/components/ui/button";
import {
  setExecutionMode,
  type ExecutionMode as ExecutionModeType,
} from "@/services/executionService";

/* ==========================================================================
   TYPES
   ========================================================================== */

interface TaxonomyItem {
  taxonomy: string;
  count: number;
  affected_rows: number;
  affected_rate: number;
}

interface AssessmentContext {
  selected_column: string;
  selected_taxonomy?: string;
  total_rows: number;
  affected_rows?: number;
  affected_rate?: number;
  detected_taxonomies: TaxonomyItem[];
  related_columns?: string[];
  unit_column?: string | null;
  combined_value_unit?: boolean;
  message?: string;
  [key: string]: unknown;
}

/* ==========================================================================
   STORAGE KEYS
   ========================================================================== */

const ASSESSMENT_STORAGE_KEY =
  "quality_assessment_context";

const DATASET_NAME_STORAGE_KEY =
  "dataset_name";

/* ==========================================================================
   COMPONENT
   ========================================================================== */

export default function ExecutionMode() {
  const navigate = useNavigate();

  const [selected, setSelected] =
    useState<ExecutionModeType>("human");

  const [loading, setLoading] =
    useState(false);

  const [assessmentContext, setAssessmentContext] =
    useState<AssessmentContext | null>(null);

  const [datasetName, setDatasetName] =
    useState("Uploaded Dataset");

  /* ==========================================================================
     LOAD WORKFLOW CONTEXT
     ========================================================================== */

  useEffect(() => {
    try {
      const storedAssessment = sessionStorage.getItem(
        ASSESSMENT_STORAGE_KEY
      );

      if (!storedAssessment) {
        setAssessmentContext(null);
      } else {
        const parsed: unknown = JSON.parse(storedAssessment);

        // Accept only the compact assessment context written by the latest
        // Quality Assessment run. Do not infer a taxonomy from an old
        // detected_taxonomies entry: that can resurrect a previous run.
        if (
          !parsed ||
          typeof parsed !== "object" ||
          typeof (parsed as AssessmentContext).selected_column !== "string" ||
          typeof (parsed as AssessmentContext).selected_taxonomy !== "string" ||
          !Array.isArray((parsed as AssessmentContext).detected_taxonomies)
        ) {
          console.error("The saved assessment context is incomplete or invalid.");
          setAssessmentContext(null);
        } else {
          const currentContext = parsed as AssessmentContext;
          setAssessmentContext(currentContext);

          const taxonomy = currentContext.selected_taxonomy;
          const requiresDirectResolution =
            taxonomy === "Placeholder Values" ||
            taxonomy === "Duplicate Records";

          // Every page visit starts from the mode required by the current
          // assessment, never from a mode left over from a previous run.
          setSelected(requiresDirectResolution ? "direct" : "human");
        }
      }

      const storedDatasetName = sessionStorage.getItem(
        DATASET_NAME_STORAGE_KEY
      );

      if (storedDatasetName) {
        setDatasetName(storedDatasetName);
      }
    } catch (error) {
      console.error("Failed to load workflow context:", error);
      setAssessmentContext(null);
    }
  }, []);

  /* ==========================================================================
     SELECTED COLUMN
     ========================================================================== */

  const selectedColumn =
    assessmentContext?.selected_column ??
    "—";

  /* ==========================================================================
     SELECTED TAXONOMY
     ========================================================================== */

  const selectedTaxonomy =
    assessmentContext?.selected_taxonomy ??
    "—";

  /* ==========================================================================
     AFFECTED ROWS
     ========================================================================== */

  const affectedRows =
    Number(
      assessmentContext?.affected_rows ?? 0
    );

  /* ==========================================================================
     DAR AVAILABILITY
     ========================================================================== */

  const darAvailable =
    selectedTaxonomy === "Placeholder Values" ||
    selectedTaxonomy === "Duplicate Records";

  /* ==========================================================================
     SELECTION STATE
     ========================================================================== */

  const isHuman =
    selected === "human";

  const isAutomatic =
    selected === "automatic";

  const isDirect =
    selected === "direct";

  /* ==========================================================================
     EXECUTION
     ========================================================================== */

  async function handleContinue() {
    if (
      !assessmentContext ||
      !assessmentContext.selected_taxonomy ||
      !assessmentContext.selected_column
    ) {
      alert(
        "A valid Quality Assessment result is required. Please run Quality Assessment again before selecting an execution mode."
      );
      return;
    }

    if (
      selected === "direct" &&
      !darAvailable
    ) {
      alert(
        "Direct Resolution Service is available only for Placeholder Values and Duplicate Records."
      );

      return;
    }

    try {
      setLoading(true);

      const response =
        await setExecutionMode(
          selected
        );

      sessionStorage.setItem(
        "execution_mode",
        selected
      );

      /* -----------------------------------------------------
         DIRECT RESOLUTION SERVICE
         ----------------------------------------------------- */

      if (
        selected === "direct"
      ) {
        sessionStorage.setItem(
          "direct_resolution_type",
          response?.direct_resolution_type ??
            (
              selectedTaxonomy ===
              "Placeholder Values"
                ? "placeholder_values"
                : "duplicate_records"
            )
        );

        navigate(
          "/direct-resolution"
        );

        return;
      }

      /* -----------------------------------------------------
         EXISTING HYBRID REPAIR FLOW
         ----------------------------------------------------- */

      navigate("/repair");
    } catch (error: any) {
      console.error(
        "Failed to save execution mode:",
        error
      );

      alert(
        error?.response?.data?.detail ??
          error?.message ??
          "Unable to save execution mode."
      );
    } finally {
      setLoading(false);
    }
  }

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
      active: true,
    },
    {
      icon: Wrench,
      label: "Repair",
    },
    {
      icon: Sparkles,
      label: "Explainability",
    },
    {
      icon: ClipboardList,
      label: "Audit",
    },
    {
      icon: FileBarChart2,
      label: "Reports",
    },
    {
      icon: Download,
      label: "Download",
    },
  ];

  /* ==========================================================================
     RENDER
     ========================================================================== */

  return (
    <AppLayout>
      <div className="space-y-6">

        {/* ================================================================
            PAGE HEADER
            ================================================================ */}

        <div>
          <div className="mb-1 text-sm font-medium text-blue-600">
            Step 4 of 9 • Data Quality Workflow
          </div>

          <h1 className="text-3xl font-bold text-slate-900">
            Repair Execution Mode
          </h1>

          <p className="mt-1 text-sm text-slate-500">
            Choose how the repair process should be executed for the
            assessed data.
          </p>
        </div>

        {/* ================================================================
            WORKFLOW
            ================================================================ */}

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="grid grid-cols-9 gap-2 text-center">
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
                            ? "bg-blue-600 text-white"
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
            CONTEXT SUMMARY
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

          {/* Selected Column */}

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

                <p className="mt-1 truncate font-semibold text-slate-800">
                  {selectedColumn}
                </p>
              </div>
            </div>
          </div>

          {/* Selected Taxonomy */}

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-violet-50">
                <Settings2
                  size={19}
                  className="text-violet-600"
                  aria-hidden="true"
                />
              </div>

              <div className="min-w-0">
                <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
                  Selected Taxonomy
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
                  {Number.isFinite(
                    affectedRows
                  )
                    ? affectedRows.toLocaleString()
                    : "0"}
                </p>
              </div>
            </div>
          </div>

        </div>

        {/* ================================================================
            CHOOSE EXECUTION MODE
            ================================================================ */}

        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">

          <div className="mb-5">
            <h2 className="text-xl font-bold text-slate-800">
              Choose Execution Mode
            </h2>

            <p className="mt-1 text-sm text-slate-500">
              Select how the repair should be handled after quality
              assessment.
            </p>
          </div>

          <div className="grid gap-5 lg:grid-cols-3">

            {/* ============================================================
                HUMAN-IN-THE-LOOP
                ============================================================ */}

            <button
              type="button"
              disabled={darAvailable}
              onClick={() => {
                if (!darAvailable) setSelected("human");
              }}
              className={`rounded-xl border-2 p-6 text-left transition-all ${
                darAvailable
                  ? "cursor-not-allowed border-slate-200 bg-slate-50 opacity-50"
                  : isHuman
                  ? "border-blue-500 bg-blue-50/70 shadow-sm"
                  : "border-slate-200 bg-white hover:border-blue-300 hover:bg-slate-50"
              }`}
            >
              <div className="flex items-start justify-between gap-4">

                <div className="flex items-start gap-4">

                  <div
                    className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-full ${
                      isHuman
                        ? "bg-blue-100"
                        : "bg-slate-100"
                    }`}
                  >
                    <UserCheck
                      size={24}
                      className={
                        isHuman
                          ? "text-blue-600"
                          : "text-slate-500"
                      }
                      aria-hidden="true"
                    />
                  </div>

                  <div>
                    <h3 className="text-lg font-bold text-slate-800">
                      Human-in-the-Loop
                    </h3>

                    <p className="mt-1 text-sm leading-5 text-slate-500">
                      Review and approve the repair before it is applied.
                    </p>
                  </div>

                </div>

                <div
                  className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full border-2 ${
                    isHuman
                      ? "border-blue-600"
                      : "border-slate-300"
                  }`}
                >
                  {isHuman && (
                    <div className="h-2.5 w-2.5 rounded-full bg-blue-600" />
                  )}
                </div>

              </div>

              <div className="my-5 border-t border-slate-200" />

              <ul className="space-y-3 text-sm text-slate-600">

                <li className="flex items-center gap-2">
                  <CheckCircle2
                    size={15}
                    className="text-emerald-600"
                    aria-hidden="true"
                  />
                  Review each proposed repair
                </li>

                <li className="flex items-center gap-2">
                  <CheckCircle2
                    size={15}
                    className="text-emerald-600"
                    aria-hidden="true"
                  />
                  Approve, modify, or reject
                </li>

                <li className="flex items-center gap-2">
                  <CheckCircle2
                    size={15}
                    className="text-emerald-600"
                    aria-hidden="true"
                  />
                  Changes require user confirmation
                </li>

                <li className="flex items-center gap-2">
                  <CheckCircle2
                    size={15}
                    className="text-emerald-600"
                    aria-hidden="true"
                  />
                  Recommended for medical data review
                </li>

              </ul>
            </button>

            {/* ============================================================
                FULLY AUTOMATIC
                ============================================================ */}

            <button
              type="button"
              disabled={darAvailable}
              onClick={() => {
                if (!darAvailable) setSelected("automatic");
              }}
              className={`rounded-xl border-2 p-6 text-left transition-all ${
                darAvailable
                  ? "cursor-not-allowed border-slate-200 bg-slate-50 opacity-50"
                  : isAutomatic
                  ? "border-blue-500 bg-blue-50/70 shadow-sm"
                  : "border-slate-200 bg-white hover:border-blue-300 hover:bg-slate-50"
              }`}
            >
              <div className="flex items-start justify-between gap-4">

                <div className="flex items-start gap-4">

                  <div
                    className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-full ${
                      isAutomatic
                        ? "bg-emerald-100"
                        : "bg-slate-100"
                    }`}
                  >
                    <Cpu
                      size={24}
                      className={
                        isAutomatic
                          ? "text-emerald-600"
                          : "text-slate-500"
                      }
                      aria-hidden="true"
                    />
                  </div>

                  <div>
                    <h3 className="text-lg font-bold text-slate-800">
                      Fully Automatic
                    </h3>

                    <p className="mt-1 text-sm leading-5 text-slate-500">
                      Execute the repair automatically without manual approval.
                    </p>
                  </div>

                </div>

                <div
                  className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full border-2 ${
                    isAutomatic
                      ? "border-blue-600"
                      : "border-slate-300"
                  }`}
                >
                  {isAutomatic && (
                    <div className="h-2.5 w-2.5 rounded-full bg-blue-600" />
                  )}
                </div>

              </div>

              <div className="my-5 border-t border-slate-200" />

              <ul className="space-y-3 text-sm text-slate-600">

                <li className="flex items-center gap-2">
                  <CheckCircle2
                    size={15}
                    className="text-emerald-600"
                    aria-hidden="true"
                  />
                  Executes automatically
                </li>

                <li className="flex items-center gap-2">
                  <CheckCircle2
                    size={15}
                    className="text-emerald-600"
                    aria-hidden="true"
                  />
                  No user interaction
                </li>

                <li className="flex items-center gap-2">
                  <CheckCircle2
                    size={15}
                    className="text-emerald-600"
                    aria-hidden="true"
                  />
                  Fast execution
                </li>

                <li className="flex items-center gap-2">
                  <CheckCircle2
                    size={15}
                    className="text-emerald-600"
                    aria-hidden="true"
                  />
                  Suitable for trusted repair strategies
                </li>

              </ul>
            </button>

            {/* ============================================================
                DIRECT RESOLUTION SERVICE
                ============================================================ */}

            <button
              type="button"
              disabled={!darAvailable}
              onClick={() => {
                if (darAvailable) {
                  setSelected("direct");
                }
              }}
              className={`rounded-xl border-2 p-6 text-left transition-all ${
                !darAvailable
                  ? "cursor-not-allowed border-slate-200 bg-slate-50 opacity-60"
                  : isDirect
                  ? "border-violet-500 bg-violet-50/70 shadow-sm"
                  : "border-slate-200 bg-white hover:border-violet-300 hover:bg-slate-50"
              }`}
            >
              <div className="flex items-start justify-between gap-4">

                <div className="flex items-start gap-4">

                  <div
                    className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-full ${
                      isDirect
                        ? "bg-violet-100"
                        : "bg-slate-100"
                    }`}
                  >
                    <Zap
                      size={24}
                      className={
                        isDirect
                          ? "text-violet-600"
                          : "text-slate-500"
                      }
                      aria-hidden="true"
                    />
                  </div>

                  <div>
                    <div className="flex items-center gap-2">
                      <h3 className="text-lg font-bold text-slate-800">
                        Direct Resolution Service
                      </h3>

                      {darAvailable && (
                        <span className="rounded-full bg-violet-100 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-violet-700">
                          DAR
                        </span>
                      )}
                    </div>

                    <p className="mt-1 text-sm leading-5 text-slate-500">
                      Resolve simple, low-impact errors directly before download.
                    </p>
                  </div>

                </div>

                <div
                  className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full border-2 ${
                    isDirect
                      ? "border-violet-600"
                      : "border-slate-300"
                  }`}
                >
                  {isDirect && (
                    <div className="h-2.5 w-2.5 rounded-full bg-violet-600" />
                  )}
                </div>

              </div>

              <div className="my-5 border-t border-slate-200" />

              {darAvailable ? (
                <ul className="space-y-3 text-sm text-slate-600">

                  <li className="flex items-center gap-2">
                    <CheckCircle2
                      size={15}
                      className="text-emerald-600"
                      aria-hidden="true"
                    />
                    Simple direct resolution
                  </li>

                  <li className="flex items-center gap-2">
                    <CheckCircle2
                      size={15}
                      className="text-emerald-600"
                      aria-hidden="true"
                    />
                    No repair proposal review
                  </li>

                  <li className="flex items-center gap-2">
                    <CheckCircle2
                      size={15}
                      className="text-emerald-600"
                      aria-hidden="true"
                    />
                    No explainability or audit step
                  </li>

                  <li className="flex items-center gap-2">
                    <CheckCircle2
                      size={15}
                      className="text-emerald-600"
                      aria-hidden="true"
                    />
                    Goes directly to download
                  </li>

                </ul>
              ) : (
                <div className="rounded-lg border border-slate-200 bg-white p-3">
                  <p className="text-xs leading-5 text-slate-500">
                    Available only for Placeholder Values and Duplicate Records.
                  </p>
                </div>
              )}

            </button>

          </div>
        </div>

        {/* ================================================================
            WHAT HAPPENS NEXT
            ================================================================ */}

        <div
          className={`rounded-xl border p-6 shadow-sm ${
            isHuman
              ? "border-blue-100 bg-blue-50/60"
              : isAutomatic
              ? "border-emerald-100 bg-emerald-50/60"
              : "border-violet-100 bg-violet-50/60"
          }`}
        >
          <div className="flex items-start gap-4">

            <div
              className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-full ${
                isHuman
                  ? "bg-blue-100"
                  : isAutomatic
                  ? "bg-emerald-100"
                  : "bg-violet-100"
              }`}
            >
              {isHuman ? (
                <UserCheck
                  size={22}
                  className="text-blue-600"
                  aria-hidden="true"
                />
              ) : isAutomatic ? (
                <Cpu
                  size={22}
                  className="text-emerald-600"
                  aria-hidden="true"
                />
              ) : (
                <Zap
                  size={22}
                  className="text-violet-600"
                  aria-hidden="true"
                />
              )}
            </div>

            <div>
              <h2 className="text-lg font-bold text-slate-800">
                What Happens Next
              </h2>

              {darAvailable && (
                <p className="mt-2 text-xs font-medium text-violet-700">
                  Human-in-the-Loop and Fully Automatic are unavailable for Placeholder Values and Duplicate Records. Direct Resolution Service is required.
                </p>
              )}

              <p className="mt-2 text-sm leading-6 text-slate-600">
                {isHuman
                  ? "The repair layer will generate repair proposals for the affected records. Each proposed value will be presented for human review before it is applied to the dataset."
                  : isAutomatic
                  ? "The repair layer will generate and execute repair proposals automatically for the affected records without requiring manual approval for each proposal."
                  : "The Direct Resolution Service layer will resolve the selected low-impact error directly. Placeholder Values can be replaced using the available value strategy, while Duplicate Records can be cleared by retaining the first occurrence. The repaired dataset will then proceed directly to Download."}
              </p>
            </div>

          </div>
        </div>

        {/* ================================================================
            CONTINUE
            ================================================================ */}

        <div className="flex justify-end pb-2">

          <Button
            onClick={handleContinue}
            disabled={
              loading ||
              !assessmentContext ||
              (isDirect && !darAvailable)
            }
            className="px-6"
          >
            {loading
              ? "Saving..."
              : isDirect
              ? "Continue to Direct Resolution"
              : "Continue to Hybrid Repair"}

            <ArrowRight
              size={17}
              className="ml-2"
              aria-hidden="true"
            />
          </Button>

        </div>

      </div>
    </AppLayout>
  );
}