import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  AlertTriangle,
  ArrowRight,
  Brain,
  Columns3,
  Database,
  Rows3,
  Sparkles,
} from "lucide-react";

import AppLayout from "@/components/layout/AppLayout";
import WorkflowProgress from "@/components/workflow/WorkflowProgress";
import { Button } from "@/components/ui/button";
import { getMethodRecommendation } from "@/services/methodSelectionService";

interface TaxonomyItem {
  taxonomy: string;
  count: number;
  affected_rows: number;
  affected_rate: number;
}

interface AssessmentContext {
  selected_column: string;
  total_rows: number;
  detected_taxonomies: TaxonomyItem[];
  message?: string;
}

interface RecommendationResult {
  column_name?: string;
  detected_taxonomy?: string;
  recommended_method?: string;
  clinical_entity?: string;
}

const ASSESSMENT_STORAGE_KEY =
  "quality_assessment_context";

const DATASET_STORAGE_KEY =
  "dataset_name";

const METHOD_RECOMMENDATION_STORAGE_KEY =
  "method_recommendation";

export default function LLMRecommendation() {
  const navigate = useNavigate();

  const [loading, setLoading] =
    useState(false);

  const [result, setResult] =
    useState<RecommendationResult | null>(null);

  const [assessmentContext, setAssessmentContext] =
    useState<AssessmentContext | null>(null);

  const [datasetName, setDatasetName] =
    useState("Uploaded Dataset");

  // =====================================================
  // LOAD STORED CONTEXT
  // =====================================================

  useEffect(() => {
    try {
      const storedAssessment =
        sessionStorage.getItem(
          ASSESSMENT_STORAGE_KEY
        );

      if (storedAssessment) {
        const parsedAssessment =
          JSON.parse(storedAssessment);

        setAssessmentContext(
          parsedAssessment
        );
      }

      const storedDataset =
        sessionStorage.getItem(
          DATASET_STORAGE_KEY
        );

      if (storedDataset) {
        setDatasetName(storedDataset);
      }

      // Always start this layer without a previous recommendation.
      // A recommendation is generated for the current assessment run.
      sessionStorage.removeItem(
        METHOD_RECOMMENDATION_STORAGE_KEY
      );

      setResult(null);
    } catch (error) {
      console.error(
        "Failed to load LLM recommendation context:",
        error
      );
    }
  }, []);

  // =====================================================
  // PRIMARY ISSUE
  // =====================================================

  const primaryIssue =
    assessmentContext
      ?.detected_taxonomies?.[0] ??
    null;

  // =====================================================
  // RUN RECOMMENDATION
  // =====================================================

  async function runRecommendation() {
    try {
      setLoading(true);

      const response =
        await getMethodRecommendation();

      await new Promise(
        (resolve) =>
          setTimeout(resolve, 700)
      );

      const normalizedResult: RecommendationResult =
        {
          ...response,

          column_name:
            response?.column_name ??
            assessmentContext?.selected_column,

          detected_taxonomy:
            response?.detected_taxonomy ??
            primaryIssue?.taxonomy,
        };

      setResult(
        normalizedResult
      );

      sessionStorage.setItem(
        METHOD_RECOMMENDATION_STORAGE_KEY,
        JSON.stringify(
          normalizedResult
        )
      );
    } catch (error) {
      console.error(
        "Method selection failed:",
        error
      );

      alert(
        "Method selection failed."
      );
    } finally {
      setLoading(false);
    }
  }

  // =====================================================
  // VALUES
  // =====================================================

  const selectedColumn =
    result?.column_name ??
    assessmentContext?.selected_column ??
    "—";

  const detectedTaxonomy =
    result?.detected_taxonomy ??
    primaryIssue?.taxonomy ??
    "—";

  const recommendedMethod =
    result?.recommended_method ??
    "";


  const affectedRows =
    primaryIssue?.affected_rows ??
    0;

  // =====================================================
  // RENDER
  // =====================================================

  return (
    <AppLayout>
      <div className="space-y-6">

        {/* ================================================= */}
        {/* PAGE HEADER                                       */}
        {/* ================================================= */}

        <div>
          <div className="mb-1 flex items-center gap-2 text-sm font-medium text-blue-600">
            <span>Step 4 of 9</span>
            <span className="text-slate-300">
              •
            </span>
            <span>
              Data Quality Workflow
            </span>
          </div>

          <h1 className="text-3xl font-bold tracking-tight">
            LLM Method Recommendation
          </h1>

          <p className="mt-1 text-slate-500">
            AI analyzes the detected data-quality
            issue and recommends the most appropriate
            repair strategy.
          </p>
        </div>

        {/* ================================================= */}
        {/* WORKFLOW                                          */}
        {/* ================================================= */}

        <WorkflowProgress current={4} />

        {/* ================================================= */}
        {/* TOP SUMMARY                                       */}
        {/* ================================================= */}

        <div className="grid gap-4 md:grid-cols-3">

          {/* Dataset */}

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-center gap-3">

              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-blue-50">
                <Database
                  size={20}
                  className="text-blue-600"
                />
              </div>

              <div className="min-w-0">
                <p className="text-xs font-medium uppercase tracking-wide text-slate-400">
                  Dataset
                </p>

                <h3 className="mt-1 truncate text-base font-bold text-slate-800">
                  {datasetName}
                </h3>
              </div>

            </div>
          </div>

          {/* Selected Column */}

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-center gap-3">

              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-emerald-50">
                <Columns3
                  size={20}
                  className="text-emerald-600"
                />
              </div>

              <div className="min-w-0">
                <p className="text-xs font-medium uppercase tracking-wide text-slate-400">
                  Selected Column
                </p>

                <h3 className="mt-1 truncate text-base font-bold text-slate-800">
                  {selectedColumn}
                </h3>
              </div>

            </div>
          </div>

          {/* Affected Rows */}

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-center gap-3">

              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-rose-50">
                <Rows3
                  size={20}
                  className="text-rose-600"
                />
              </div>

              <div className="min-w-0">
                <p className="text-xs font-medium uppercase tracking-wide text-slate-400">
                  Affected Rows
                </p>

                <h3 className="mt-1 truncate text-base font-bold text-slate-800">
                  {affectedRows.toLocaleString()}
                </h3>
              </div>

            </div>
          </div>

        </div>

        {/* ================================================= */}
        {/* GENERATE RECOMMENDATION                           */}
        {/* ================================================= */}

        <div className="rounded-xl border border-slate-200 bg-white p-7 shadow-sm">

          <div className="flex flex-col gap-5 sm:flex-row sm:items-start sm:justify-between">

            <div className="flex items-start gap-3">

              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-violet-50">
                <Brain
                  size={20}
                  className="text-violet-600"
                />
              </div>

              <div>
                <h2 className="text-xl font-semibold text-slate-800">
                  Generate LLM Recommendation
                </h2>

                <p className="mt-1 max-w-3xl text-sm leading-6 text-slate-500">
                  The LLM evaluates the detected error and supporting assessment evidence
                  to recommend the most appropriate repair strategy.
                </p>
              </div>

            </div>

            {!result && (
              <Button
                onClick={runRecommendation}
                disabled={loading || !assessmentContext}
                className="shrink-0 min-w-[210px]"
              >
                {loading
                  ? "Running LLM Recommendation..."
                  : "Run LLM Recommendation"}
              </Button>
            )}

          </div>

          <div className="mt-5 rounded-lg border border-blue-100 bg-blue-50/60 p-4">

            <div className="flex items-start gap-3">

              <Sparkles
                size={18}
                className="mt-0.5 shrink-0 text-blue-600"
              />

              <p className="text-sm leading-6 text-blue-700">
                Method selection determines which repair approach should be used in the
                next stage. No repair value is selected at this stage.
              </p>

            </div>

          </div>

          {loading && (
            <div className="mt-5 rounded-lg border border-blue-100 bg-blue-50/50 p-5">

              <div className="mb-3 flex items-center gap-2 text-blue-600">

                <Brain
                  className="animate-pulse"
                  size={19}
                />

                <span className="text-sm font-medium">
                  AI is analyzing the assessment evidence...
                </span>

              </div>

              <p className="mb-4 text-xs text-slate-500">
                Evaluating the detected issue and selecting the most suitable repair strategy.
              </p>

              <div className="h-2 overflow-hidden rounded-full bg-blue-100">
                <div className="h-full w-1/3 animate-pulse rounded-full bg-blue-600" />
              </div>

            </div>
          )}

        </div>


        {/* ================================================= */}
        {/* RECOMMENDATION RESULT                             */}
        {/* ================================================= */}

        {result && (
          <div className="rounded-xl border border-slate-200 bg-white p-7 shadow-sm">

            {/* Result Header */}

            <div className="mb-6 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">

              <div>
                <h2 className="text-2xl font-bold text-slate-800">
                  Recommendation Result
                </h2>

                <p className="mt-1 text-sm text-slate-500">
                  The LLM analyzed the assessment evidence and selected a repair strategy.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3">

                <div className="w-fit rounded-full bg-emerald-100 px-4 py-2 text-xs font-semibold text-emerald-700">
                  Recommendation Ready
                </div>

                <Button
                  onClick={runRecommendation}
                  disabled={loading || !assessmentContext}
                  className="min-w-[210px] bg-violet-600 hover:bg-violet-700"
                >
                  {loading
                    ? "Running LLM Recommendation..."
                    : "Run Recommendation Again"}
                </Button>

              </div>

            </div>

            {/* Recommended Method */}

            <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-6">

              <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                Recommended Repair Method
              </p>

              <h3 className="mt-3 text-2xl font-bold text-emerald-700">
                {recommendedMethod
                  ? recommendedMethod.replace(
                      /LLM-Based Repair/g,
                      "LLM-Based Contextual Repair"
                    )
                  : "—"}
              </h3>

              <p className="mt-3 text-sm leading-6 text-slate-600">
                The LLM selected this strategy after evaluating the detected{" "}
                <strong>{detectedTaxonomy}</strong> error and the assessment evidence
                for the affected records. The actual replacement values are determined
                during the repair stage, not during method selection.
              </p>

            </div>

            {/* Why This Method */}

            <div className="mt-5 rounded-xl border border-slate-200 bg-white p-6">

              <div className="flex items-start gap-3">

                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-blue-50">
                  <Sparkles
                    size={18}
                    className="text-blue-600"
                  />
                </div>

                <div className="min-w-0">

                  <h3 className="text-lg font-semibold text-slate-800">
                    Why Was This Method Selected?
                  </h3>

                  <p className="mt-1 text-sm text-slate-500">
                    Decision basis for the recommended repair strategy.
                  </p>

                </div>

              </div>

              <p className="mt-5 text-sm leading-7 text-slate-600">
                The detected error is{" "}
                <strong className="text-slate-800">
                  {detectedTaxonomy}
                </strong>{" "}
                in the selected column{" "}
                <strong className="text-slate-800">
                  {selectedColumn}
                </strong>
                . The LLM evaluated the assessment evidence associated with the affected
                records and selected{" "}
                <strong className="text-slate-800">
                  {recommendedMethod
                    ? recommendedMethod.replace(
                        /LLM-Based Repair/g,
                        "LLM-Based Contextual Repair"
                      )
                    : "the recommended repair approach"}
                </strong>{" "}
                because the repair requires contextual evidence rather than simply
                selecting a statistically frequent value. The actual replacement values
                are determined during the repair stage.
              </p>

            </div>

            {/* ================================================= */}
            {/* CONTINUE                                         */}
            {/* ================================================= */}

            <div className="mt-6 flex justify-end">

              <Button
                onClick={() =>
                  navigate(
                    "/execution"
                  )
                }
                disabled={
                  !recommendedMethod
                }
              >
                Continue to Execution Mode

                <ArrowRight
                  className="ml-2"
                  size={18}
                />
              </Button>

            </div>

          </div>
        )}

      </div>
    </AppLayout>
  );
}