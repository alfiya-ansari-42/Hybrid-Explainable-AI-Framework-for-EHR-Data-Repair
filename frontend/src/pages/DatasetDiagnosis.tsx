import { Fragment, useEffect, useMemo, useState, type ElementType } from "react";
import { useNavigate } from "react-router-dom";

import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  Columns3,
  Database,
  RefreshCw,
  Search,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";

import AppLayout from "@/components/layout/AppLayout";
import { Button } from "@/components/ui/button";

import {
  runDatasetDiagnosis,
  getDatasetDiagnosis,
  type DatasetDiagnosisResponse,
  type ColumnDiagnosis,
} from "@/services/diagnosisService";


type FindingStatus = "confirmed" | "potential";

const TAXONOMY_ORDER = [
  "Duplicate Records",
  "Placeholder Values",
  "Statistical Anomalies",
  "Implausible Values",
  "Temporal Inconsistencies",
  "Unit Inconsistencies",
  "Semantic & Contextual Inconsistencies",
];

function getTaxonomyOrder(taxonomy: string): number {
  const normalise = (value: string) =>
    value.toLowerCase().replace(/[^a-z]/g, "");

  const target = normalise(taxonomy);
  const index = TAXONOMY_ORDER.findIndex(
    (item) => normalise(item) === target
  );

  // Keep any future/unknown taxonomy after the seven established categories.
  return index === -1 ? TAXONOMY_ORDER.length : index;
}

function formatNumber(value: number | undefined): string {
  return Number(value ?? 0).toLocaleString();
}

function hasFindingEvidence(
  result: ColumnDiagnosis["taxonomy_results"][number]
): result is ColumnDiagnosis["taxonomy_results"][number] & {
  evidence_status: FindingStatus;
} {
  const status = result.evidence_status;
  const hasCount = Number(result.issue_count ?? 0) > 0;
  const hasEvidence =
    Array.isArray(result.evidence) && result.evidence.length > 0;

  return (
    (status === "confirmed" || status === "potential") &&
    (hasCount || hasEvidence)
  );
}

function getStatusLabel(status: FindingStatus): string {
  return status === "confirmed" ? "Confirmed" : "Potential";
}

function getStatusClass(status: FindingStatus): string {
  return status === "confirmed"
    ? "border-red-200 bg-red-50 text-red-700"
    : "border-amber-200 bg-amber-50 text-amber-700";
}

function getStatusIcon(status: FindingStatus) {
  return status === "confirmed" ? AlertCircle : AlertTriangle;
}

export default function DatasetDiagnosis() {
  const navigate = useNavigate();

  const [diagnosis, setDiagnosis] =
    useState<DatasetDiagnosisResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] =
    useState<"All" | FindingStatus>("All");

  useEffect(() => {
    async function loadDiagnosis() {
      try {
        setLoading(true);
        setError("");
        const result = await getDatasetDiagnosis();
        setDiagnosis(result);
      } catch (err: any) {
        if (err?.response?.status !== 404) {
          console.error(err);
          setError("Unable to retrieve the previous diagnosis.");
        }
      } finally {
        setLoading(false);
      }
    }
    loadDiagnosis();
  }, []);

  async function handleRunDiagnosis() {
    try {
      setRunning(true);
      setError("");
      const result = await runDatasetDiagnosis();
      setDiagnosis(result);
      setSearch("");
      setStatusFilter("All");
    } catch (err: any) {
      console.error(err);
      setError(
        err?.response?.data?.detail ??
          "Dataset diagnosis failed. Please check the backend and LLM configuration."
      );
    } finally {
      setRunning(false);
    }
  }

  const taxonomyGroups = useMemo(() => {
    const groups = new Map<
      string,
      Array<{
        column: ColumnDiagnosis;
        result: ColumnDiagnosis["taxonomy_results"][number] & {
          evidence_status: FindingStatus;
        };
      }>
    >();

    for (const column of diagnosis?.columns ?? []) {
      for (const result of column.taxonomy_results ?? []) {
        if (!hasFindingEvidence(result)) continue;
        const findings = groups.get(result.taxonomy) ?? [];
        findings.push({ column, result });
        groups.set(result.taxonomy, findings);
      }
    }

    return Array.from(groups.entries())
      .map(([taxonomy, findings]) => ({
        taxonomy,
        findings,
      }))
      .sort((a, b) => {
        const orderDifference =
          getTaxonomyOrder(a.taxonomy) - getTaxonomyOrder(b.taxonomy);

        if (orderDifference !== 0) return orderDifference;
        return a.taxonomy.localeCompare(b.taxonomy);
      });
  }, [diagnosis]);

  const filteredGroups = useMemo(() => {
    const query = search.trim().toLowerCase();

    return taxonomyGroups
      .map((group) => ({
        ...group,
        findings: group.findings.filter(({ column, result }) => {
          const matchesSearch =
            !query ||
            group.taxonomy.toLowerCase().includes(query) ||
            column.column_name.toLowerCase().includes(query);
          const matchesStatus =
            statusFilter === "All" ||
            result.evidence_status === statusFilter;
          return matchesSearch && matchesStatus;
        }),
      }))
      .filter((group) => group.findings.length > 0);
  }, [taxonomyGroups, search, statusFilter]);

  const diagnosisCounts = useMemo(() => {
    const findings = taxonomyGroups.flatMap((group) => group.findings);
    return {
      totalTaxonomies: taxonomyGroups.length,
      affectedColumns: new Set(
        findings.map(({ column }) => column.column_name)
      ).size,
      confirmed: findings.filter(
        ({ result }) => result.evidence_status === "confirmed"
      ).length,
      potential: findings.filter(
        ({ result }) => result.evidence_status === "potential"
      ).length,
    };
  }, [taxonomyGroups]);

  // Only columns explicitly assessed as "no_issue" belong in this section.
  // "not_assessed" columns must not be presented as clean merely because
  // they have no confirmed or potential findings.
  const columnsWithoutIssues = useMemo(() => {
    const affectedColumnNames = new Set(
      taxonomyGroups.flatMap((group) =>
        group.findings.map(({ column }) => column.column_name)
      )
    );

    return (diagnosis?.columns ?? [])
      .filter(
        (column) =>
          column.diagnosis_status === "no_issue" &&
          !affectedColumnNames.has(column.column_name)
      )
      .map((column) => column.column_name);
  }, [diagnosis, taxonomyGroups]);

  const notAssessedColumnCount = useMemo(
    () =>
      (diagnosis?.columns ?? []).filter(
        (column) => column.diagnosis_status === "not_assessed"
      ).length,
    [diagnosis]
  );

  function handleViewDetails(columnName: string) {
    navigate(`/column-details/${encodeURIComponent(columnName)}`);
  }

  const visibleFindingCount = filteredGroups.reduce(
    (total, group) => total + group.findings.length,
    0
  );

  return (
    <AppLayout>
      <div className="space-y-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div>
            <div className="mb-2 flex items-center gap-2 text-sm text-slate-500">
              <BrainCircuit size={17} />
              <span>AI-Powered Analysis</span>
              <span>›</span>
              <span className="text-slate-700">Dataset Diagnosis</span>
            </div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900">
              AI Dataset Diagnosis
            </h1>
            <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500">
              Review evidence-backed findings grouped by the seven data-quality
              taxonomies. Select a column to inspect its complete diagnosis.
            </p>
          </div>

          <div className="flex flex-wrap gap-3">
            <Button
              type="button"
              variant="outline"
              onClick={() => navigate("/columns")}
            >
              Manual Selection
            </Button>
            <Button
              type="button"
              onClick={handleRunDiagnosis}
              disabled={running || loading}
            >
              {running ? (
                <>
                  <RefreshCw size={16} className="mr-2 animate-spin" />
                  Analyzing Dataset...
                </>
              ) : (
                <>
                  <BrainCircuit size={16} className="mr-2" />
                  {diagnosis ? "Run Diagnosis Again" : "Start AI Diagnosis"}
                </>
              )}
            </Button>
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="flex items-start gap-3 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700"
          >
            <AlertCircle size={19} className="mt-0.5 shrink-0" />
            <div>
              <p className="font-semibold">Diagnosis Error</p>
              <p className="mt-1">{error}</p>
            </div>
          </div>
        )}

        {loading && (
          <div className="rounded-2xl border border-slate-200 bg-white p-12 text-center">
            <RefreshCw
              size={30}
              className="mx-auto animate-spin text-blue-600"
            />
            <p className="mt-4 text-sm font-semibold text-slate-800">
              Loading diagnosis...
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Retrieving the latest dataset analysis.
            </p>
          </div>
        )}

        {!loading && !diagnosis && (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white px-6 py-16 text-center">
            <div className="mx-auto flex h-16 w-16 items-center justify-center rounded-2xl bg-blue-50">
              <BrainCircuit size={30} className="text-blue-600" />
            </div>
            <h2 className="mt-5 text-lg font-semibold text-slate-900">
              Ready to Analyze Your Dataset
            </h2>
            <p className="mx-auto mt-2 max-w-lg text-sm leading-6 text-slate-500">
              Start dataset-wide AI diagnosis to examine relevant columns,
              relationships and evidence across the supported taxonomies.
            </p>
            <Button
              className="mt-6"
              onClick={handleRunDiagnosis}
              disabled={running}
            >
              <BrainCircuit size={16} className="mr-2" />
              Start AI Diagnosis
            </Button>
          </div>
        )}

        {!loading && diagnosis && (
          <>
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex min-w-0 items-center gap-3">
                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-blue-50">
                    <Database size={22} className="text-blue-600" />
                  </div>
                  <div className="min-w-0">
                    <p className="text-xs font-medium uppercase tracking-wide text-slate-400">
                      Analyzed Dataset
                    </p>
                    <h2 className="truncate text-base font-semibold text-slate-900">
                      {diagnosis.dataset.filename ?? "Uploaded Dataset"}
                    </h2>
                  </div>
                </div>
                <div className="flex flex-wrap gap-6">
                  <div>
                    <p className="text-xs text-slate-400">Total Rows</p>
                    <p className="mt-1 text-sm font-semibold text-slate-800">
                      {formatNumber(diagnosis.dataset.total_rows)}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-400">Total Columns</p>
                    <p className="mt-1 text-sm font-semibold text-slate-800">
                      {formatNumber(diagnosis.dataset.total_columns)}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-400">AI Model</p>
                    <p className="mt-1 text-sm font-semibold text-slate-800">
                      {diagnosis.model || "Not specified"}
                    </p>
                  </div>
                </div>
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <SummaryCard
                title="Taxonomies with Findings"
                value={diagnosisCounts.totalTaxonomies}
                icon={BrainCircuit}
                color="blue"
              />
              <SummaryCard
                title="Affected Columns"
                value={diagnosisCounts.affectedColumns}
                icon={Columns3}
                color="blue"
              />
              <SummaryCard
                title="Confirmed Findings"
                value={diagnosisCounts.confirmed}
                icon={AlertCircle}
                color="red"
              />
              <SummaryCard
                title="Potential Findings"
                value={diagnosisCounts.potential}
                icon={AlertTriangle}
                color="amber"
              />
            </div>

            {diagnosis.warnings?.length > 0 && (
              <div className="rounded-xl border border-amber-200 bg-amber-50 px-5 py-4">
                <div className="flex items-center gap-2 text-sm font-semibold text-amber-800">
                  <AlertTriangle size={17} />
                  Diagnosis Warnings
                </div>
                <ul className="mt-2 list-inside list-disc space-y-1 text-xs leading-5 text-amber-800">
                  {diagnosis.warnings.map((warning, index) => (
                    <li key={index}>{warning}</li>
                  ))}
                </ul>
              </div>
            )}

            <section
              aria-labelledby="no-issues-heading"
              className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm"
            >
              <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                <div className="flex items-start gap-3">
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-emerald-50 text-emerald-700">
                    <ShieldCheck size={21} />
                  </div>
                  <div>
                    <h2
                      id="no-issues-heading"
                      className="text-base font-semibold text-slate-900"
                    >
                      No Issues Detected
                    </h2>
                    <p className="mt-1 text-sm leading-5 text-slate-500">
                      {columnsWithoutIssues.length > 0
                        ? `No issues were detected in the following ${formatNumber(columnsWithoutIssues.length)} column${columnsWithoutIssues.length === 1 ? "" : "s"}.`
                        : "No columns were classified as issue-free in this diagnosis."}
                    </p>
                  </div>
                </div>
                <span className="w-fit shrink-0 rounded-full bg-slate-100 px-3 py-1.5 text-xs font-semibold text-slate-700">
                  {formatNumber(columnsWithoutIssues.length)} of {formatNumber(diagnosis.dataset.total_columns)} columns
                </span>
              </div>

              {columnsWithoutIssues.length > 0 ? (
                <div className="mt-4 flex flex-wrap gap-2">
                  {columnsWithoutIssues.map((columnName) => (
                    <span
                      key={columnName}
                      className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700"
                    >
                      {columnName}
                    </span>
                  ))}
                </div>
              ) : (
                <p className="mt-4 text-xs text-slate-500">
                  No unaffected columns were identified in this diagnosis.
                </p>
              )}
              <p className="mt-3 text-xs leading-5 text-slate-400">
                “No issues detected” includes only columns explicitly assessed
                with no identified issue. It does not guarantee that a column
                is error-free.
                {notAssessedColumnCount > 0 && (
                  <>
                    {" "}
                    {formatNumber(notAssessedColumnCount)} column
                    {notAssessedColumnCount === 1 ? " was" : "s were"} not
                    assessed and {notAssessedColumnCount === 1 ? "is" : "are"}{" "}
                    excluded from this list.
                  </>
                )}
              </p>
            </section>

            <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
              <div>
                <h2 className="text-lg font-semibold text-slate-900">
                  Taxonomy-Based Diagnosis
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Findings are grouped in your established taxonomy order.
                  Every affected column has its own dedicated row.
                </p>
              </div>
              <span className="w-fit rounded-full bg-blue-50 px-3 py-1.5 text-xs font-semibold text-blue-700">
                {visibleFindingCount} findings shown
              </span>
            </div>

            <div className="flex flex-col gap-3 sm:flex-row">
              <div className="relative flex-1">
                <Search
                  size={17}
                  className="absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-400"
                />
                <input
                  type="text"
                  placeholder="Search by taxonomy or column name..."
                  value={search}
                  onChange={(event) => setSearch(event.target.value)}
                  className="h-11 w-full rounded-xl border border-slate-200 bg-white pl-10 pr-4 text-sm outline-none focus:border-blue-400 focus:ring-2 focus:ring-blue-100"
                />
              </div>
              <div className="relative">
                <SlidersHorizontal
                  size={15}
                  className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-slate-400"
                />
                <select
                  value={statusFilter}
                  onChange={(event) =>
                    setStatusFilter(event.target.value as "All" | FindingStatus)
                  }
                  className="h-11 w-full min-w-[190px] appearance-none rounded-xl border border-slate-200 bg-white pl-9 pr-4 text-sm text-slate-700 outline-none focus:border-blue-400"
                >
                  <option value="All">All Finding Statuses</option>
                  <option value="confirmed">Confirmed</option>
                  <option value="potential">Potential</option>
                </select>
              </div>
            </div>

            {filteredGroups.length === 0 ? (
              <div className="rounded-xl border border-slate-200 bg-white px-6 py-12 text-center">
                <ShieldCheck size={27} className="mx-auto text-slate-400" />
                <p className="mt-3 text-sm font-semibold text-slate-800">
                  No evidence-backed findings to display
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  Try another search or status filter. Taxonomies without
                  confirmed or potential evidence are intentionally hidden.
                </p>
              </div>
            ) : (
              <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[1080px] border-collapse text-left">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50/90">
                        <th className="w-[5%] px-4 py-4 text-[11px] font-bold uppercase tracking-wider text-slate-500">
                          #
                        </th>
                        <th className="w-[19%] px-4 py-4 text-[11px] font-bold uppercase tracking-wider text-slate-500">
                          Affected Column
                        </th>
                        <th className="w-[25%] px-4 py-4 text-[11px] font-bold uppercase tracking-wider text-slate-500">
                          Detected Evidence
                        </th>
                        <th className="w-[12%] px-4 py-4 text-[11px] font-bold uppercase tracking-wider text-slate-500">
                          Status
                        </th>
                        <th className="w-[23%] px-4 py-4 text-[11px] font-bold uppercase tracking-wider text-slate-500">
                          Suggested Repair Method
                        </th>
                        <th className="w-[16%] px-4 py-4 text-right text-[11px] font-bold uppercase tracking-wider text-slate-500">
                          Action
                        </th>
                      </tr>
                    </thead>

                    <tbody>
                      {filteredGroups.map((group) => (
                        <Fragment key={group.taxonomy}>
                          {/* A dedicated taxonomy band makes the grouping clear. */}
                          <tr className="border-y border-slate-200 bg-slate-50/80">
                            <td colSpan={6} className="px-4 py-3">
                              <div className="flex items-center justify-between gap-3">
                                <div className="flex min-w-0 items-center gap-3">
                                  <span className="h-2.5 w-2.5 shrink-0 rounded-full bg-blue-600" />
                                  <span className="text-sm font-bold text-slate-900">
                                    {group.taxonomy}
                                  </span>
                                </div>
                                <span className="shrink-0 rounded-full border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold tabular-nums text-slate-600">
                                  {group.findings.length} column
                                  {group.findings.length === 1 ? "" : "s"}
                                </span>
                              </div>
                            </td>
                          </tr>

                          {group.findings.map(({ column, result }, index) => {
                            const StatusIcon = getStatusIcon(
                              result.evidence_status
                            );
                            const evidenceCount = Array.isArray(result.evidence)
                              ? result.evidence.length
                              : 0;
                            const issueCount = Number(result.issue_count ?? 0);
                            const displayedCount = Math.max(
                              issueCount,
                              evidenceCount
                            );

                            return (
                              <tr
                                key={`${group.taxonomy}-${column.column_name}`}
                                className="border-b border-slate-100 transition-colors last:border-b-0 hover:bg-blue-50/40"
                              >
                                <td className="px-4 py-4 align-middle">
                                  <span className="inline-flex h-7 min-w-7 items-center justify-center rounded-md bg-slate-100 px-2 text-xs font-semibold tabular-nums text-slate-500">
                                    {index + 1}
                                  </span>
                                </td>

                                <td className="px-4 py-4 align-middle">
                                  <p className="text-sm font-semibold text-slate-800">
                                    {column.column_name}
                                  </p>
                                  <p className="mt-1 text-[11px] text-slate-400">
                                    {column.data_type || "Unknown type"}
                                    {column.domain ? ` · ${column.domain}` : ""}
                                  </p>
                                </td>

                                <td className="px-4 py-4 align-middle">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <span className="inline-flex items-center rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-semibold tabular-nums text-slate-700">
                                      {formatNumber(displayedCount)} issue
                                      {displayedCount === 1 ? "" : "s"}
                                    </span>
                                    {evidenceCount > 0 && (
                                      <span className="text-[11px] text-slate-400">
                                        {formatNumber(evidenceCount)} evidence item
                                        {evidenceCount === 1 ? "" : "s"}
                                      </span>
                                    )}
                                  </div>
                                  <p className="mt-1 text-[11px] leading-4 text-slate-400">
                                    Evidence details are available in the column diagnosis.
                                  </p>
                                </td>

                                <td className="px-4 py-4 align-middle">
                                  <span
                                    className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-1.5 text-[11px] font-semibold ${getStatusClass(
                                      result.evidence_status
                                    )}`}
                                  >
                                    <StatusIcon size={12} />
                                    {getStatusLabel(result.evidence_status)}
                                  </span>
                                </td>

                                <td className="px-4 py-4 align-middle">
                                  <p className="text-xs font-medium leading-5 text-slate-700">
                                    {result.recommended_method || "Not determined"}
                                  </p>
                                  {issueCount > 0 && (
                                    <p className="mt-1 text-[11px] text-slate-400">
                                      {formatNumber(issueCount)} detected finding
                                      {issueCount === 1 ? "" : "s"}
                                    </p>
                                  )}
                                </td>

                                <td className="px-4 py-4 text-right align-middle">
                                  <button
                                    type="button"
                                    onClick={() =>
                                      handleViewDetails(column.column_name)
                                    }
                                    className="inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-lg border border-blue-200 bg-white px-3 py-2 text-xs font-semibold text-blue-700 shadow-sm transition hover:border-blue-300 hover:bg-blue-50 focus:outline-none focus:ring-2 focus:ring-blue-200"
                                    aria-label={`View details for ${column.column_name} under ${group.taxonomy}`}
                                  >
                                    View Details
                                    <ArrowRight size={14} />
                                  </button>
                                </td>
                              </tr>
                            );
                          })}
                        </Fragment>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 bg-slate-50/70 px-5 py-3">
                  <p className="text-xs font-medium text-slate-500">
                    Showing {visibleFindingCount} individual finding
                    {visibleFindingCount === 1 ? "" : "s"} across{" "}
                    {filteredGroups.length} taxonomies
                  </p>
                  <p className="text-xs text-slate-400">
                    Each detected column has its own row within its taxonomy group.
                  </p>
                </div>
              </div>
            )}

            <div className="flex items-start gap-3 rounded-xl border border-blue-100 bg-blue-50/60 px-4 py-4">
              <ShieldCheck
                size={19}
                className="mt-0.5 shrink-0 text-blue-600"
              />
              <p className="text-xs leading-5 text-blue-800">
                Only findings with confirmed or potential evidence are shown.
                Diagnosis results are recommendations for review; no dataset
                values have been modified. Statistical outliers are not
                automatically clinical errors.
              </p>
            </div>
          </>
        )}
      </div>
    </AppLayout>
  );
}

type SummaryCardProps = {
  title: string;
  value: number;
  icon: ElementType;
  color: "blue" | "red" | "amber" | "green";
};

function SummaryCard({
  title,
  value,
  icon: Icon,
  color,
}: SummaryCardProps) {
  const colorClasses = {
    blue: "bg-blue-50 text-blue-600",
    red: "bg-red-50 text-red-600",
    amber: "bg-amber-50 text-amber-600",
    green: "bg-green-50 text-green-600",
  };

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex items-center justify-between">
        <div>
          <p className="text-xs font-medium text-slate-500">{title}</p>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {formatNumber(value)}
          </p>
        </div>
        <div
          className={`flex h-11 w-11 items-center justify-center rounded-xl ${colorClasses[color]}`}
        >
          <Icon size={21} />
        </div>
      </div>
    </div>
  );
}
