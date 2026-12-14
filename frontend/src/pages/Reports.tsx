
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import AppLayout from "@/components/layout/AppLayout";
import { Button } from "@/components/ui/button";
import WorkflowProgress from "@/components/workflow/WorkflowProgress";

import { getReport } from "@/services/reportService";
import {
  downloadRepairedDataset,
  downloadAuditLog,
} from "@/services/downloadService";

import {
  Activity,
  ArrowLeft,
  CheckCircle2,
  Database,
  Download,
  FileArchive,
  FileCheck2,
  FileSpreadsheet,
  RotateCcw,
} from "lucide-react";

/* ==========================================================================
   TYPES
   ========================================================================== */

interface ReportOperation {
  operation_id?: string;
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
  metadata?: {
    before_value?: unknown;
    after_value?: unknown;
    replacement_value?: unknown;
    affected_rows_count?: number;
    original_missing_values?: number;
    timestamp?: string;
    [key: string]: unknown;
  };
  timestamp?: string;
  [key: string]: unknown;
}

interface ReportData {
  dataset_name?: string;
  total_rows?: number;
  total_columns?: number;
  operations?: ReportOperation[];
  repair_operations?: ReportOperation[];
  reports?: ReportOperation[];
  summary?: {
    total_operations?: number;
    successful_operations?: number;
    repaired_rows?: number;
    columns_processed?: number;
  };
  [key: string]: unknown;
}

/* ==========================================================================
   CONSTANTS
   ========================================================================== */

const REPAIR_OPERATIONS_KEY = "repair_operations";
const DATASET_NAME_KEY = "dataset_name";

/* ==========================================================================
   HELPERS
   ========================================================================== */

function readSession<T>(key: string): T | null {
  try {
    const value = sessionStorage.getItem(key);
    return value ? (JSON.parse(value) as T) : null;
  } catch {
    return null;
  }
}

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

function formatStatus(status?: string): string {
  if (!status) return "Successful";

  const normalized = status.toLowerCase().trim();

  if (
    [
      "success",
      "successful",
      "completed",
      "approved",
    ].includes(normalized)
  ) {
    return "Successful";
  }

  return status;
}

function getColumn(operation: ReportOperation): string {
  return operation.column ?? operation.selected_column ?? "—";
}

function getTaxonomy(operation: ReportOperation): string {
  return operation.taxonomy ?? operation.detected_taxonomy ?? "—";
}

function getRepairMethod(operation: ReportOperation): string {
  return operation.repair_method ?? operation.recommended_method ?? "—";
}

function getRepairedCount(operation: ReportOperation): number {
  return Number(
    operation.repaired_count ??
      operation.metadata?.affected_rows_count ??
      0,
  );
}

function getOperationKey(
  operation: ReportOperation,
  index: number,
): string {
  if (operation.operation_id) {
    return `id:${operation.operation_id}`;
  }

  return [
    getColumn(operation),
    getTaxonomy(operation),
    getRepairMethod(operation),
    operation.execution_mode ?? "",
    operation.timestamp ?? operation.metadata?.timestamp ?? "",
    index,
  ].join("|");
}

function normalizeOperations(value: unknown): ReportOperation[] {
  if (Array.isArray(value)) {
    return value as ReportOperation[];
  }

  if (typeof value !== "object" || value === null) {
    return [];
  }

  const data = value as {
    operations?: unknown;
    repair_operations?: unknown;
    reports?: unknown;
  };

  if (Array.isArray(data.operations)) {
    return data.operations as ReportOperation[];
  }

  if (Array.isArray(data.repair_operations)) {
    return data.repair_operations as ReportOperation[];
  }

  if (Array.isArray(data.reports)) {
    return data.reports as ReportOperation[];
  }

  return [];
}

function mergeOperations(
  reportOperations: ReportOperation[],
  sessionOperations: ReportOperation[],
): ReportOperation[] {
  const merged = new Map<string, ReportOperation>();

  sessionOperations.forEach((operation, index) => {
    merged.set(getOperationKey(operation, index), operation);
  });

  reportOperations.forEach((operation, index) => {
    const key = getOperationKey(operation, index);
    const existing = merged.get(key);

    if (!existing) {
      merged.set(key, operation);
      return;
    }

    merged.set(key, {
      ...existing,
      ...operation,
      metadata: {
        ...(existing.metadata ?? {}),
        ...(operation.metadata ?? {}),
      },
    });
  });

  return Array.from(merged.values());
}

/* ==========================================================================
   SUMMARY CARD
   ========================================================================== */

function SummaryCard({
  icon: Icon,
  label,
  value,
  iconClass,
}: {
  icon: typeof Database;
  label: string;
  value: string;
  iconClass: string;
}) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="flex items-center gap-3">
        <div
          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${iconClass}`}
        >
          <Icon size={18} />
        </div>

        <div className="min-w-0 flex-1">
          <p className="text-[10px] font-medium uppercase tracking-wide text-slate-400">
            {label}
          </p>

          <p
            className="mt-1 break-words text-sm font-bold leading-5 text-slate-900 [overflow-wrap:anywhere]"
            title={value}
          >
            {value}
          </p>
        </div>
      </div>
    </div>
  );
}

/* ==========================================================================
   FILE CARD
   ========================================================================== */

function FileCard({
  icon: Icon,
  title,
  fileName,
  fileType,
  description,
  details,
  onDownload,
  iconClass,
  buttonClass,
}: {
  icon: typeof FileSpreadsheet;
  title: string;
  fileName: string;
  fileType: string;
  description: string;
  details: string[];
  onDownload: () => void;
  iconClass: string;
  buttonClass?: string;
}) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex items-start justify-between gap-4">
        <div className="flex min-w-0 items-start gap-3">
          <div
            className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-lg ${iconClass}`}
          >
            <Icon size={21} />
          </div>

          <div className="min-w-0">
            <h3 className="text-sm font-bold text-slate-900">
              {title}
            </h3>

            <p
              className="mt-1 break-words text-xs font-semibold leading-5 text-slate-700 [overflow-wrap:anywhere]"
              title={fileName}
            >
              {fileName}
            </p>
          </div>
        </div>

        <span className="shrink-0 rounded-full bg-emerald-50 px-2.5 py-1 text-[10px] font-semibold text-emerald-700">
          Ready
        </span>
      </div>

      <div className="mt-4 rounded-lg border border-slate-100 bg-slate-50 p-3">
        <div className="grid grid-cols-2 gap-3">
          <div>
            <p className="text-[10px] uppercase tracking-wide text-slate-400">
              File Type
            </p>
            <p className="mt-1 text-xs font-semibold text-slate-700">
              {fileType}
            </p>
          </div>

          <div>
            <p className="text-[10px] uppercase tracking-wide text-slate-400">
              Status
            </p>
            <p className="mt-1 flex items-center gap-1 text-xs font-semibold text-emerald-600">
              <CheckCircle2 size={13} />
              Available
            </p>
          </div>
        </div>
      </div>

      <p className="mt-4 text-xs leading-5 text-slate-500">
        {description}
      </p>

      <div className="mt-4 space-y-2">
        {details.map((detail, index) => (
          <div key={index} className="flex items-start gap-2">
            <CheckCircle2
              size={13}
              className="mt-0.5 shrink-0 text-emerald-500"
            />
            <span className="text-xs text-slate-600">
              {detail}
            </span>
          </div>
        ))}
      </div>

      <div className="mt-5">
        <Button
          onClick={onDownload}
          className={`w-full gap-2 ${buttonClass ?? ""}`}
        >
          <Download size={16} />
          Download {title}
        </Button>
      </div>
    </div>
  );
}

/* ==========================================================================
   REPORTS PAGE
   ========================================================================== */

export default function Reports() {
  const navigate = useNavigate();

  function handleRepairAnotherColumn() {
    navigate("/columns");
  }

  const [loading, setLoading] = useState(true);
  const [report, setReport] = useState<ReportData | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    loadReport();
  }, []);

  async function loadReport() {
    try {
      setLoading(true);
      setError("");

      const response = await getReport();
      setReport(response ?? null);
    } catch (err) {
      console.error("Reports loading failed:", err);

      const storedOperations =
        readSession<ReportOperation[]>(REPAIR_OPERATIONS_KEY);

      if (storedOperations && storedOperations.length > 0) {
        setReport({
          dataset_name:
            sessionStorage.getItem(DATASET_NAME_KEY) ??
            "Uploaded Dataset",
          operations: storedOperations,
          repair_operations: storedOperations,
          summary: {
            total_operations: storedOperations.length,
            successful_operations: storedOperations.filter(
              (operation) =>
                formatStatus(
                  operation.repair_status ?? operation.status,
                ) === "Successful",
            ).length,
            repaired_rows: storedOperations.reduce(
              (total, operation) =>
                total + getRepairedCount(operation),
              0,
            ),
            columns_processed: new Set(
              storedOperations
                .map(getColumn)
                .filter((column) => column !== "—"),
            ).size,
          },
        });
      } else {
        setError("Unable to load the final report.");
      }
    } finally {
      setLoading(false);
    }
  }

  const operations = useMemo(() => {
    const reportOperations = normalizeOperations(report);
    const sessionOperations =
      readSession<ReportOperation[]>(REPAIR_OPERATIONS_KEY) ?? [];

    return mergeOperations(reportOperations, sessionOperations);
  }, [report]);

  const datasetName =
    report?.dataset_name ??
    sessionStorage.getItem(DATASET_NAME_KEY) ??
    "Uploaded Dataset";

  const totalRows = report?.total_rows;
  const totalColumns = report?.total_columns;

  const columnsProcessed =
    report?.summary?.columns_processed ??
    new Set(
      operations
        .map(getColumn)
        .filter((column) => column !== "—"),
    ).size;

  const totalOperations =
    report?.summary?.total_operations ??
    (report as (ReportData & { total_operations?: number }) | null)
      ?.total_operations ??
    operations.length;

  const repairedRows =
    report?.summary?.repaired_rows ??
    (report as (ReportData & { total_repaired_rows?: number }) | null)
      ?.total_repaired_rows ??
    operations.reduce(
      (total, operation) => total + getRepairedCount(operation),
      0,
    );

  const successfulOperations =
    report?.summary?.successful_operations ??
    (report as (ReportData & { successful_operations?: number }) | null)
      ?.successful_operations ??
    operations.filter(
      (operation) =>
        formatStatus(
          operation.repair_status ?? operation.status,
        ) === "Successful",
    ).length;

  const lastDot = datasetName.lastIndexOf(".");
  const repairedDatasetFile =
    lastDot > 0
      ? `${datasetName.substring(0, lastDot)}_repaired.csv`
      : `${datasetName}_repaired.csv`;

  const auditLogFile = "repair_audit_log.csv";

  /* LOADING */

  if (loading) {
    return (
      <AppLayout>
        <div className="mx-auto max-w-7xl space-y-5">
          <div>
            <div className="mb-1 text-sm font-medium text-blue-600">
              Step 9 of 9 • Data Quality Workflow
            </div>
            <h1 className="text-3xl font-bold text-slate-900">
              Reports
            </h1>
            <p className="mt-1 text-sm text-slate-500">
              Final deliverables generated from the completed
              EHR data-quality repair session.
            </p>
          </div>

          <WorkflowProgress current={9} />

          <div className="rounded-xl border border-slate-200 bg-white p-12 text-center shadow-sm">
            <Activity className="mx-auto mb-4 h-9 w-9 animate-spin text-blue-600" />
            <h2 className="text-lg font-semibold text-slate-800">
              Preparing Final Reports
            </h2>
            <p className="mt-1 text-sm text-slate-500">
              Preparing the repaired dataset and audit log...
            </p>
          </div>
        </div>
      </AppLayout>
    );
  }

  /* ERROR */

  if (error && operations.length === 0) {
    return (
      <AppLayout>
        <div className="mx-auto max-w-7xl space-y-5">
          <div>
            <div className="mb-1 text-sm font-medium text-blue-600">
              Step 9 of 9 • Data Quality Workflow
            </div>
            <h1 className="text-3xl font-bold text-slate-900">
              Reports
            </h1>
            <p className="mt-1 text-sm text-slate-500">
              Final deliverables generated from the completed
              repair session.
            </p>
          </div>

          <WorkflowProgress current={9} />

          <div className="rounded-xl border border-red-200 bg-red-50 p-6">
            <h2 className="font-semibold text-red-700">
              Unable to Load Final Report
            </h2>
            <p className="mt-1 text-sm text-red-600">
              {error}
            </p>
            <div className="mt-5 flex justify-end">
              <Button variant="outline" onClick={loadReport}>
                Retry
              </Button>
            </div>
          </div>
        </div>
      </AppLayout>
    );
  }

  /* MAIN UI */

  return (
    <AppLayout>
      <div className="mx-auto max-w-7xl space-y-5">
        <div>
          <div className="mb-1 text-sm font-medium text-blue-600">
            Step 9 of 9 • Data Quality Workflow
          </div>
          <h1 className="text-3xl font-bold text-slate-900">
            Reports
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            Final deliverables generated from the completed
            EHR data-quality repair session.
          </p>
        </div>

        <WorkflowProgress current={9} />

        {/* FINAL SESSION SUMMARY — Total Rows card removed */}

        <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="mb-4">
            <h2 className="text-base font-bold text-slate-900">
              Final Repair Summary
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Compact overview of the completed repair session.
            </p>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <SummaryCard
              icon={Database}
              label="Dataset"
              value={datasetName}
              iconClass="bg-blue-50 text-blue-600"
            />

            <SummaryCard
              icon={FileSpreadsheet}
              label="Columns Processed"
              value={columnsProcessed.toLocaleString()}
              iconClass="bg-emerald-50 text-emerald-600"
            />

            <SummaryCard
              icon={FileCheck2}
              label="Rows Repaired"
              value={repairedRows.toLocaleString()}
              iconClass="bg-blue-50 text-blue-600"
            />

            <SummaryCard
              icon={CheckCircle2}
              label="Successful Operations"
              value={successfulOperations.toLocaleString()}
              iconClass="bg-emerald-50 text-emerald-600"
            />
          </div>
        </section>

        {/* GENERATED DELIVERABLES */}

        <section>
          <div className="mb-4">
            <h2 className="text-lg font-bold text-slate-900">
              Generated Deliverables
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Final files produced by the framework and available
              for download.
            </p>
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <FileCard
              icon={FileSpreadsheet}
              title="Repaired Dataset"
              fileName={repairedDatasetFile}
              fileType="CSV"
              description="Contains the final repaired dataset after all selected column-level repair operations have been applied."
              details={[
                `${
                  totalRows !== undefined
                    ? totalRows.toLocaleString()
                    : "Final"
                } records`,
                `${
                  totalColumns !== undefined
                    ? totalColumns.toLocaleString()
                    : "All"
                } dataset columns preserved`,
                `${columnsProcessed} column${
                  columnsProcessed === 1 ? "" : "s"
                } processed`,
                `${repairedRows} row${
                  repairedRows === 1 ? "" : "s"
                } repaired`,
              ]}
              onDownload={downloadRepairedDataset}
              iconClass="bg-blue-50 text-blue-600"
            />

            <FileCard
              icon={FileArchive}
              title="Audit Log"
              fileName={auditLogFile}
              fileType="CSV"
              description="Contains the complete operation-level audit history recorded during the repair session."
              details={[
                `${totalOperations} repair operation${
                  totalOperations === 1 ? "" : "s"
                } recorded`,
                "Column and detected issue information",
                "Repair method and execution mode",
                "Repair status and operation metadata",
              ]}
              onDownload={downloadAuditLog}
              iconClass="bg-purple-50 text-purple-600"
              buttonClass="bg-purple-600 hover:bg-purple-700"
            />
          </div>
        </section>

        {/* FINAL OUTPUT NOTE */}

        <section className="rounded-xl border border-slate-200 bg-slate-50 p-4">
          <div className="flex items-start gap-3">
            <FileCheck2
              size={18}
              className="mt-0.5 shrink-0 text-slate-600"
            />
            <div>
              <h3 className="text-sm font-semibold text-slate-800">
                Final Output Files
              </h3>
              <p className="mt-1 text-xs leading-5 text-slate-500">
                The repaired dataset contains the final repaired
                data, while the audit log preserves the complete
                repair-operation history. Both files are available
                directly from this Reports layer.
              </p>
            </div>
          </div>
        </section>

        {/* NAVIGATION — preserved */}

        <div className="flex flex-col gap-3 border-t border-slate-200 pt-4 pb-4 sm:flex-row sm:items-center sm:justify-between">
          <Button
            variant="outline"
            onClick={() => navigate("/audit")}
            className="gap-2"
          >
            <ArrowLeft size={16} />
            Back to Audit
          </Button>

          <div className="flex flex-col gap-3 sm:flex-row">
            <Button
              variant="outline"
              onClick={handleRepairAnotherColumn}
              className="gap-2 border-blue-200 text-blue-700 hover:bg-blue-50 hover:text-blue-800"
            >
              <RotateCcw size={16} />
              Repair Another Column
            </Button>

            <Button
              onClick={() => navigate("/dashboard")}
              className="min-w-[220px]"
            >
              Finish Workflow
            </Button>
          </div>
        </div>
      </div>
    </AppLayout>
  );
}
