
import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import AppLayout from "@/components/layout/AppLayout";
import WorkflowProgress from "@/components/workflow/WorkflowProgress";

import { Button } from "@/components/ui/button";

import {
  Database,
  ShieldCheck,
  Download as DownloadIcon,
  ArrowLeft,
  CheckCircle2,
  FileText,
  Loader2,
  Zap,
} from "lucide-react";

import {
  downloadRepairedDataset,
  downloadAuditLog,
} from "@/services/downloadService";

/* ==========================================================================
   SESSION STORAGE
========================================================================== */

const DATASET_NAME_KEY = "dataset_name";
const REPAIR_OPERATIONS_KEY = "repair_operations";
const EXECUTION_MODE_KEY = "execution_mode";

/* ==========================================================================
   TYPES
========================================================================== */

interface RepairOperation {
  operation_id?: string;

  column?: string;
  selected_column?: string;

  taxonomy?: string;
  detected_taxonomy?: string;

  repair_method?: string;
  recommended_method?: string;

  execution_mode?: string;

  repaired_count?: number;
  affected_rows_count?: number;
  duplicates_removed?: number;

  status?: string;
  repair_status?: string;

  metadata?: {
    affected_rows_count?: number;
    repaired_count?: number;
    rows_repaired?: number;
    duplicates_removed?: number;
    [key: string]: unknown;
  };

  timestamp?: string;

  [key: string]: unknown;
}

/* ==========================================================================
   HELPERS
========================================================================== */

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

function getOperations(): RepairOperation[] {
  const operations =
    readSession<RepairOperation[]>(REPAIR_OPERATIONS_KEY);

  return Array.isArray(operations) ? operations : [];
}

function getColumn(
  operation: RepairOperation
): string | undefined {
  return operation.column ?? operation.selected_column;
}

function getRepairedCount(
  operation: RepairOperation
): number {
  return Number(
    operation.repaired_count ??
      operation.affected_rows_count ??
      operation.duplicates_removed ??
      operation.metadata?.affected_rows_count ??
      operation.metadata?.repaired_count ??
      operation.metadata?.rows_repaired ??
      operation.metadata?.duplicates_removed ??
      0
  );
}

/* ==========================================================================
   DOWNLOAD PAGE
========================================================================== */

export default function Download() {
  const navigate = useNavigate();

  const [downloadingDataset, setDownloadingDataset] =
    useState(false);

  const [downloadingAudit, setDownloadingAudit] =
    useState(false);

  /* ==========================================================================
     SESSION DATA
  ========================================================================== */

  const datasetName =
    sessionStorage.getItem(DATASET_NAME_KEY) ??
    "Uploaded Dataset";

  const executionMode =
    sessionStorage.getItem(EXECUTION_MODE_KEY);

  const isDirectResolution =
    executionMode === "direct";

  const operations = useMemo(
    () => getOperations(),
    []
  );

  const processedColumns = useMemo(() => {
    return new Set(
      operations
        .map((operation) => getColumn(operation))
        .filter(Boolean)
    ).size;
  }, [operations]);

  const repairedRows = useMemo(() => {
    return operations.reduce(
      (total, operation) =>
        total + getRepairedCount(operation),
      0
    );
  }, [operations]);

  /* ==========================================================================
     CONTINUE REPAIR WORKFLOW

     Preserve the existing session. Do not clear repair history or dataset
     state here. The column-selection and backend logic must preserve the
     already-committed repairs.
  ========================================================================== */

  function handleProcessAnotherColumn() {
    navigate("/columns");
  }

  /* ==========================================================================
     DOWNLOAD HANDLERS
  ========================================================================== */

  async function handleDownloadDataset() {
    try {
      setDownloadingDataset(true);

      await downloadRepairedDataset();
    } catch (error: any) {
      console.error(
        "Repaired dataset download failed:",
        error
      );

      alert(
        error?.response?.data?.detail ??
          error?.message ??
          "Unable to download the repaired dataset."
      );
    } finally {
      setDownloadingDataset(false);
    }
  }

  async function handleDownloadAudit() {
    try {
      setDownloadingAudit(true);

      await downloadAuditLog();
    } catch (error: any) {
      console.error(
        "Audit log download failed:",
        error
      );

      alert(
        error?.response?.data?.detail ??
          error?.message ??
          "Unable to download the audit log."
      );
    } finally {
      setDownloadingAudit(false);
    }
  }

  /* ==========================================================================
     UI
  ========================================================================== */

  return (
    <AppLayout>
      <div className="space-y-5">

        {/* PAGE HEADER */}

        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-3xl font-bold text-slate-900">
              Download Center
            </h1>

            {isDirectResolution && (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-1 text-[10px] font-semibold text-amber-700">
                <Zap size={12} />
                Direct Resolution
              </span>
            )}
          </div>

          <p className="mt-1 text-sm text-slate-500">
            {isDirectResolution
              ? "Download your dataset or continue processing another column."
              : "Download your repaired dataset and audit record, or continue repairing additional columns without uploading the dataset again."}
          </p>
        </div>

        {/* WORKFLOW PROGRESS */}

        <WorkflowProgress current={10} />

        {/* SESSION SUMMARY */}

        <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">

            <div>
              <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                {isDirectResolution
                  ? "Direct Resolution"
                  : "Repair Session"}
              </p>

              <h2 className="mt-1 text-base font-bold text-slate-900">
                {datasetName}
              </h2>
            </div>

            <div className="flex flex-wrap gap-3">

              <div className="rounded-lg bg-slate-50 px-3 py-2">
                <p className="text-[10px] text-slate-400">
                  Columns Processed
                </p>

                <p className="mt-0.5 text-sm font-bold text-slate-800">
                  {processedColumns}
                </p>
              </div>

              <div className="rounded-lg bg-slate-50 px-3 py-2">
                <p className="text-[10px] text-slate-400">
                  {isDirectResolution
                    ? "Rows Resolved"
                    : "Rows Repaired"}
                </p>

                <p className="mt-0.5 text-sm font-bold text-slate-800">
                  {repairedRows.toLocaleString()}
                </p>
              </div>

              <div className="rounded-lg bg-slate-50 px-3 py-2">
                <p className="text-[10px] text-slate-400">
                  Operations
                </p>

                <p className="mt-0.5 text-sm font-bold text-slate-800">
                  {operations.length}
                </p>
              </div>

            </div>
          </div>
        </section>

        {/* AVAILABLE DOWNLOADS */}

        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">

          <div className="mb-5">
            <h2 className="text-base font-bold text-slate-900">
              {isDirectResolution
                ? "Dataset Download"
                : "Available Downloads"}
            </h2>

            <p className="mt-1 text-xs text-slate-500">
              {isDirectResolution
                ? "Download the dataset after direct automated resolution."
                : "Export the current dataset containing the repairs committed during this session."}
            </p>
          </div>

          <div
            className={
              isDirectResolution
                ? "grid gap-5"
                : "grid gap-5 md:grid-cols-2"
            }
          >

            {/* REPAIRED DATASET */}

            <div className="rounded-xl border border-blue-200 bg-blue-50/30 p-5">

              <div className="flex items-start justify-between">

                <div className="flex h-11 w-11 items-center justify-center rounded-lg bg-blue-100 text-blue-600">
                  <Database size={22} />
                </div>

                <span className="rounded-full bg-blue-100 px-2.5 py-1 text-[10px] font-semibold text-blue-700">
                  CSV
                </span>

              </div>

              <div className="mt-4">
                <h3 className="text-sm font-bold text-slate-900">
                  {isDirectResolution
                    ? "Resolved Dataset"
                    : "Repaired Dataset"}
                </h3>

                <p className="mt-1 text-xs leading-5 text-slate-500">
                  {isDirectResolution
                    ? "Healthcare dataset after the selected direct automated resolution."
                    : "Dataset containing the successful repairs committed to the current session."}
                </p>
              </div>

              <div className="mt-4 flex items-center gap-2 text-xs font-medium text-emerald-600">
                <CheckCircle2 size={14} />

                <span>
                  {isDirectResolution
                    ? "Resolved dataset ready"
                    : "Updated dataset ready"}
                </span>
              </div>

              <Button
                className="mt-5 w-full"
                onClick={handleDownloadDataset}
                disabled={downloadingDataset}
              >
                {downloadingDataset ? (
                  <Loader2
                    size={15}
                    className="mr-2 animate-spin"
                  />
                ) : (
                  <DownloadIcon
                    size={15}
                    className="mr-2"
                  />
                )}

                {downloadingDataset
                  ? "Preparing Dataset..."
                  : "Download Updated Dataset"}
              </Button>

            </div>

            {/* AUDIT LOG: NORMAL WORKFLOWS ONLY */}

            {!isDirectResolution && (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/30 p-5">

                <div className="flex items-start justify-between">

                  <div className="flex h-11 w-11 items-center justify-center rounded-lg bg-emerald-100 text-emerald-600">
                    <ShieldCheck size={22} />
                  </div>

                  <span className="rounded-full bg-emerald-100 px-2.5 py-1 text-[10px] font-semibold text-emerald-700">
                    JSON
                  </span>

                </div>

                <div className="mt-4">
                  <h3 className="text-sm font-bold text-slate-900">
                    Audit Log
                  </h3>

                  <p className="mt-1 text-xs leading-5 text-slate-500">
                    Technical trace of repair operations, decisions,
                    execution details, and audit metadata.
                  </p>
                </div>

                <div className="mt-4 flex items-center gap-2 text-xs font-medium text-emerald-600">
                  <CheckCircle2 size={14} />

                  <span>
                    Audit log available
                  </span>
                </div>

                <Button
                  variant="outline"
                  className="mt-5 w-full"
                  onClick={handleDownloadAudit}
                  disabled={downloadingAudit}
                >
                  {downloadingAudit ? (
                    <Loader2
                      size={15}
                      className="mr-2 animate-spin"
                    />
                  ) : (
                    <DownloadIcon
                      size={15}
                      className="mr-2"
                    />
                  )}

                  {downloadingAudit
                    ? "Preparing Audit Log..."
                    : "Download Audit Log"}
                </Button>

              </div>
            )}

          </div>
        </section>

        {/* OUTPUT INFORMATION */}

        <section className="rounded-xl border border-slate-200 bg-slate-50 p-4">

          <div className="flex items-start gap-3">

            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-white text-slate-600 shadow-sm">
              <FileText size={18} />
            </div>

            <div>
              <h2 className="text-sm font-semibold text-slate-800">
                {isDirectResolution
                  ? "Direct Resolution"
                  : "Repair Session"}
              </h2>

              <p className="mt-1 text-xs leading-5 text-slate-500">
                {isDirectResolution
                  ? "You can download the resolved dataset or continue to another column if the current session supports it."
                  : "You can continue repairing other columns in the same dataset. Download when you have completed all the repairs you need."}
              </p>
            </div>

          </div>
        </section>

        {/* NEXT STEP: CONTINUE OR FINISH */}

        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">

          <h2 className="text-base font-bold text-slate-900">
            What would you like to do next?
          </h2>

          <p className="mt-1 text-sm leading-5 text-slate-500">
            Continue repairing another column or download the current
            dataset with all committed repairs. You do not need to
            download and upload the dataset after every column.
          </p>

          <div className="mt-5 grid gap-4 sm:grid-cols-2">

            {/* CONTINUE REPAIRING */}

            <div className="rounded-xl border border-blue-200 p-4">

              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-blue-50 text-blue-600">
                <Database size={21} />
              </div>

              <h3 className="mt-3 text-sm font-bold text-slate-900">
                Repair Another Column
              </h3>

              <p className="mt-1 text-xs leading-5 text-slate-500">
                Return to column selection and continue working with
                the current dataset and repair session.
              </p>

              <Button
                variant="outline"
                className="mt-4 w-full"
                onClick={handleProcessAnotherColumn}
              >
                Select Another Column
                <ArrowLeft
                  size={15}
                  className="ml-2 rotate-180"
                />
              </Button>

            </div>

            {/* DOWNLOAD FINAL DATASET */}

            <div className="rounded-xl border border-emerald-200 p-4">

              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-emerald-50 text-emerald-600">
                <DownloadIcon size={21} />
              </div>

              <h3 className="mt-3 text-sm font-bold text-slate-900">
                Finish and Download
              </h3>

              <p className="mt-1 text-xs leading-5 text-slate-500">
                Download the current dataset when you have finished
                repairing all the columns you need.
              </p>

              <Button
                className="mt-4 w-full"
                onClick={handleDownloadDataset}
                disabled={downloadingDataset}
              >
                {downloadingDataset ? (
                  <Loader2
                    size={15}
                    className="mr-2 animate-spin"
                  />
                ) : (
                  <DownloadIcon
                    size={15}
                    className="mr-2"
                  />
                )}

                {downloadingDataset
                  ? "Preparing Dataset..."
                  : "Download Final Dataset"}
              </Button>

            </div>

          </div>

          <div className="mt-5 flex justify-end">
            <Button
              variant="ghost"
              onClick={() => navigate("/dashboard")}
            >
              Finish Workflow
            </Button>
          </div>

        </section>

        {/* BACK NAVIGATION */}

        {!isDirectResolution && (
          <div className="flex justify-start pb-4">
            <Button
              variant="outline"
              onClick={() => navigate("/reports")}
            >
              <ArrowLeft
                size={15}
                className="mr-2"
              />
              Back to Reports
            </Button>
          </div>
        )}

      </div>
    </AppLayout>
  );
}
