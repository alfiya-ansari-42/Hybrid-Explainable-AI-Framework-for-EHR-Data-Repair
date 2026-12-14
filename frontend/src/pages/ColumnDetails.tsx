
import { useEffect, useMemo, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";

import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  Activity,
  CalendarClock,
  Copy,
  FileSearch,
  HeartPulse,
  Ruler,
  Stethoscope,
  Wrench,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Info,
  RefreshCw,
  Tag,
  Table2,
} from "lucide-react";

import AppLayout from "@/components/layout/AppLayout";

import {
  getDatasetDiagnosis,
  type DatasetDiagnosisResponse,
  type ColumnDiagnosis,
  type TaxonomyDiagnosis,
} from "@/services/diagnosisService";


/* ==========================================================================
   GENERAL HELPERS
   ========================================================================== */

function formatNumber(value: unknown): string {
  if (
    value === null ||
    value === undefined ||
    value === ""
  ) {
    return "—";
  }

  const number = Number(value);

  return Number.isFinite(number)
    ? number.toLocaleString(undefined, {
        maximumFractionDigits: 2,
      })
    : String(value);
}


function formatLabel(value: string): string {
  return value
    .replace(/_/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}


function getStatusLabel(status: string): string {
  switch (status) {
    case "confirmed_issue":
      return "Confirmed Issue";

    case "potential_issue":
      return "Potential Issue";

    case "no_issue":
      return "No Issue";

    default:
      return "Not Assessed";
  }
}


function getStatusClass(status: string): string {
  switch (status) {
    case "confirmed_issue":
      return "border-red-200 bg-red-50 text-red-700";

    case "potential_issue":
      return "border-amber-200 bg-amber-50 text-amber-700";

    case "no_issue":
      return "border-green-200 bg-green-50 text-green-700";

    default:
      return "border-slate-200 bg-slate-100 text-slate-600";
  }
}


function getStatusIcon(status: string) {
  switch (status) {
    case "confirmed_issue":
      return AlertCircle;

    case "potential_issue":
      return AlertTriangle;

    case "no_issue":
      return CheckCircle2;

    default:
      return Info;
  }
}


function getColumnIcon(_dataType: string) {
  return Tag;
}


function isObject(
  value: unknown
): value is Record<string, any> {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value)
  );
}


function getFullRecordExamples(evidence: any): Record<string, unknown>[] {
  const candidates = [
    evidence.detected_records,
    evidence.full_records,
    evidence.records,
    evidence.record_examples,
    evidence.examples,
  ];

  for (const candidate of candidates) {
    if (!Array.isArray(candidate)) continue;

    const rows = candidate
      .filter(isObject)
      .map((record: Record<string, any>, index: number) => {
        // Some backend responses wrap the actual dataset row in `full_record`.
        // Expand that object/string so each dataset field becomes a dataframe column.
        let datasetRow: Record<string, unknown> | null = null;
        const fullRecord = record.full_record;

        if (isObject(fullRecord)) {
          datasetRow = fullRecord;
        } else if (typeof fullRecord === "string") {
          try {
            const parsed = JSON.parse(fullRecord);
            if (isObject(parsed)) datasetRow = parsed;
          } catch {
            // Keep the original record if full_record is not valid JSON.
          }
        }

        if (datasetRow) {
          return {
            ...datasetRow,
            __source_row:
              record.source_row ??
              record.row_index ??
              record.dataset_row_number ??
              evidence.row_indices?.[index] ??
              null,
          };
        }

        return {
          ...record,
          __source_row:
            record.source_row ??
            record.row_index ??
            record.dataset_row_number ??
            evidence.row_indices?.[index] ??
            null,
        };
      });

    if (rows.length) return rows;
  }

  if (isObject(evidence.record)) return [evidence.record];
  return [];
}

/* ==========================================================================
   COMPONENT
   ========================================================================== */

export default function ColumnDetails() {

  const navigate = useNavigate();

  const { columnName } = useParams<{
    columnName: string;
  }>();


  const [diagnosis, setDiagnosis] =
    useState<DatasetDiagnosisResponse | null>(null);

  const [column, setColumn] =
    useState<ColumnDiagnosis | null>(null);

  const [loading, setLoading] =
    useState(true);

  const [error, setError] =
    useState("");


  /* ==========================================================================
     LOAD DIAGNOSIS AND SELECTED COLUMN
     ========================================================================== */

  useEffect(() => {

    async function loadColumnDetails() {

      try {

        setLoading(true);
        setError("");

        const result =
          await getDatasetDiagnosis();

        setDiagnosis(result);

        const requestedColumn =
          decodeURIComponent(columnName ?? "");

        const selectedColumn =
          result.columns.find(
            (item) =>
              item.column_name === requestedColumn
          );

        if (!selectedColumn) {
          setColumn(null);

          setError(
            `Column "${requestedColumn}" was not found in the diagnosis.`
          );

          return;
        }

        setColumn(selectedColumn);
        const firstDetected = selectedColumn.taxonomy_results.find(
          (item) =>
            (item.evidence_status === "confirmed" || item.evidence_status === "potential") &&
            (Number(item.issue_count ?? 0) > 0 || item.evidence.length > 0)
        );
        setExpandedTaxonomy(firstDetected?.taxonomy ?? null);

      } catch (err: any) {

        console.error(err);

        setError(
          err?.response?.data?.detail ??
          "Unable to load column diagnosis details."
        );

      } finally {

        setLoading(false);

      }

    }

    loadColumnDetails();

  }, [columnName]);


  const [expandedTaxonomy, setExpandedTaxonomy] =
    useState<string | null>(null);




  /* ==========================================================================
     LOADING STATE
     ========================================================================== */

  if (loading) {

    return (

      <AppLayout>

        <div className="flex min-h-[400px] flex-col items-center justify-center">

          <RefreshCw
            size={30}
            className="animate-spin text-blue-600"
          />

          <p className="mt-4 text-sm font-semibold text-slate-800">
            Loading column details...
          </p>

          <p className="mt-1 text-xs text-slate-500">
            Retrieving diagnosis and profile information.
          </p>

        </div>

      </AppLayout>

    );

  }


  /* ==========================================================================
     ERROR / NOT FOUND STATE
     ========================================================================== */

  if (error || !column || !diagnosis) {

    return (

      <AppLayout>

        <div className="rounded-2xl border border-red-200 bg-white p-10 text-center">

          <AlertCircle
            size={32}
            className="mx-auto text-red-500"
          />

          <h2 className="mt-4 text-lg font-semibold text-slate-900">
            Unable to Load Column
          </h2>

          <p className="mt-2 text-sm text-slate-500">
            {error || "The requested column could not be found."}
          </p>

          <button
            type="button"
            onClick={() => navigate("/diagnosis")}
            className="mt-6 inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-blue-700"
          >

            <ArrowLeft size={16} />

            Back to Diagnosis

          </button>

        </div>

      </AppLayout>

    );

  }


  /* ==========================================================================
     DERIVED INFORMATION
     ========================================================================== */

  const StatusIcon = getStatusIcon(
    column.diagnosis_status
  );

  const ColumnIcon = getColumnIcon(
    column.data_type
  );


  // Show only taxonomy results that contain actual detected evidence.
  const detectedTaxonomies = column.taxonomy_results.filter(
    (item) =>
      (item.evidence_status === "confirmed" || item.evidence_status === "potential") &&
      (Number(item.issue_count ?? 0) > 0 || item.evidence.length > 0)
  );


  /* ==========================================================================
     PAGE
     ========================================================================== */

  return (

    <AppLayout>

      <div className="mx-auto w-full max-w-7xl space-y-8 pb-8">

        {/* ================================================================
            BACK NAVIGATION
        ================================================================ */}

        <button
          type="button"
          onClick={() => navigate("/diagnosis")}
          className="inline-flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-semibold text-slate-600 transition hover:bg-slate-100 hover:text-blue-700"
        >

          <ArrowLeft size={16} />

          Back to Dataset Diagnosis

        </button>


        {/* ================================================================
            COLUMN HEADER
        ================================================================ */}

        <div className="relative isolate overflow-hidden rounded-3xl border border-violet-200/80 bg-gradient-to-br from-white via-violet-50/80 to-fuchsia-50/70 p-6 shadow-[0_18px_45px_rgba(91,33,182,0.10)] sm:p-8">
          {/* Soft decorative glow keeps the header visually connected to the purple taxonomy panels. */}
          <div aria-hidden="true" className="pointer-events-none absolute -right-16 -top-24 -z-10 h-72 w-72 rounded-full bg-violet-300/25 blur-3xl" />
          <div aria-hidden="true" className="pointer-events-none absolute -bottom-28 right-1/3 -z-10 h-56 w-56 rounded-full bg-fuchsia-200/30 blur-3xl" />
          <div className="absolute left-0 top-0 h-full w-1.5 bg-gradient-to-b from-violet-600 via-fuchsia-500 to-indigo-500" />

          <div className="flex flex-col gap-6 lg:flex-row lg:items-start lg:justify-between">
            <div className="flex min-w-0 items-start gap-4 sm:gap-5">
              <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-violet-600 to-fuchsia-600 text-white shadow-lg shadow-violet-300/50 ring-4 ring-white/80 sm:h-16 sm:w-16">
                <ColumnIcon size={27} className="text-white" />
              </div>

              <div className="min-w-0 flex-1">
                <div className="mb-3 flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center rounded-full border border-violet-200 bg-white/80 px-3 py-1 text-[10px] font-extrabold uppercase tracking-[0.16em] text-violet-700 shadow-sm">
                    Column quality profile
                  </span>
                  <span className="text-xs font-semibold text-slate-500">Detected taxonomies</span>
                  {detectedTaxonomies.map((item) => (
                    <span key={item.taxonomy} className="inline-flex items-center rounded-full border border-violet-200/90 bg-violet-100/80 px-3 py-1 text-[11px] font-bold text-violet-800 shadow-sm">
                      {item.taxonomy}
                    </span>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <h1 className="break-all text-3xl font-black tracking-tight text-slate-950 sm:text-4xl">
                    {column.column_name}
                  </h1>
                  <span className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-bold shadow-sm ${getStatusClass(column.diagnosis_status)}`}>
                    <StatusIcon size={14} />
                    {getStatusLabel(column.diagnosis_status)}
                  </span>
                </div>

                <div className="mt-4 flex flex-wrap gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-lg border border-white bg-white/85 px-3 py-2 text-xs text-slate-600 shadow-sm">
                    <span className="font-bold text-violet-700">Data type</span>
                    <span className="font-semibold text-slate-800">{column.data_type}</span>
                  </span>
                  <span className="inline-flex items-center gap-1.5 rounded-lg border border-white bg-white/85 px-3 py-2 text-xs text-slate-600 shadow-sm">
                    <span className="font-bold text-violet-700">Domain</span>
                    <span className="font-semibold text-slate-800">{column.domain}</span>
                  </span>
                </div>
              </div>
            </div>
          </div>

          <div className="mt-6 flex items-start gap-3 rounded-2xl border border-violet-200/80 bg-white/75 p-4 shadow-[0_8px_24px_rgba(109,40,217,0.07)] backdrop-blur-sm sm:ml-[4.75rem] sm:px-5">
            <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-violet-100 text-violet-700">
              <Info size={17} />
            </div>
            <div className="min-w-0">
              <p className="text-[10px] font-extrabold uppercase tracking-[0.14em] text-violet-700">Column insight</p>
              <p className="mt-1 text-sm leading-6 text-slate-700">
                {column.summary || "No additional column explanation was provided."}
              </p>
            </div>
          </div>
        </div>


        {isObject(column.profile?.temporal_analysis) ? (
          <TemporalOverview
            analysis={column.profile.temporal_analysis}
            totalRows={diagnosis.dataset.total_rows}
          />
        ) : isCategoricalColumn(column.data_type) ? (
          <CategoricalOverview
            profile={column.profile ?? {}}
            totalRows={diagnosis.dataset.total_rows}
          />
        ) : null}

        {/* ================================================================
            SECTION 7 - TAXONOMY ANALYSIS
        ================================================================ */}

        <section className="space-y-5">

          <div className="border-b border-slate-200 pb-3">
            <h2 className="text-lg font-bold tracking-tight text-slate-950">Taxonomy Analysis</h2>
            <p className="mt-1 text-sm text-slate-500">Taxonomy findings and recommended repair workflows.</p>
          </div>


          {detectedTaxonomies.length === 0 ? (
            <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
              No taxonomy findings with supporting evidence were detected for this column.
            </div>
          ) : (
            <div className="space-y-3">
              {detectedTaxonomies.map((item) => (
                <TaxonomyDetailCard
                  key={item.taxonomy}
                  item={item}
                  profile={column.profile ?? {}}
                  expanded={expandedTaxonomy === item.taxonomy}
                  onToggle={() =>
                    setExpandedTaxonomy(
                      expandedTaxonomy === item.taxonomy ? null : item.taxonomy
                    )
                  }
                />
              ))}
            </div>
          )}

        </section>


        {/* ================================================================
            NAVIGATION
        ================================================================ */}

        <div className="flex flex-wrap justify-between gap-3">

          <button
            type="button"
            onClick={() => navigate("/diagnosis")}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 hover:bg-slate-50"
          >

            <ArrowLeft size={16} />

            Back to Diagnosis

          </button>

          <button
            type="button"
            onClick={() => navigate("/columns")}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-blue-700"
          >

            Continue to Manual Selection

          </button>

        </div>

      </div>

    </AppLayout>

  );

}


/* ==========================================================================
   TAXONOMY DETAIL CARD
   ========================================================================== */

type TaxonomyDetailCardProps = {
  item: TaxonomyDiagnosis;
  profile: Record<string, unknown>;
  expanded: boolean;
  onToggle: () => void;
};

function getTaxonomyVisual(taxonomy: string) {
  const name = taxonomy.toLowerCase();

  if (name.includes("duplicate")) {
    return {
      Icon: Copy,
      accent: "text-sky-700",
      iconBg: "bg-sky-100",
      border: "border-sky-200",
      soft: "bg-sky-50",
      gradient: "from-sky-600 via-blue-600 to-indigo-600",
      glow: "shadow-[0_14px_34px_rgba(2,132,199,0.16)]",
      label: "Record matching",
    };
  }
  if (name.includes("placeholder")) {
    return {
      Icon: FileSearch,
      accent: "text-violet-700",
      iconBg: "bg-violet-100",
      border: "border-violet-200",
      soft: "bg-violet-50",
      gradient: "from-violet-600 via-purple-600 to-fuchsia-600",
      glow: "shadow-[0_14px_34px_rgba(124,58,237,0.16)]",
      label: "Missingness & placeholders",
    };
  }
  if (name.includes("statistical")) {
    return {
      Icon: Activity,
      accent: "text-indigo-700",
      iconBg: "bg-indigo-100",
      border: "border-indigo-200",
      soft: "bg-indigo-50",
      gradient: "from-indigo-600 via-blue-600 to-cyan-600",
      glow: "shadow-[0_14px_34px_rgba(79,70,229,0.16)]",
      label: "Distribution anomaly",
    };
  }
  if (name.includes("implausible")) {
    return {
      Icon: HeartPulse,
      accent: "text-rose-700",
      iconBg: "bg-rose-100",
      border: "border-rose-200",
      soft: "bg-rose-50",
      gradient: "from-rose-600 via-red-600 to-orange-500",
      glow: "shadow-[0_14px_34px_rgba(225,29,72,0.15)]",
      label: "Clinical plausibility",
    };
  }
  if (name.includes("temporal")) {
    return {
      Icon: CalendarClock,
      accent: "text-amber-700",
      iconBg: "bg-amber-100",
      border: "border-amber-200",
      soft: "bg-amber-50",
      gradient: "from-amber-500 via-orange-500 to-rose-500",
      glow: "shadow-[0_14px_34px_rgba(217,119,6,0.15)]",
      label: "Date & sequence validation",
    };
  }
  if (name.includes("unit")) {
    return {
      Icon: Ruler,
      accent: "text-teal-700",
      iconBg: "bg-teal-100",
      border: "border-teal-200",
      soft: "bg-teal-50",
      gradient: "from-teal-500 via-emerald-600 to-cyan-600",
      glow: "shadow-[0_14px_34px_rgba(13,148,136,0.15)]",
      label: "Measurement consistency",
    };
  }
  return {
    Icon: Stethoscope,
    accent: "text-fuchsia-700",
    iconBg: "bg-fuchsia-100",
    border: "border-fuchsia-200",
    soft: "bg-fuchsia-50",
    gradient: "from-fuchsia-600 via-purple-600 to-indigo-600",
    glow: "shadow-[0_14px_34px_rgba(192,38,211,0.15)]",
    label: "Clinical context review",
  };
}

function TaxonomyDetailCard({ item, profile, expanded, onToggle }: TaxonomyDetailCardProps) {
  const visual = getTaxonomyVisual(item.taxonomy);
  const TaxonomyIcon = visual.Icon;
  const confirmed = item.evidence_status === "confirmed";
  const evidenceStatusClass = confirmed
    ? "border-rose-200 bg-rose-50 text-rose-700"
    : "border-amber-200 bg-amber-50 text-amber-700";
  const isUnitTaxonomy = item.taxonomy.toLowerCase().includes("unit");
  return (
    <article className={`group relative overflow-hidden rounded-2xl border bg-white transition-all duration-300 ${expanded ? `${visual.border} ${visual.glow}` : "border-slate-200 shadow-sm hover:-translate-y-0.5 hover:border-slate-300 hover:shadow-lg"}`}>
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={expanded}
        className="relative flex w-full items-center justify-between gap-4 overflow-hidden px-5 py-5 text-left transition-colors hover:bg-slate-50/80 sm:px-6"
      >
        <div className="flex min-w-0 items-center gap-4">
          <div className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl ${visual.iconBg} ${visual.accent} shadow-inner`}>
            <TaxonomyIcon size={21} strokeWidth={2.2} />
          </div>
          <div className="min-w-0">
            <h3 className="text-sm font-bold tracking-tight text-slate-900">{item.taxonomy}</h3>
            <p className="mt-1 text-xs text-slate-500">{visual.label}</p>
            <div className="mt-2 flex flex-wrap gap-2">
              <span className={`rounded-full border px-3 py-1 text-[11px] font-semibold ${visual.border} ${visual.soft} ${visual.accent}`}>
                {formatLabel(item.applicability)}
              </span>
              <span className={`rounded-full border px-3 py-1 text-[11px] font-semibold ${evidenceStatusClass}`}>
                {formatLabel(item.evidence_status)}
              </span>
            </div>
          </div>
        </div>
        <span className={`flex shrink-0 items-center gap-2 rounded-lg px-3 py-2 text-xs font-bold transition-colors ${expanded ? `${visual.soft} ${visual.accent}` : "text-slate-500 hover:bg-slate-100"}`}>
          {expanded ? "Hide Details" : "View Details"}
          {expanded ? <ChevronUp size={17} /> : <ChevronDown size={17} />}
        </span>
      </button>

      {expanded && (
        isUnitTaxonomy ? (
          <UnitInconsistencyDetails profile={profile} />
        ) : item.taxonomy.toLowerCase().includes("implausible") || item.taxonomy.toLowerCase().includes("clinical plausibility") || item.taxonomy.toLowerCase().includes("statistical") ? (
          <ImplausibleValuesDetails item={item} />
        ) : (
          <GeneralTaxonomyDetails item={item} visual={visual} />
        )
      )}
    </article>
  );
}

type TaxonomyVisual = ReturnType<typeof getTaxonomyVisual>;



function ImplausibleDistributionPanel({ stats, columnName, statistical = false }: { stats: Record<string, any>; columnName: string; statistical?: boolean }) {
  const numberOrNull = (value: unknown): number | null => {
    if (value === null || value === undefined || value === "") return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  };

  const numericPoints = Array.isArray(stats.distribution_points)
    ? stats.distribution_points
        .filter((point: any) => Number.isFinite(Number(point.value)))
        .map((point: any, index: number) => ({
          ...point,
          value: Number(point.value),
          row_number: Number.isFinite(Number(point.row_number)) ? Number(point.row_number) : index + 1,
          z_score: Number.isFinite(Number(point.z_score)) ? Number(point.z_score) : 0,
        }))
        .sort((a: any, b: any) => a.row_number - b.row_number)
    : [];

  const minimum = numberOrNull(stats.minimum) ?? (numericPoints.length ? Math.min(...numericPoints.map((p: any) => p.value)) : null);
  const maximum = numberOrNull(stats.maximum) ?? (numericPoints.length ? Math.max(...numericPoints.map((p: any) => p.value)) : null);
  const q1 = numberOrNull(stats.q1 ?? stats.Q1);
  const median = numberOrNull(stats.median);
  const q3 = numberOrNull(stats.q3 ?? stats.Q3);
  const lowerFence = numberOrNull(stats.lower_iqr_fence);
  const upperFence = numberOrNull(stats.upper_iqr_fence);
  const iqr = numberOrNull(stats.iqr ?? stats.IQR);
  const validCount = numberOrNull(stats.valid_numeric_count ?? stats.numeric_count) ?? numericPoints.length;
  const missingCount = numberOrNull(stats.missing_or_non_numeric_count);
  const hasDistribution = numericPoints.length > 0;
  const hasBoxStats = q1 !== null && median !== null && q3 !== null;
  const statisticalOutliers = numericPoints.filter((point: any) =>
    (lowerFence !== null && point.value < lowerFence) ||
    (upperFence !== null && point.value > upperFence)
  );

  // Signed-log scaling preserves the order of negative and positive values while
  // preventing a few extreme observations from flattening the rest of the plot.
  const scaleValue = (value: number) => Math.sign(value) * Math.log10(1 + Math.abs(value));
  const scaledValues = numericPoints.map((point: any) => scaleValue(point.value));
  const scaledMin = Math.min(0, ...scaledValues);
  const scaledMax = Math.max(1, ...scaledValues);
  const scaledRange = scaledMax - scaledMin || 1;
  const yForValue = (value: number) => 214 - ((scaleValue(value) - scaledMin) / scaledRange) * 145;

  const plotLeft = 86;
  const plotRight = 690;
  const plotWidth = plotRight - plotLeft;
  const floorFrontY = 226;
  const depthX = 42;
  const depthY = -28;

  const pointsForPlot = numericPoints.map((point: any, index: number) => {
    const xRatio = numericPoints.length > 1 ? index / (numericPoints.length - 1) : 0.5;
    const depthRatio = (point.z_score + 4) / 8;
    const clampedDepth = Math.max(0, Math.min(1, depthRatio));
    return {
      ...point,
      x: plotLeft + xRatio * plotWidth + clampedDepth * depthX,
      y: yForValue(point.value) + clampedDepth * depthY,
      floorX: plotLeft + xRatio * plotWidth,
      floorY: floorFrontY + depthY * clampedDepth,
      isOutlier:
        (lowerFence !== null && point.value < lowerFence) ||
        (upperFence !== null && point.value > upperFence),
    };
  });

  const valueTicks = [0, 0.25, 0.5, 0.75, 1].map((ratio) => {
    const scaled = scaledMin + ratio * scaledRange;
    const value = Math.sign(scaled) * (10 ** Math.abs(scaled) - 1);
    return { y: 214 - ratio * 145, label: formatNumber(value) };
  });

  const boxScaleMin = scaleValue(minimum ?? (q1 ?? 0));
  const boxScaleMax = scaleValue(maximum ?? (q3 ?? 1));
  const boxScaleRange = boxScaleMax - boxScaleMin || 1;
  const boxX = (value: number) => 48 + ((scaleValue(value) - boxScaleMin) / boxScaleRange) * 650;
  const inverseScaleValue = (scaled: number) => Math.sign(scaled) * (10 ** Math.abs(scaled) - 1);
  const boxLow = lowerFence !== null && minimum !== null ? Math.max(minimum, lowerFence) : minimum;
  const boxHigh = upperFence !== null && maximum !== null ? Math.min(maximum, upperFence) : maximum;

  const summaryRows = [
    ["Numeric observations", validCount],
    ["Missing / non-numeric", missingCount],
    ["Minimum", minimum],
    ["Q1", q1],
    ["Median", median],
    ["Q3", q3],
    ["Maximum", maximum],
    ["IQR", iqr],
    ["Lower IQR fence", lowerFence],
    ["Upper IQR fence", upperFence],
  ].filter(([, value]) => value !== undefined && value !== null);

  return (
    <div className="space-y-4">
      <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
        <div className="border-b border-slate-100 px-4 py-3 sm:px-5">
          <h5 className="text-sm font-bold text-slate-900">3D {statistical ? "statistical" : "clinical value"} distribution</h5>
          <p className="mt-1 text-xs leading-5 text-slate-500">
            Each marker represents one source observation. Height represents the measured value on a signed-log scale; the perspective depth uses the supplied z-score for visual separation. Red markers are outside the 1.5 × IQR fences. IQR outliers are distribution signals and do not, by themselves, prove a data error.
          </p>
        </div>
        {hasDistribution ? (
          <div className="p-4 sm:p-5">
            <div className="overflow-x-auto">
              <svg viewBox="0 0 790 300" role="img" aria-label={`Three-dimensional clinical value distribution for ${columnName}`} className="h-auto min-w-[620px] w-full">
                <defs>
                  <linearGradient id="clinicalPlotFloor" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stopColor="#f8fafc" />
                    <stop offset="100%" stopColor="#eef2ff" />
                  </linearGradient>
                  <linearGradient id="clinicalNormalPoint" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stopColor="#a78bfa" />
                    <stop offset="100%" stopColor="#4f46e5" />
                  </linearGradient>
                </defs>

                <polygon
                  points={`${plotLeft},${floorFrontY} ${plotRight},${floorFrontY} ${plotRight + depthX},${floorFrontY + depthY} ${plotLeft + depthX},${floorFrontY + depthY}`}
                  fill="url(#clinicalPlotFloor)"
                  stroke="#cbd5e1"
                  strokeWidth="1.2"
                />

                {valueTicks.map((tick, index) => (
                  <g key={`value-tick-${index}`}>
                    <line x1={plotLeft} y1={tick.y} x2={plotRight} y2={tick.y} stroke="#dbe4f0" strokeDasharray="4 5" />
                    <line x1={plotLeft + depthX} y1={tick.y + depthY} x2={plotRight + depthX} y2={tick.y + depthY} stroke="#e8edf5" strokeDasharray="3 5" />
                    <text x="74" y={tick.y + 4} textAnchor="end" fontSize="10" fill="#64748b">{tick.label}</text>
                  </g>
                ))}

                {[0, 1, 2, 3, 4].map((tick) => {
                  const x = plotLeft + (plotWidth / 4) * tick;
                  return <line key={`row-grid-${tick}`} x1={x} y1={floorFrontY} x2={x + depthX} y2={floorFrontY + depthY} stroke="#dbe3ef" strokeDasharray="3 5" />;
                })}

                <line x1={plotLeft} y1={floorFrontY} x2={plotLeft} y2="48" stroke="#64748b" strokeWidth="1.6" />
                <line x1={plotLeft} y1={floorFrontY} x2={plotRight} y2={floorFrontY} stroke="#64748b" strokeWidth="1.6" />
                <line x1={plotLeft} y1={floorFrontY} x2={plotLeft + depthX} y2={floorFrontY + depthY} stroke="#64748b" strokeWidth="1.6" />
                <line x1={plotRight} y1={floorFrontY} x2={plotRight + depthX} y2={floorFrontY + depthY} stroke="#cbd5e1" />
                <line x1={plotLeft + depthX} y1={floorFrontY + depthY} x2={plotRight + depthX} y2={floorFrontY + depthY} stroke="#cbd5e1" />

                {pointsForPlot.map((point: any, index: number) => (
                  <g key={`${point.row_number}-${index}`}>
                    <line
                      x1={point.floorX + depthX * ((point.z_score + 4) / 8)}
                      y1={point.floorY}
                      x2={point.x}
                      y2={point.y}
                      stroke={point.isOutlier ? "#fda4af" : "#c4b5fd"}
                      strokeWidth="1.1"
                      opacity="0.75"
                    />
                    <circle
                      cx={point.x}
                      cy={point.y}
                      r={point.isOutlier ? 6 : 4.2}
                      fill={point.isOutlier ? "#e11d48" : "url(#clinicalNormalPoint)"}
                      stroke="#ffffff"
                      strokeWidth="1.4"
                    >
                      <title>{`Source row ${point.row_number} · ${columnName}: ${formatNumber(point.value)}${point.isOutlier ? " · IQR outlier" : ""}`}</title>
                    </circle>
                  </g>
                ))}

                <text x={plotLeft} y="25" fontSize="10" fill="#64748b">Measured values · signed-log display scale</text>
                <text x={plotRight} y="253" textAnchor="end" fontSize="10" fill="#64748b">Source row →</text>
                <text x={plotRight + depthX} y={floorFrontY + depthY - 9} textAnchor="end" fontSize="10" fill="#64748b">Z-score depth</text>
                <text x="35" y="55" fontSize="10" fill="#64748b" transform="rotate(-90 35 55)">Measured value</text>
                <text x={plotLeft} y="282" fontSize="10" fill="#64748b">Each point represents one observation in {columnName}</text>
              </svg>
            </div>

            <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-2 text-[11px] text-slate-600">
              <span className="inline-flex items-center gap-2"><i className="h-2.5 w-2.5 rounded-full bg-indigo-600" />Within IQR fences</span>
              <span className="inline-flex items-center gap-2"><i className="h-2.5 w-2.5 rounded-full bg-rose-600" />IQR outlier</span>
              <span className="inline-flex items-center gap-2"><i className="h-0.5 w-4 bg-violet-300" />Depth projection</span>
            </div>
            <div className="mt-3 grid gap-2 sm:grid-cols-3">
              <InfoTile label="Numeric observations" value={formatNumber(validCount)} />
              <InfoTile label="Statistical outliers" value={formatNumber(statisticalOutliers.length)} />
              <InfoTile label="IQR fences" value={lowerFence !== null && upperFence !== null ? `${formatNumber(lowerFence)} – ${formatNumber(upperFence)}` : "Not available"} />
            </div>
            <p className="mt-3 text-xs leading-5 text-slate-500">
              A signed-log display scale keeps extreme values visible without removing them. Red markers indicate observations outside the statistical IQR fences; this is a statistical signal, not proof that a record is incorrect.
            </p>
          </div>
        ) : (
          <p className="p-5 text-sm text-slate-500">Individual numeric observations were not included in this diagnosis response. Run diagnosis again to generate the distribution plot.</p>
        )}
      </section>

      <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
        <div className="border-b border-slate-100 px-4 py-3 sm:px-5">
          <h5 className="text-sm font-bold text-slate-900">Statistical box plot</h5>
          <p className="mt-1 text-xs text-slate-500">The box represents Q1–Q3, the centre line is the median, whiskers show the non-outlier range, and red points show observations outside the IQR fences.</p>
        </div>
        {hasBoxStats ? (
          <div className="p-4 sm:p-5">
            <div className="overflow-x-auto">
              <svg viewBox="0 0 740 190" role="img" aria-label={`Box plot for ${columnName}`} className="h-auto min-w-[560px] w-full">
                {[0, 1, 2, 3, 4].map((tick) => {
                  const x = 48 + (650 / 4) * tick;
                  const value = inverseScaleValue(boxScaleMin + (boxScaleRange / 4) * tick);
                  return (
                    <g key={`box-grid-${tick}`}>
                      <line x1={x} y1="28" x2={x} y2="132" stroke="#e2e8f0" strokeDasharray="4 5" />
                      <text x={x} y="151" textAnchor="middle" fontSize="10" fill="#64748b">{formatNumber(value)}</text>
                    </g>
                  );
                })}
                {boxLow !== null && boxHigh !== null && (
                  <>
                    <line x1={boxX(boxLow)} y1="80" x2={boxX(boxHigh)} y2="80" stroke="#475569" strokeWidth="2" />
                    <line x1={boxX(boxLow)} y1="62" x2={boxX(boxLow)} y2="98" stroke="#475569" strokeWidth="2" />
                    <line x1={boxX(boxHigh)} y1="62" x2={boxX(boxHigh)} y2="98" stroke="#475569" strokeWidth="2" />
                  </>
                )}
                <rect x={boxX(q1!)} y="48" width={Math.max(2, boxX(q3!) - boxX(q1!))} height="64" rx="8" fill="#dbeafe" stroke="#2563eb" strokeWidth="2" />
                <line x1={boxX(median!)} y1="48" x2={boxX(median!)} y2="112" stroke="#1d4ed8" strokeWidth="3" />
                {numericPoints.filter((point: any) =>
                  (lowerFence !== null && point.value < lowerFence) ||
                  (upperFence !== null && point.value > upperFence)
                ).map((point: any, index: number) => (
                  <circle key={`box-outlier-${point.row_number}-${index}`} cx={boxX(point.value)} cy={index % 2 === 0 ? 35 : 124} r="5" fill="#e11d48" stroke="white" strokeWidth="1.2">
                    <title>{`Source row ${point.row_number}: ${formatNumber(point.value)}`}</title>
                  </circle>
                ))}
                <text x="48" y="18" fontSize="10" fill="#64748b">Observed value scale</text>
                <text x="698" y="174" textAnchor="end" fontSize="10" fill="#64748b">{columnName}</text>
              </svg>
            </div>
            <div className="mt-2 flex flex-wrap gap-4 text-[11px] text-slate-600">
              <span className="inline-flex items-center gap-2"><i className="h-3 w-3 rounded border-2 border-blue-600 bg-blue-100" />Interquartile range (Q1–Q3)</span>
              <span className="inline-flex items-center gap-2"><i className="h-0.5 w-4 bg-slate-600" />Whiskers</span>
              <span className="inline-flex items-center gap-2"><i className="h-2.5 w-2.5 rounded-full bg-rose-600" />IQR outlier</span>
            </div>
            <div className="mt-3 grid gap-2 sm:grid-cols-4">
              <InfoTile label="Lower fence" value={lowerFence === null ? "—" : formatNumber(lowerFence)} />
              <InfoTile label="Q1 – Q3" value={`${formatNumber(q1)} – ${formatNumber(q3)}`} />
              <InfoTile label="Median" value={formatNumber(median)} />
              <InfoTile label="Upper fence" value={upperFence === null ? "—" : formatNumber(upperFence)} />
            </div>
          </div>
        ) : (
          <p className="p-5 text-sm text-slate-500">Quartile statistics were not returned, so a box plot cannot be drawn for this column.</p>
        )}
      </section>

      <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
        <div className="border-b border-slate-100 px-4 py-3 sm:px-5">
          <h5 className="text-sm font-bold text-slate-900">Statistical summary</h5>
          <p className="mt-1 text-xs text-slate-500">Descriptive statistics used to interpret the distribution.</p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[420px] text-left text-xs">
            <thead className="bg-slate-50 text-[10px] uppercase tracking-wider text-slate-500">
              <tr><th className="px-4 py-2.5 font-bold">Statistic</th><th className="px-4 py-2.5 text-right font-bold">Value</th></tr>
            </thead>
            <tbody>
              {summaryRows.map(([label, value]) => (
                <tr key={String(label)} className="border-t border-slate-100">
                  <td className="px-4 py-2 font-medium text-slate-600">{String(label)}</td>
                  <td className="px-4 py-2 text-right font-semibold tabular-nums text-slate-900">{formatNumber(value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function ImplausibleValuesDetails({ item }: { item: TaxonomyDiagnosis }) {
  const evidenceItems = item.evidence ?? [];
  const isStatistical = item.taxonomy.toLowerCase().includes("statistical");

  return (
    <div className="border-t border-rose-100 bg-slate-50/70 px-4 py-5 sm:px-6 sm:py-6">
      <div className="space-y-5">
        {evidenceItems.length ? evidenceItems.map((evidence: any, index: number) => {
          const records = getFullRecordExamples(evidence);
          const metadataKeys = new Set(["__source_row", "source_row", "row_index", "dataset_row_number", "affected_columns", "highlighted_columns", "columns_to_highlight", "detected_column", "detected_value", "full_record"]);
          const columns = Array.from(new Set(records.flatMap((record) => Object.keys(record)))).filter((key) => !metadataKeys.has(key));
          const highlightedColumns = new Set<string>([
            ...(Array.isArray(evidence.affected_columns) ? evidence.affected_columns : []),
            ...(Array.isArray(evidence.highlighted_columns) ? evidence.highlighted_columns : []),
            ...(Array.isArray(evidence.columns_to_highlight) ? evidence.columns_to_highlight : []),
            ...(typeof evidence.column_name === "string" ? [evidence.column_name] : []),
            ...(typeof evidence.affected_column === "string" ? [evidence.affected_column] : []),
          ]);
          const stats = evidence.numeric_analysis ?? evidence.statistics ?? evidence.column_statistics;

          return (
            <article key={index} className="space-y-4">
              {isObject(stats) && (
                <ImplausibleDistributionPanel
                  stats={stats}
                  columnName={String(stats.column ?? columnNameFromEvidence(evidence) ?? "selected column")}
                  statistical={isStatistical}
                />
              )}
              <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3">
                  <div>
                    <h4 className="text-sm font-bold text-slate-900">Affected records</h4>
                    <p className="mt-1 text-xs text-slate-500">{isStatistical ? "Original patient and encounter data for observations flagged by the statistical anomaly detector." : "Original patient and encounter data for values flagged by the clinical plausibility check."}</p>
                  </div>
                  <span className="rounded-full border border-rose-200 bg-rose-50 px-3 py-1 text-[11px] font-bold text-rose-700">{formatNumber(evidence.count ?? records.length)} flagged</span>
                </div>
                <div className="p-3 sm:p-4">
                  {records.length > 0 ? (
                    <AffectedRecordsTable records={records} columns={columns} highlightedColumns={highlightedColumns} rowIndices={Array.isArray(evidence.row_indices) ? evidence.row_indices : []} taxonomy={item.taxonomy} evidenceIndex={index} />
                  ) : (
                    <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 px-4 py-6 text-center text-xs leading-5 text-slate-500">Row-level records were not included in this diagnosis response.</div>
                  )}
                </div>
              </section>
            </article>
          );
        }) : (
          <div className="rounded-xl border border-slate-200 bg-white p-6 text-center text-sm text-slate-500">No affected-record details were returned.</div>
        )}
      </div>
    </div>
  );
}

function columnNameFromEvidence(evidence: any): string | null {
  return typeof evidence.column_name === "string"
    ? evidence.column_name
    : typeof evidence.affected_column === "string"
      ? evidence.affected_column
      : null;
}

function GeneralTaxonomyDetails({ item, visual }: { item: TaxonomyDiagnosis; visual: TaxonomyVisual }) {
  const temporalEvidenceDescription = item.taxonomy.toLowerCase().includes("temporal")
    ? item.evidence?.find((entry: any) => typeof entry.description === "string" && entry.description.trim())?.description
    : undefined;

  return (
    <div className="relative border-t border-slate-100 bg-gradient-to-b from-slate-50/80 via-white to-white px-4 py-5 sm:px-6 sm:py-6">
      <div className={`pointer-events-none absolute -right-12 -top-16 h-44 w-44 rounded-full bg-gradient-to-br ${visual.gradient} opacity-[0.07] blur-3xl`} />
      <div className={`relative mb-5 overflow-hidden rounded-2xl bg-gradient-to-r ${visual.gradient} p-[1px] shadow-lg`}>
        <div className="rounded-[15px] bg-white/95 p-4 sm:p-5">
          <div className="grid gap-4 sm:grid-cols-[0.7fr_1.3fr]">
            <div className="flex items-center gap-3">
              <div className={`flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br ${visual.gradient} text-white shadow-md`}><AlertCircle size={19} /></div>
              <div><p className="text-[10px] font-bold uppercase tracking-[0.13em] text-slate-400">Detected issues</p><p className="mt-0.5 text-2xl font-extrabold tracking-tight text-slate-950 tabular-nums">{formatNumber(item.issue_count)}</p></div>
            </div>
            <div className="flex items-center gap-3 border-t border-slate-100 pt-4 sm:border-l sm:border-t-0 sm:pl-5 sm:pt-0">
              <div className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${visual.soft} ${visual.accent}`}><Wrench size={19} /></div>
              <div className="min-w-0"><p className="text-[10px] font-bold uppercase tracking-[0.13em] text-slate-400">Recommended repair method</p><p className="mt-1 text-sm font-bold leading-5 text-slate-900">{item.recommended_method || "Not determined"}</p></div>
            </div>
          </div>
        </div>
      </div>

      {!item.taxonomy.toLowerCase().includes("duplicate") && (
        <section className={`relative mb-5 overflow-hidden rounded-2xl border ${visual.border} ${visual.soft} p-4 sm:p-5`}>
          <div className="flex items-start gap-3"><div className={`mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-white ${visual.accent} shadow-sm`}><Info size={17} /></div><div className="min-w-0"><h4 className={`text-sm font-bold ${visual.accent}`}>Why this was identified as an issue</h4><p className="mt-1.5 whitespace-pre-wrap text-sm leading-6 text-slate-700">{temporalEvidenceDescription || item.reasoning || "The diagnosis response did not include a specific explanation."}</p></div></div>
        </section>
      )}

      <section className="relative">
        <div className="mb-3 flex items-center gap-2"><div className={`flex h-8 w-8 items-center justify-center rounded-lg ${visual.iconBg} ${visual.accent}`}><FileSearch size={16} /></div><div><h4 className="text-sm font-bold text-slate-900">Detection criteria and evidence</h4><p className="text-xs text-slate-500">Evidence returned by the diagnosis engine.</p></div></div>
        {item.evidence?.length ? (
          <div className="space-y-4">
            {item.evidence.map((evidence: any, index: number) => {
              const records = getFullRecordExamples(evidence);
              const metadataKeys = new Set(["__source_row", "source_row", "row_index", "dataset_row_number", "affected_columns", "highlighted_columns", "columns_to_highlight", "detected_column", "detected_value", "full_record"]);
              const keys = Array.from(new Set(records.flatMap((record) => Object.keys(record)))).filter((key) => !metadataKeys.has(key));
              const highlightedColumns = new Set<string>([
                ...(Array.isArray(evidence.affected_columns) ? evidence.affected_columns : []),
                ...(Array.isArray(evidence.highlighted_columns) ? evidence.highlighted_columns : []),
                ...(Array.isArray(evidence.columns_to_highlight) ? evidence.columns_to_highlight : []),
                ...(typeof evidence.column_name === "string" ? [evidence.column_name] : []),
                ...(typeof evidence.affected_column === "string" ? [evidence.affected_column] : []),
              ]);
              const criteria = evidence.detection_criteria ?? evidence.criteria;
              const numericAnalysis = evidence.numeric_analysis ?? evidence.statistics;
              return (
                <div key={index} className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 bg-slate-50/80 px-4 py-3"><div className="flex items-center gap-2"><span className={`h-2 w-2 rounded-full bg-gradient-to-r ${visual.gradient}`} /><span className="text-xs font-bold text-slate-800">Supporting evidence {item.evidence.length > 1 ? `#${index + 1}` : ""}</span></div>{evidence.count !== undefined && <span className={`rounded-full border ${visual.border} ${visual.soft} px-3 py-1 text-[10px] font-bold ${visual.accent}`}>{formatNumber(evidence.count)} affected</span>}</div>
                  <div className="space-y-3 p-4">
                    {evidence.description && (
                      <p className="rounded-xl border border-slate-100 bg-slate-50 px-4 py-3 text-sm leading-6 text-slate-700">
                        {item.taxonomy.toLowerCase().includes("duplicate")
                          ? "This encounter ID appears more than once. Review the records below to confirm whether they are duplicates."
                          : String(evidence.description)}
                      </p>
                    )}
                    {criteria && <div className={`rounded-xl border ${visual.border} ${visual.soft} px-4 py-3`}><p className={`mb-1 text-[10px] font-bold uppercase tracking-wider ${visual.accent}`}>Detection criteria</p><p className="whitespace-pre-wrap text-xs leading-5 text-slate-700">{typeof criteria === "string" ? criteria : JSON.stringify(criteria, null, 2)}</p></div>}
                    {evidence.detected_value !== undefined && <p className="text-xs text-slate-700"><strong>Detected value:</strong> {String(evidence.detected_value)}</p>}
                    {evidence.statistical_interpretation && <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs leading-5 text-amber-900"><strong>Statistical interpretation:</strong> {String(evidence.statistical_interpretation)}</div>}
                    {isObject(numericAnalysis) && <div className="overflow-x-auto rounded-xl border border-slate-200"><table className="min-w-full text-xs"><tbody>{Object.entries(numericAnalysis).filter(([, value]) => value === null || ["string", "number", "boolean"].includes(typeof value)).map(([key, value]) => <tr key={key} className="border-t border-slate-100 first:border-t-0"><td className="whitespace-nowrap bg-slate-50 px-3 py-2 font-semibold text-slate-600">{formatLabel(key)}</td><td className="px-3 py-2 text-right font-semibold tabular-nums text-slate-800">{formatNumber(value)}</td></tr>)}</tbody></table></div>}
                    {records.length > 0 ? <AffectedRecordsTable records={records} columns={keys} highlightedColumns={highlightedColumns} rowIndices={Array.isArray(evidence.row_indices) ? evidence.row_indices : []} taxonomy={item.taxonomy} evidenceIndex={index} /> : <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs leading-5 text-amber-900">Complete source records were not returned for this finding. The table will appear once the backend supplies the original affected rows.</div>}
                    {Array.isArray(evidence.row_indices) && evidence.row_indices.length > 0 && <p className="text-xs text-slate-500"><strong>Row references:</strong> {evidence.row_indices.map(String).join(", ")}</p>}
                    {!records.length && Array.isArray(evidence.examples) && evidence.examples.length > 0 && <div className="text-xs text-slate-600"><strong>Returned examples:</strong> {evidence.examples.map((value: unknown) => typeof value === "string" ? value : JSON.stringify(value)).join(" · ")}</div>}
                  </div>
                </div>
              );
            })}
          </div>
        ) : <p className="rounded-xl border border-slate-200 bg-white p-4 text-sm text-slate-500">No structured evidence was returned.</p>}
      </section>
    </div>
  );
}

function UnitInconsistencyDetails({ profile }: { profile: Record<string, unknown> }) {
  const pairAnalysis = profile.unit_pair_analysis as {
    unit_frequency?: Array<{ unit: string; record_count: number; percentage: number }>;
    value_statistics?: Array<{
      measurement_type: string;
      unit: string;
      record_count: number;
      numeric_count: number;
      missing_or_non_numeric_count: number;
      minimum: number | null;
      maximum: number | null;
      mean: number | null;
      median: number | null;
    }>;
  } | undefined;
  return (
    <div className="relative overflow-hidden border-t border-slate-100 bg-gradient-to-b from-teal-50/50 via-white to-white px-4 py-5 sm:px-6 sm:py-6">
      <div className="pointer-events-none absolute -right-12 -top-16 h-48 w-48 rounded-full bg-gradient-to-br from-teal-400 to-cyan-400 opacity-[0.10] blur-3xl" />
      {pairAnalysis && (
        <>
          <section className="relative mt-5 overflow-hidden rounded-2xl border border-teal-100 bg-white p-4 shadow-sm sm:p-5">
            <div className="mb-4">
              <h4 className="text-sm font-bold text-slate-900">Paired Measurement Value Statistics</h4>
              <p className="mt-1 text-xs text-slate-500">Statistics are grouped by measurement type and unit so different clinical measurements are not combined.</p>
            </div>
            {pairAnalysis.value_statistics?.length ? (
              <div className="overflow-x-auto">
                <table className="min-w-full text-xs">
                  <thead className="bg-slate-50 text-left text-slate-600">
                    <tr>{["Measurement type", "Unit", "Records", "Numeric", "Missing / non-numeric", "Min", "Max", "Mean", "Median"].map((heading) => <th key={heading} className="whitespace-nowrap px-3 py-2 font-semibold">{heading}</th>)}</tr>
                  </thead>
                  <tbody>
                    {pairAnalysis.value_statistics.map((row, index) => (
                      <tr key={`${row.measurement_type}-${row.unit}-${index}`} className="border-t border-slate-100">
                        <td className="whitespace-nowrap px-3 py-2 font-semibold text-slate-800">{row.measurement_type}</td>
                        <td className="whitespace-nowrap px-3 py-2">{row.unit}</td>
                        <td className="px-3 py-2 tabular-nums">{formatNumber(row.record_count)}</td>
                        <td className="px-3 py-2 tabular-nums">{formatNumber(row.numeric_count)}</td>
                        <td className="px-3 py-2 tabular-nums">{formatNumber(row.missing_or_non_numeric_count)}</td>
                        {[row.minimum, row.maximum, row.mean, row.median].map((value, valueIndex) => <td key={valueIndex} className="px-3 py-2 tabular-nums">{value === null || value === undefined ? "—" : formatNumber(value)}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : <p className="text-xs text-slate-500">No grouped measurement-value statistics were returned.</p>}
          </section>
        </>
      )}
    </div>
  );
}

function AffectedRecordsTable({
  records,
  columns,
  highlightedColumns,
  rowIndices,
  taxonomy,
  evidenceIndex,
}: {
  records: Record<string, unknown>[];
  columns: string[];
  highlightedColumns: Set<string>;
  rowIndices: Array<string | number>;
  taxonomy: string;
  evidenceIndex: number;
}) {
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(0);
  const pageSize = 5;
  const filteredRecords = useMemo(() => {
    const query = search.trim().toLowerCase();
    if (!query) return records;
    return records.filter((record) =>
      Object.values(record).some((value) =>
        String(value ?? "").toLowerCase().includes(query)
      )
    );
  }, [records, search]);
  const pageCount = Math.max(1, Math.ceil(filteredRecords.length / pageSize));
  const visibleRecords = filteredRecords.slice(page * pageSize, (page + 1) * pageSize);

  useEffect(() => {
    setPage(0);
  }, [search]);

  const exportCsv = () => {
    const escapeCsv = (value: unknown) => {
      const textValue = value === null || value === undefined
        ? ""
        : typeof value === "object" ? JSON.stringify(value) : String(value);
      return `"${textValue.replace(/"/g, '""')}"`;
    };
    const csv = [
      columns.map(escapeCsv).join(","),
      ...filteredRecords.map((record) => columns.map((column) => escapeCsv(record[column])).join(",")),
    ].join("\r\n");
    const blob = new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `affected_${taxonomy.toLowerCase().replace(/[^a-z0-9]+/g, "_")}_evidence_${evidenceIndex + 1}.csv`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="mt-4 rounded-xl border border-slate-200 bg-white">
      <div className="flex flex-col gap-3 border-b border-slate-200 p-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h5 className="text-sm font-bold text-slate-900">Affected Records</h5>
          <p className="mt-1 text-xs text-slate-500">{filteredRecords.length} of {records.length} records · affected cells highlighted in red</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <input
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Search records..."
            aria-label="Search affected records"
            className="min-w-0 rounded-lg border border-slate-300 px-3 py-2 text-xs outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100 sm:w-56"
          />
          <button type="button" onClick={exportCsv} className="inline-flex items-center gap-2 rounded-lg border border-slate-300 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50">
            <Table2 size={14} /> Export CSV
          </button>
        </div>
      </div>
      <div className="max-h-[560px] overflow-auto rounded-b-xl">
        <table className="w-max min-w-full border-collapse text-left text-sm">
          <thead className="sticky top-0 z-10 bg-slate-100">
            <tr>
              <th className="whitespace-nowrap border-b border-slate-200 px-3 py-3 font-bold text-slate-600">Source row</th>
              {columns.map((column) => (
                <th key={column} className={`sticky top-0 z-10 min-w-[150px] whitespace-nowrap border-b border-slate-200 px-4 py-3 text-xs font-bold ${highlightedColumns.has(column) ? "bg-red-100 text-red-800" : "bg-slate-100 text-slate-600"}`}>
                  {column}
                  {highlightedColumns.has(column) && <span className="ml-1 text-[9px] font-bold uppercase">Affected</span>}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {visibleRecords.map((record, index) => {
              const absoluteIndex = page * pageSize + index;
              const rowReference = rowIndices[absoluteIndex] ?? record.__source_row ?? record.__row_index ?? record.row_index ?? record.row_number ?? "—";
              return (
                <tr key={`${String(rowReference)}-${absoluteIndex}`} className="border-b border-slate-100 last:border-0 hover:bg-slate-50">
                  <td className="whitespace-nowrap bg-slate-50 px-3 py-3 font-mono text-slate-500">{String(rowReference)}</td>
                  {columns.map((column) => {
                    const affected = highlightedColumns.has(column);
                    const value = record[column];
                    return (
                      <td key={column} className={`min-w-[150px] max-w-[280px] whitespace-nowrap border-b border-slate-100 px-4 py-3 align-middle ${affected ? "border-x border-red-200 bg-red-50 font-semibold text-red-800" : "text-slate-700"}`}>
                        {value === null || value === undefined || value === "" ? <span className="italic text-slate-400">NULL</span> : typeof value === "object" ? JSON.stringify(value) : String(value)}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
            {visibleRecords.length === 0 && <tr><td colSpan={columns.length + 1} className="px-4 py-8 text-center text-slate-500">No records match your search.</td></tr>}
          </tbody>
        </table>
      </div>
      <div className="flex flex-col gap-2 border-t border-slate-200 px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
        <p className="text-xs text-slate-500">Showing {filteredRecords.length ? page * pageSize + 1 : 0}–{Math.min((page + 1) * pageSize, filteredRecords.length)} of {filteredRecords.length}</p>
        <div className="flex items-center gap-2">
          <button type="button" disabled={page === 0} onClick={() => setPage((current) => Math.max(0, current - 1))} className="rounded-md border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 disabled:cursor-not-allowed disabled:opacity-40">Previous</button>
          <span className="text-xs tabular-nums text-slate-500">Page {page + 1} / {pageCount}</span>
          <button type="button" disabled={page + 1 >= pageCount} onClick={() => setPage((current) => Math.min(pageCount - 1, current + 1))} className="rounded-md border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 disabled:cursor-not-allowed disabled:opacity-40">Next</button>
        </div>
      </div>
    </div>
  );
}


function isCategoricalColumn(dataType: string): boolean {
  const type = String(dataType ?? '').toLowerCase();
  return ['str', 'string', 'object', 'category', 'categorical', 'bool', 'boolean'].some((token) =>
    type === token || type.includes(token)
  );
}

type CategoryCount = { label: string; count: number };

function firstProfileValue(profile: Record<string, unknown>, keys: string[]): unknown {
  for (const key of keys) {
    const value = profile[key];
    if (value !== undefined && value !== null) return value;
  }
  return undefined;
}

function getCategoryCounts(profile: Record<string, unknown>): CategoryCount[] {
  const raw = firstProfileValue(profile, [
    'value_counts', 'top_values', 'category_counts', 'value_distribution',
    'categorical_distribution', 'frequencies', 'top_categories',
  ]);
  if (Array.isArray(raw)) {
    return raw.map((entry: any) => {
      if (isObject(entry)) {
        const label = entry.value ?? entry.label ?? entry.category ?? entry.name ?? 'Unknown';
        const count = Number(entry.count ?? entry.frequency ?? entry.n ?? entry.records ?? 0);
        return { label: String(label), count };
      }
      return { label: String(entry), count: 0 };
    }).filter((item) => Number.isFinite(item.count) && item.count >= 0);
  }
  if (isObject(raw)) {
    return Object.entries(raw).map(([label, count]) => ({ label, count: Number(count) }))
      .filter((item) => Number.isFinite(item.count) && item.count >= 0);
  }
  return [];
}


type TemporalPoint = {
  row_number: number;
  dates: { admission?: string | null; discharge?: string | null; follow_up?: string | null };
  is_violation?: boolean;
  violation_reasons?: string[];
};

function TemporalOverview({ analysis, totalRows }: { analysis: Record<string, any>; totalRows: number }) {
  const points: TemporalPoint[] = Array.isArray(analysis.points) ? analysis.points : [];
  const dateColumns = isObject(analysis.date_columns) ? analysis.date_columns : {};
  const series = [
    { key: "admission", label: "Admission", color: "#7c3aed", depth: 0 },
    { key: "discharge", label: "Discharge", color: "#0ea5e9", depth: 1 },
    { key: "follow_up", label: "Follow-up", color: "#e879a8", depth: 2 },
  ].filter((item) => Boolean(dateColumns[item.key]));

  const dated = points.flatMap((point) =>
    series.map((item) => {
      const raw = point.dates?.[item.key as keyof typeof point.dates];
      const timestamp = raw ? Date.parse(raw) : NaN;
      return Number.isFinite(timestamp) ? { timestamp, row: point.row_number, series: item.key, depth: item.depth } : null;
    }).filter(Boolean) as { timestamp: number; row: number; series: string; depth: number }[]
  );
  const minTime = Math.min(...dated.map((item) => item.timestamp));
  const maxTime = Math.max(...dated.map((item) => item.timestamp));
  const timeRange = Math.max(1, maxTime - minTime);
  const maxRow = Math.max(1, ...points.map((point) => point.row_number));
  const xFor = (row: number, depth: number) => 72 + ((row - 1) / Math.max(1, maxRow - 1)) * 620 + depth * 12;
  const yFor = (timestamp: number, depth: number) => 218 - ((timestamp - minTime) / timeRange) * 150 - depth * 13;
  const formatDate = (timestamp: number) => new Date(timestamp).toLocaleDateString(undefined, { day: "2-digit", month: "short", year: "2-digit" });
  const violationCount = Number(analysis.violation_count ?? 0);
  const comparable = Number(analysis.comparable_records ?? totalRows);
  const validCount = Math.max(0, comparable - violationCount);
  const violationRate = Number(analysis.violation_percentage ?? (comparable ? violationCount * 100 / comparable : 0));
  const dateTicks = dated.length ? [0, 0.5, 1].map((ratio) => minTime + ratio * timeRange) : [];

  return (
    <section className="relative isolate overflow-hidden rounded-[28px] border border-amber-100 bg-gradient-to-br from-white via-white to-orange-50/70 p-4 shadow-[0_18px_45px_rgba(180,83,9,0.10)] sm:p-6">
      <div aria-hidden="true" className="pointer-events-none absolute -right-16 -top-24 -z-10 h-72 w-72 rounded-full bg-amber-300/20 blur-3xl" />
      <div className="mb-6 flex items-center gap-3">
        <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-amber-500 to-rose-500 text-white shadow-[0_8px_0_rgba(180,83,9,0.15),0_13px_22px_rgba(180,83,9,0.18)]">
          <CalendarClock size={19} />
        </div>
        <div>
          <h2 className="text-base font-extrabold tracking-tight text-slate-900">Temporal Inconsistency Overview</h2>
          <p className="text-xs text-slate-500">Chronological relationships between admission, discharge and follow-up dates.</p>
        </div>
      </div>

      <div className="grid gap-5 xl:grid-cols-[1.65fr_1fr]">
        <div className="rounded-2xl border border-amber-100 bg-white/95 p-4 shadow-[0_7px_0_rgba(180,83,9,0.045),0_15px_30px_rgba(180,83,9,0.07)] sm:p-5">
          <h3 className="mb-1 text-sm font-extrabold text-slate-800">3D Date Timeline</h3>
          <p className="mb-3 text-xs leading-5 text-slate-500">Each line follows a date field across source records. The raised depth separates the date series; red markers indicate records with a chronology conflict.</p>
          {dated.length ? (
            <div className="overflow-x-auto">
              <svg viewBox="0 0 790 290" role="img" aria-label="Three-dimensional timeline of admission, discharge and follow-up dates" className="h-auto min-w-[620px] w-full">
                <defs>
                  <linearGradient id="temporalFloor" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stopColor="#fff7ed" />
                    <stop offset="100%" stopColor="#ffedd5" />
                  </linearGradient>
                </defs>
                <polygon points="72,218 692,218 716,192 96,192" fill="url(#temporalFloor)" stroke="#fed7aa" />
                {dateTicks.map((tick, index) => {
                  const y = yFor(tick, 0);
                  return <g key={index}>
                    <line x1="72" y1={y} x2="692" y2={y} stroke="#e2e8f0" strokeDasharray="4 5" />
                    <text x="64" y={y + 4} textAnchor="end" fontSize="10" fill="#64748b">{formatDate(tick)}</text>
                  </g>;
                })}
                {[0, 1, 2, 3, 4].map((tick) => {
                  const x = 72 + (620 / 4) * tick;
                  return <line key={tick} x1={x} y1="218" x2={x + 24} y2="192" stroke="#e2e8f0" strokeDasharray="3 5" />;
                })}
                <line x1="72" y1="218" x2="72" y2="48" stroke="#64748b" strokeWidth="1.5" />
                <line x1="72" y1="218" x2="692" y2="218" stroke="#64748b" strokeWidth="1.5" />
                <line x1="72" y1="218" x2="96" y2="192" stroke="#64748b" strokeWidth="1.5" />
                {series.map((item) => {
                  const coords = points.map((point) => {
                    const raw = point.dates?.[item.key as keyof typeof point.dates];
                    const timestamp = raw ? Date.parse(raw) : NaN;
                    return Number.isFinite(timestamp) ? { x: xFor(point.row_number, item.depth), y: yFor(timestamp, item.depth), point } : null;
                  }).filter(Boolean) as { x: number; y: number; point: TemporalPoint }[];
                  return <g key={item.key}>
                    <polyline points={coords.map((p) => `${p.x},${p.y}`).join(" ")} fill="none" stroke={item.color} strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" opacity="0.9" />
                    {coords.map((coord, index) => <g key={`${item.key}-${coord.point.row_number}-${index}`}>
                      <line x1={coord.x - item.depth * 12} y1={coord.y + item.depth * 13} x2={coord.x} y2={coord.y} stroke={item.color} opacity="0.2" />
                      <circle cx={coord.x} cy={coord.y} r={coord.point.is_violation ? 5.5 : 3.5} fill={coord.point.is_violation ? "#e11d48" : item.color} stroke="white" strokeWidth="1.2">
                        <title>{`${item.label} · row ${coord.point.row_number} · ${coord.point.dates[item.key as keyof typeof coord.point.dates] ?? ""}${coord.point.is_violation ? " · chronology conflict" : ""}`}</title>
                      </circle>
                    </g>)}
                  </g>;
                })}
                <text x="72" y="25" fontSize="10" fill="#64748b">Date</text>
                <text x="692" y="248" textAnchor="end" fontSize="10" fill="#64748b">Source row →</text>
                <text x="716" y="184" textAnchor="end" fontSize="10" fill="#64748b">Date field depth</text>
              </svg>
            </div>
          ) : <p className="py-10 text-center text-sm text-slate-500">No usable date values are available for the timeline.</p>}
          <div className="mt-3 flex flex-wrap gap-x-5 gap-y-2 text-[11px] text-slate-600">
            {series.map((item) => <span key={item.key} className="inline-flex items-center gap-2"><i className="h-2.5 w-2.5 rounded-full" style={{ background: item.color }} />{item.label} date</span>)}
            <span className="inline-flex items-center gap-2"><i className="h-2.5 w-2.5 rounded-full bg-rose-600" />Chronology conflict</span>
          </div>
        </div>

        <div className="rounded-2xl border border-amber-100 bg-white/95 p-4 shadow-[0_7px_0_rgba(180,83,9,0.045),0_15px_30px_rgba(180,83,9,0.07)] sm:p-5">
          <h3 className="mb-4 text-sm font-extrabold text-slate-800">Temporal Summary</h3>
          <div className="grid grid-cols-2 gap-3">
            {[
              { label: "Records analysed", value: formatNumber(totalRows), tone: "text-slate-900", bg: "from-slate-50 to-slate-100", edge: "border-slate-200" },
              { label: "Chronology conflicts", value: formatNumber(violationCount), tone: "text-rose-700", bg: "from-rose-50 to-pink-100/80", edge: "border-rose-100" },
              { label: "Consistent records*", value: formatNumber(validCount), tone: "text-emerald-700", bg: "from-emerald-50 to-teal-100/70", edge: "border-emerald-100" },
              { label: "Conflict percentage", value: `${formatNumber(violationRate)}%`, tone: "text-amber-700", bg: "from-amber-50 to-orange-100/70", edge: "border-amber-100" },
            ].map((metric) => <div key={metric.label} className={`min-h-[92px] rounded-xl border ${metric.edge} bg-gradient-to-br ${metric.bg} p-3 shadow-[0_3px_0_rgba(180,83,9,0.05),0_7px_13px_rgba(180,83,9,0.06)] transition-all duration-300 hover:-translate-y-1`}>
              <p className="text-[10px] font-bold uppercase tracking-wide text-slate-500">{metric.label}</p>
              <p className={`mt-2 break-words text-lg font-extrabold ${metric.tone}`}>{metric.value}</p>
            </div>)}
          </div>
          <p className="mt-4 text-[10px] leading-4 text-slate-500">*Based on records comparable for the detected date relationships. A record may be counted once even if it has multiple chronology conflicts.</p>
          {Array.isArray(analysis.pair_summary) && analysis.pair_summary.length > 0 && <div className="mt-4 space-y-2 border-t border-amber-100 pt-4">
            <h4 className="text-xs font-bold text-slate-700">Date relationship checks</h4>
            {analysis.pair_summary.map((pair: any, index: number) => <div key={index} className="flex items-center justify-between gap-3 text-xs">
              <span className="min-w-0 truncate text-slate-600">{pair.earlier_column} → {pair.later_column}</span>
              <strong className="shrink-0 tabular-nums text-rose-700">{formatNumber(pair.violation_count)} conflicts</strong>
            </div>)}
          </div>}
        </div>
      </div>
    </section>
  );
}

function CategoricalOverview({ profile, totalRows }: { profile: Record<string, unknown>; totalRows: number }) {
  const isMissingCategory = (label: string) =>
    /^(<missing>|<null>|null|none|nan|n\/a|na|missing|unknown)$/i.test(label.trim());

  // Missing markers are represented by the completeness visual, not as a category.
  const categories = getCategoryCounts(profile)
    .filter((item) => !isMissingCategory(item.label))
    .sort((a, b) => b.count - a.count)
    .slice(0, 10);

  const total = Number(firstProfileValue(profile, ['total_count', 'count', 'total_records', 'total_rows']) ?? totalRows);
  const missingRaw = firstProfileValue(profile, ['missing_count', 'null_count', 'missing_values', 'null_values', 'n_missing']);
  const missing = Number(missingRaw ?? 0);
  const validRaw = firstProfileValue(profile, ['non_missing_count', 'valid_count', 'non_null_count', 'non_missing_records']);
  const valid = Number(validRaw ?? Math.max(0, total - missing));
  const missingRate = total > 0 ? (missing / total) * 100 : 0;
  const mostFrequent = categories[0];
  const maxCount = Math.max(1, ...categories.map((item) => item.count));
  const hasDistribution = categories.length > 0;
  const hasMissingMetric = missingRaw !== undefined;
  const validRate = total > 0 ? Math.max(0, Math.min(100, (valid / total) * 100)) : 0;

  return (
    <section className="relative isolate overflow-hidden rounded-[28px] border border-violet-100 bg-gradient-to-br from-white via-white to-indigo-50/80 p-4 shadow-[0_18px_45px_rgba(76,29,149,0.10)] sm:p-6">
      <div aria-hidden="true" className="pointer-events-none absolute -right-16 -top-24 -z-10 h-72 w-72 rounded-full bg-violet-300/20 blur-3xl" />
      <div aria-hidden="true" className="pointer-events-none absolute -bottom-24 left-1/3 -z-10 h-64 w-64 rounded-full bg-fuchsia-200/20 blur-3xl" />

      <div className="mb-6 flex items-center gap-3">
        <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-violet-600 to-fuchsia-500 text-white shadow-[0_8px_0_rgba(109,40,217,0.16),0_13px_22px_rgba(109,40,217,0.22)]">
          <Tag size={19} />
        </div>
        <div>
          <h2 className="text-base font-extrabold tracking-tight text-slate-900">Categorical Column Overview</h2>
          <p className="text-xs text-slate-500">Category frequency and data completeness.</p>
        </div>
      </div>

      <div className="grid gap-5 xl:grid-cols-3">
        {/* Category bars: layered faces create depth without implying another data dimension. */}
        <div className="group/panel rounded-2xl border border-violet-100/90 bg-white/95 p-4 shadow-[0_7px_0_rgba(124,58,237,0.045),0_15px_30px_rgba(91,33,182,0.07)] transition-all duration-300 hover:-translate-y-1 hover:shadow-[0_10px_0_rgba(124,58,237,0.05),0_22px_34px_rgba(91,33,182,0.13)] sm:p-5">
          <h3 className="mb-5 text-sm font-extrabold text-slate-800">Top 10 Categories</h3>
          {hasDistribution ? (
            <div className="space-y-4 pt-1">
              {categories.map((item) => {
                const width = `${(item.count / maxCount) * 100}%`;
                return (
                  <div key={item.label} className="grid grid-cols-[minmax(72px,1fr)_minmax(80px,2fr)_2rem] items-center gap-2.5 text-xs">
                    <span className="truncate text-right font-medium text-slate-600" title={item.label}>{item.label}</span>
                    <div className="relative h-4 rounded-full bg-slate-100 shadow-[inset_0_2px_4px_rgba(15,23,42,0.10)]">
                      <div
                        className="absolute inset-x-0 top-1 h-3 rounded-full bg-violet-950/10 blur-[2px] transition-all duration-500"
                        style={{ width, transform: "translateY(3px)" }}
                      />
                      <div
                        className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-violet-700 via-violet-500 to-fuchsia-400 shadow-[0_3px_0_rgba(91,33,182,0.22),0_5px_10px_rgba(124,58,237,0.25)] transition-all duration-500 group-hover/panel:brightness-105"
                        style={{ width }}
                        title={`${item.label}: ${item.count}`}
                      >
                        <span className="absolute inset-x-1 top-[1px] h-[3px] rounded-full bg-white/40" />
                      </div>
                    </div>
                    <span className="text-right font-bold tabular-nums text-slate-700">{formatNumber(item.count)}</span>
                  </div>
                );
              })}
            </div>
          ) : <p className="py-8 text-center text-xs text-slate-500">Category frequency data is not available.</p>}
        </div>

        {/* Layered donut: the offset lower ring gives a restrained 3D/extruded appearance. */}
        <div className="group/panel rounded-2xl border border-violet-100/90 bg-white/95 p-4 shadow-[0_7px_0_rgba(124,58,237,0.045),0_15px_30px_rgba(91,33,182,0.07)] transition-all duration-300 hover:-translate-y-1 hover:shadow-[0_10px_0_rgba(124,58,237,0.05),0_22px_34px_rgba(91,33,182,0.13)] sm:p-5">
          <h3 className="mb-3 text-sm font-extrabold text-slate-800">Valid vs Missing Values</h3>
          {total > 0 ? (
            <div className="flex min-h-[205px] flex-col items-center justify-center gap-5 sm:flex-row">
              <div className="relative h-40 w-40 shrink-0 [perspective:700px]">
                <div aria-hidden="true" className="absolute inset-x-4 bottom-0 h-7 rounded-[50%] bg-violet-950/15 blur-md" />
                <div
                  aria-hidden="true"
                  className="absolute inset-0 rounded-full"
                  style={{
                    background: `conic-gradient(#6d28d9 0 ${validRate}%, #e87993 ${validRate}% 100%)`,
                    transform: "translateY(7px) rotateX(12deg)",
                    boxShadow: "inset 0 -9px 0 rgba(76,29,149,0.28), 0 8px 0 rgba(109,40,217,0.12)",
                  }}
                />
                <div
                  className="absolute inset-0 rounded-full transition-transform duration-300 group-hover/panel:-translate-y-1"
                  style={{
                    background: `conic-gradient(#a78bfa 0 ${validRate}%, #fda4af ${validRate}% 100%)`,
                    transform: "translateY(-2px) rotateX(12deg)",
                    boxShadow: "inset 0 3px 5px rgba(255,255,255,0.42), 0 7px 13px rgba(91,33,182,0.16)",
                  }}
                />
                <div className="absolute inset-[25px] flex translate-y-[-2px] flex-col items-center justify-center rounded-full border border-white/90 bg-gradient-to-br from-white to-violet-50 shadow-[inset_0_3px_8px_rgba(148,163,184,0.16),0_3px_8px_rgba(91,33,182,0.08)]">
                  <strong className="text-2xl font-black tracking-tight text-slate-900">{formatNumber(total)}</strong>
                  <span className="text-[11px] font-medium text-slate-500">Records</span>
                </div>
              </div>
              <div className="w-full space-y-3 text-xs">
                <div className="flex items-center gap-2">
                  <span className="h-3 w-3 shrink-0 rounded-full bg-gradient-to-br from-violet-400 to-violet-700 shadow-[0_2px_4px_rgba(109,40,217,0.35)]" />
                  <span className="text-slate-600">Non-missing</span>
                  <strong className="ml-auto whitespace-nowrap tabular-nums text-slate-900">{formatNumber(valid)} ({formatNumber(validRate)}%)</strong>
                </div>
                <div className="flex items-center gap-2">
                  <span className="h-3 w-3 shrink-0 rounded-full bg-gradient-to-br from-rose-200 to-rose-500 shadow-[0_2px_4px_rgba(225,29,72,0.25)]" />
                  <span className="text-slate-600">Missing</span>
                  <strong className="ml-auto whitespace-nowrap tabular-nums text-slate-900">{formatNumber(missing)} ({formatNumber(missingRate)}%)</strong>
                </div>
              </div>
            </div>
          ) : <p className="py-8 text-center text-xs text-slate-500">Record count is not available.</p>}
        </div>

        {/* KPI tiles lift subtly on hover, with consistent depth and restrained color. */}
        <div className="rounded-2xl border border-violet-100/90 bg-white/95 p-4 shadow-[0_7px_0_rgba(124,58,237,0.045),0_15px_30px_rgba(91,33,182,0.07)] transition-all duration-300 hover:-translate-y-1 hover:shadow-[0_10px_0_rgba(124,58,237,0.05),0_22px_34px_rgba(91,33,182,0.13)] sm:p-5">
          <h3 className="mb-4 text-sm font-extrabold text-slate-800">Column Summary</h3>
          <div className="grid grid-cols-2 gap-3">
            {[
              { label: "Non-missing records", value: total > 0 ? formatNumber(valid) : "—", tone: "text-violet-800", bg: "from-violet-50 to-indigo-100/80", edge: "border-violet-100" },
              { label: "Missing records", value: hasMissingMetric ? formatNumber(missing) : "—", tone: "text-rose-700", bg: "from-rose-50 to-pink-100/80", edge: "border-rose-100" },
              { label: "Missing percentage", value: hasMissingMetric && total > 0 ? `${formatNumber(missingRate)}%` : "—", tone: "text-rose-700", bg: "from-rose-50 to-orange-100/70", edge: "border-rose-100" },
              { label: "Most frequent value", value: mostFrequent ? `${mostFrequent.label} (${formatNumber(mostFrequent.count)})` : "—", tone: "text-violet-800", bg: "from-violet-50 to-fuchsia-100/70", edge: "border-violet-100" },
            ].map((metric) => (
              <div key={metric.label} className={`min-h-[88px] rounded-xl border ${metric.edge} bg-gradient-to-br ${metric.bg} p-3 shadow-[0_3px_0_rgba(91,33,182,0.06),0_7px_13px_rgba(91,33,182,0.06)] transition-all duration-300 hover:-translate-y-1 hover:shadow-[0_5px_0_rgba(91,33,182,0.07),0_12px_18px_rgba(91,33,182,0.12)]`}>
                <p className="text-[10px] font-bold uppercase tracking-wide text-slate-500">{metric.label}</p>
                <p className={`mt-2 break-words text-sm font-extrabold leading-5 ${metric.tone}`}>{metric.value}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}

function InfoTile({ label, value }: { label: string; value: string }) {
  return <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-shadow hover:shadow-md"><p className="text-[10px] font-bold uppercase tracking-[0.12em] text-slate-400">{label}</p><p className="mt-2 break-words text-sm font-bold leading-5 text-slate-900">{value}</p></div>;
}

