import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import {
  Activity,
  ArrowRight,
  Brain,
  CheckCircle2,
  Copy,
  Database,
  HeartPulse,
  CalendarClock,
  Ruler,
  Settings2,
  ShieldCheck,
  Tag,
  ChartNoAxesColumn,
  FileText,
  UserRound,
  Wrench,
} from "lucide-react";
import AppLayout from "@/components/layout/AppLayout";

/*
 * ============================================================
 * EHR DATA QUALITY FRAMEWORK
 * ============================================================
 *
 * Error Taxonomies:
 * 1. Placeholder Values
 * 2. Duplicate Records
 * 3. Statistical Anomalies
 * 4. Implausible Values
 * 5. Temporal Inconsistencies
 * 6. Unit Inconsistencies
 * 7. Semantic & Contextual Inconsistencies
 *
 * Repair Strategies:
 * 1. Rule-Based
 * 2. Statistical
 * 3. LLM-Based
 *
 * Execution Modes:
 * 1. Fully Automatic
 * 2. Direct Resolution Service (DRS)
 * 3. Human-in-the-Loop
 *
 * ============================================================
 */

const ERROR_TYPES = [
  "Placeholder Values",
  "Duplicate Records",
  "Statistical Anomalies",
  "Implausible Values",
  "Temporal Inconsistencies",
  "Unit Inconsistencies",
  "Semantic & Contextual Inconsistencies",
];

const REPAIR_STRATEGIES = [
  {
    title: "Rule-Based",
    description: "Deterministic rules",
    icon: Wrench,
    tone: "blue",
  },
  {
    title: "Statistical",
    description: "Data-driven methods",
    icon: Activity,
    tone: "green",
  },
  {
    title: "LLM-Based",
    description: "Context-aware reasoning",
    icon: Brain,
    tone: "purple",
  },
] as const;

const EXECUTION_MODES = [
  {
    title: "Fully Automatic",
    description: "Automatic repair execution",
    icon: Settings2,
    tone: "blue",
  },
  {
    title: "DRS",
    description: "Direct resolution service",
    icon: Database,
    tone: "green",
  },
  {
    title: "Human-in-the-Loop",
    description: "User reviews repair",
    icon: UserRound,
    tone: "purple",
  },
] as const;

const TONE_CLASSES = {
  blue: {
    container: "border-blue-100 bg-blue-50/70",
    icon: "text-blue-600",
  },
  green: {
    container: "border-emerald-100 bg-emerald-50/70",
    icon: "text-emerald-600",
  },
  purple: {
    container: "border-purple-100 bg-purple-50/70",
    icon: "text-purple-600",
  },
  orange: {
    container: "border-orange-100 bg-orange-50/70",
    icon: "text-orange-600",
  },
};

type Tone = keyof typeof TONE_CLASSES;

/* ============================================================
 * Framework option card
 * ============================================================ */

function MethodCard({
  title,
  description,
  icon: Icon,
  tone,
}: {
  title: string;
  description: string;
  icon: typeof Wrench;
  tone: Tone;
}) {
  const styles = TONE_CLASSES[tone];

  return (
    <div
      className={`rounded-xl border p-3 transition-shadow hover:shadow-sm ${styles.container}`}
    >
      <div
        className={`mx-auto flex h-9 w-9 items-center justify-center rounded-lg bg-white ${styles.icon}`}
      >
        <Icon size={18} />
      </div>

      <p className="mt-2 text-center text-xs font-bold text-slate-900">
        {title}
      </p>

      <p className="mt-1 text-center text-[11px] leading-4 text-slate-500">
        {description}
      </p>
    </div>
  );
}

/* ============================================================
 * Data-quality taxonomy cards
 * ============================================================ */

const TAXONOMIES = [
  {
    title: "Placeholder Values",
    description: "Finds missing or placeholder entries such as null, -, -999, and unknown.",
    method: "DRS Method",
    icon: Tag,
    tone: "blue",
  },
  {
    title: "Duplicate Records",
    description: "Identifies duplicate records using a primary column and optional secondary columns.",
    method: "DRS Method",
    icon: Copy,
    tone: "green",
  },
  {
    title: "Statistical Anomalies",
    description: "Detects outliers in non-medical numerical data, such as patient age.",
    method: "Statistical Method",
    icon: ChartNoAxesColumn,
    tone: "purple",
  },
  {
    title: "Implausible Values",
    description: "Finds clinically unrealistic numerical values, such as heart rate or cholesterol.",
    method: "LLM-Based Method",
    icon: HeartPulse,
    tone: "orange",
  },
  {
    title: "Temporal Inconsistencies",
    description: "Checks related dates, such as admission and discharge, using the patient's record context.",
    method: "LLM-Based Method",
    icon: CalendarClock,
    tone: "pink",
  },
  {
    title: "Unit Inconsistencies",
    description: "Detects value–unit mismatches and converts measurements to canonical units.",
    method: "LLM-Based Method",
    icon: Ruler,
    tone: "cyan",
  },
  {
    title: "Semantic & Contextual",
    description: "Fills missing medical text values, such as disease type or medication dosage, using context.",
    method: "LLM-Based Method",
    icon: FileText,
    tone: "violet",
  },
] as const;

const TAXONOMY_TONES = {
  blue: {
    card: "border-blue-100 bg-gradient-to-br from-blue-50/70 to-white",
    icon: "bg-blue-100/80 text-blue-600",
    badge: "bg-blue-100 text-blue-700",
  },
  green: {
    card: "border-emerald-100 bg-gradient-to-br from-emerald-50/70 to-white",
    icon: "bg-emerald-100/80 text-emerald-600",
    badge: "bg-emerald-100 text-emerald-700",
  },
  purple: {
    card: "border-violet-100 bg-gradient-to-br from-violet-50/70 to-white",
    icon: "bg-violet-100/80 text-violet-600",
    badge: "bg-violet-100 text-violet-700",
  },
  orange: {
    card: "border-orange-100 bg-gradient-to-br from-orange-50/70 to-white",
    icon: "bg-orange-100/80 text-orange-600",
    badge: "bg-orange-100 text-orange-700",
  },
  pink: {
    card: "border-pink-100 bg-gradient-to-br from-pink-50/70 to-white",
    icon: "bg-pink-100/80 text-pink-600",
    badge: "bg-pink-100 text-pink-700",
  },
  cyan: {
    card: "border-cyan-100 bg-gradient-to-br from-cyan-50/70 to-white",
    icon: "bg-cyan-100/80 text-cyan-600",
    badge: "bg-cyan-100 text-cyan-700",
  },
  violet: {
    card: "border-purple-100 bg-gradient-to-br from-purple-50/70 to-white",
    icon: "bg-purple-100/80 text-purple-600",
    badge: "bg-purple-100 text-purple-700",
  },
} as const;

function TaxonomyCard({
  title,
  description,
  method,
  icon: Icon,
  tone,
}: {
  title: string;
  description: string;
  method: string;
  icon: typeof Tag;
  tone: keyof typeof TAXONOMY_TONES;
}) {
  const styles = TAXONOMY_TONES[tone];

  return (
    <article
      className={`flex min-h-[205px] flex-col rounded-2xl border p-4 shadow-[0_2px_8px_rgba(15,23,42,0.025)] transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md ${styles.card}`}
    >
      <div className={`flex h-10 w-10 items-center justify-center rounded-xl ${styles.icon}`}>
        <Icon size={19} />
      </div>

      <h3 className="mt-3 text-sm font-bold leading-5 text-slate-900">
        {title}
      </h3>

      <p className="mt-2 flex-1 text-xs leading-[1.55] text-slate-600">
        {description}
      </p>

      <div className="mt-4">
        <span className={`inline-flex rounded-full px-3 py-1 text-[10px] font-bold ${styles.badge}`}>
          {method}
        </span>
      </div>
    </article>
  );
}

/* ============================================================
 * Main Dashboard
 * ============================================================ */

export default function Dashboard() {
  const navigate = useNavigate();

  return (
    <AppLayout>
      <div className="relative min-h-screen overflow-hidden bg-slate-50">

        {/* ==================================================
            BACKGROUND
           ================================================== */}

        <div
          className="pointer-events-none absolute inset-0 opacity-[0.025]"
          style={{
            backgroundImage: `
              linear-gradient(#64748b 1px, transparent 1px),
              linear-gradient(90deg, #64748b 1px, transparent 1px)
            `,
            backgroundSize: "48px 48px",
          }}
        />

        <div className="pointer-events-none absolute -left-48 -top-48 h-[500px] w-[500px] rounded-full bg-blue-300/10 blur-[120px]" />

        <div className="pointer-events-none absolute right-[-180px] top-[300px] h-[450px] w-[450px] rounded-full bg-purple-300/10 blur-[130px]" />

        <div className="relative z-10 mx-auto max-w-[1500px] px-4 pb-10 sm:px-6 lg:px-8">

          {/* ==================================================
              TOP HEADER
             ================================================== */}

          <header className="flex items-center justify-between border-b border-slate-200 py-4">
            <div className="flex items-center gap-3">

              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-600 shadow-sm">
                <Activity size={20} className="text-white" />
              </div>

              <div>
                <p className="text-sm font-bold text-slate-950">
                  Hybrid Explainable AI
                </p>

                <p className="mt-0.5 text-xs text-slate-400">
                  EHR Data Repair Platform
                </p>
              </div>

            </div>

            <div className="flex items-center gap-3">

              <button
                type="button"
                onClick={() =>
                  document
                    .getElementById("framework")
                    ?.scrollIntoView({
                      behavior: "smooth",
                      block: "start",
                    })
                }
                className="hidden text-sm font-medium text-slate-500 transition-colors hover:text-slate-950 md:block"
              >
                Framework
              </button>

              <Button
                onClick={() => navigate("/upload")}
                className="h-10 gap-2 rounded-lg px-5 text-sm"
              >
                Start Workflow
                <ArrowRight size={15} />
              </Button>

            </div>
          </header>

          {/* ==================================================
              HERO + FRAMEWORK OVERVIEW
             ================================================== */}

          <section
            id="framework"
            className="scroll-mt-6 py-8 lg:py-10"
          >
            <div className="grid items-center gap-7 lg:grid-cols-[0.95fr_1.05fr]">

              {/* ==================================================
                  HERO
                 ================================================== */}

              <div>

                <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-blue-100 bg-blue-50 px-3 py-1.5">

                  <Activity
                    size={12}
                    className="text-blue-600"
                  />

                  <span className="text-[10px] font-bold uppercase tracking-[0.16em] text-blue-700">
                    Intelligent • Explainable • Auditable
                  </span>

                </div>

                <h1 className="max-w-2xl text-4xl font-bold leading-[1.08] tracking-[-0.035em] text-slate-950 sm:text-5xl lg:text-[52px]">
                  Hybrid Explainable AI

                  <span className="block text-blue-600">
                    for EHR Data Repair
                  </span>
                </h1>

                <p className="mt-4 max-w-xl text-[15px] leading-6 text-slate-500">
                  A hybrid framework for detecting, assessing, classifying,
                  and repairing data-quality problems in Electronic Health
                  Records with transparent and traceable decisions.
                </p>

                <div className="mt-5 flex flex-wrap gap-3">

                  <Button
                    onClick={() => navigate("/upload")}
                    className="h-10 gap-2 rounded-lg px-5 text-sm"
                  >
                    Start Workflow
                    <ArrowRight size={15} />
                  </Button>

                  <div className="flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-4 text-xs font-medium text-slate-500">
                    <ShieldCheck
                      size={15}
                      className="text-emerald-600"
                    />

                    Explainable &amp; Traceable
                  </div>

                </div>

              </div>

              {/* ==================================================
                  FRAMEWORK OVERVIEW
                 ================================================== */}

              <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm lg:p-5">

                <div className="mb-4 flex items-center justify-between">

                  <div>
                    <p className="text-[10px] font-bold uppercase tracking-[0.15em] text-blue-600">
                      Framework Overview
                    </p>

                    <h2 className="mt-1 text-lg font-bold text-slate-950">
                      From EHR issue to repaired data
                    </h2>
                  </div>

                  <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-50">
                    <Database
                      size={18}
                      className="text-blue-600"
                    />
                  </div>

                </div>

                {/* ==================================================
                    MAIN FRAMEWORK FLOW
                   ================================================== */}

                <div className="flex items-center gap-2 overflow-x-auto pb-1">

                  {/* Detect & Assess */}

                  <div className="min-w-[108px] rounded-xl border border-blue-100 bg-blue-50/60 p-3 text-center">

                    <Activity
                      size={17}
                      className="mx-auto text-blue-600"
                    />

                    <p className="mt-2 text-xs font-bold text-slate-800">
                      Detect &amp; Assess
                    </p>

                  </div>

                  <ArrowRight
                    size={16}
                    className="shrink-0 text-slate-300"
                  />

                  {/* Classify & Select */}

                  <div className="min-w-[108px] rounded-xl border border-purple-100 bg-purple-50/60 p-3 text-center">

                    <Brain
                      size={17}
                      className="mx-auto text-purple-600"
                    />

                    <p className="mt-2 text-xs font-bold text-slate-800">
                      Classify &amp; Select
                    </p>

                  </div>

                  <ArrowRight
                    size={16}
                    className="shrink-0 text-slate-300"
                  />

                  {/* Repair */}

                  <div className="min-w-[108px] rounded-xl border border-orange-100 bg-orange-50/60 p-3 text-center">

                    <Wrench
                      size={17}
                      className="mx-auto text-orange-600"
                    />

                    <p className="mt-2 text-xs font-bold text-slate-800">
                      Repair
                    </p>

                  </div>

                  <ArrowRight
                    size={16}
                    className="shrink-0 text-slate-300"
                  />

                  {/* Validate & Record */}

                  <div className="min-w-[108px] rounded-xl border border-emerald-100 bg-emerald-50/60 p-3 text-center">

                    <CheckCircle2
                      size={17}
                      className="mx-auto text-emerald-600"
                    />

                    <p className="mt-2 text-xs font-bold text-slate-800">
                      Validate &amp; Record
                    </p>

                  </div>

                </div>

                {/* ==================================================
                    REPAIR STRATEGIES + EXECUTION MODES
                   ================================================== */}

                <div className="mt-4 grid gap-3 md:grid-cols-2">

                  {/* Repair Strategies */}

                  <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-3">

                    <p className="mb-2 text-[10px] font-bold uppercase tracking-[0.12em] text-slate-500">
                      Repair Strategies
                    </p>

                    <div className="grid grid-cols-3 gap-2">

                      {REPAIR_STRATEGIES.map((strategy) => (
                        <MethodCard
                          key={strategy.title}
                          title={strategy.title}
                          description={strategy.description}
                          icon={strategy.icon}
                          tone={strategy.tone}
                        />
                      ))}

                    </div>

                  </div>

                  {/* Execution Modes */}

                  <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-3">

                    <p className="mb-2 text-[10px] font-bold uppercase tracking-[0.12em] text-slate-500">
                      Execution Modes
                    </p>

                    <div className="grid grid-cols-3 gap-2">

                      {EXECUTION_MODES.map((mode) => (
                        <MethodCard
                          key={mode.title}
                          title={mode.title}
                          description={mode.description}
                          icon={mode.icon}
                          tone={mode.tone}
                        />
                      ))}

                    </div>

                  </div>

                </div>

              </div>

            </div>
          </section>

          {/* ==================================================
              COMPACT FRAMEWORK STATISTICS
             ================================================== */}

          <section className="mt-1">
            <div className="grid overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm sm:grid-cols-2 lg:grid-cols-4">
              <div className="flex items-center gap-3 border-b border-slate-100 px-5 py-4 lg:border-b-0 lg:border-r">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-blue-50 text-blue-600">
                  <Database size={19} />
                </div>
                <div>
                  <p className="text-2xl font-bold leading-none text-slate-950">7</p>
                  <p className="mt-1 text-xs font-semibold text-slate-700">Data-Quality Taxonomies</p>
                </div>
              </div>

              <div className="flex items-center gap-3 border-b border-slate-100 px-5 py-4 sm:border-l-0 lg:border-b-0 lg:border-r">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-emerald-50 text-emerald-600">
                  <Settings2 size={19} />
                </div>
                <div>
                  <p className="text-2xl font-bold leading-none text-slate-950">3</p>
                  <p className="mt-1 text-xs font-semibold text-slate-700">Repair Approaches</p>
                  <p className="text-[10px] text-slate-400">DRS · Statistical · LLM</p>
                </div>
              </div>

              <div className="flex items-center gap-3 border-b border-slate-100 px-5 py-4 lg:border-b-0 lg:border-r">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-violet-50 text-violet-600">
                  <Brain size={19} />
                </div>
                <div>
                  <p className="text-2xl font-bold leading-none text-slate-950">3</p>
                  <p className="mt-1 text-xs font-semibold text-slate-700">Execution Modes</p>
                  <p className="text-[10px] text-slate-400">Automatic · DRS · Human-in-the-Loop</p>
                </div>
              </div>

              <div className="flex items-center gap-3 px-5 py-4">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-orange-50 text-orange-600">
                  <ArrowRight size={19} />
                </div>
                <div>
                  <p className="text-2xl font-bold leading-none text-slate-950">9</p>
                  <p className="mt-1 text-xs font-semibold text-slate-700">Workflow Stages</p>
                  <p className="text-[10px] text-slate-400">Upload to repaired dataset</p>
                </div>
              </div>
            </div>
          </section>

          {/* ==================================================
              SEVEN DATA-QUALITY TAXONOMIES
             ================================================== */}

          <section className="mt-9">
            <div className="mb-4 flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
              <div>
                <div className="mb-2 h-6 w-1 rounded-full bg-blue-600" />
                <h2 className="text-2xl font-bold tracking-tight text-slate-950">
                  Data-Quality Taxonomies
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Seven types of EHR data-quality issues and the repair approach used for each.
                </p>
              </div>
              <span className="text-xs font-medium text-slate-400">
                Detection · Assessment · Repair
              </span>
            </div>

            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
              {TAXONOMIES.map((taxonomy) => (
                <TaxonomyCard
                  key={taxonomy.title}
                  title={taxonomy.title}
                  description={taxonomy.description}
                  method={taxonomy.method}
                  icon={taxonomy.icon}
                  tone={taxonomy.tone}
                />
              ))}
            </div>
          </section>

          {/* ==================================================
              START WORKFLOW
             ================================================== */}

          <section className="mt-6 overflow-hidden rounded-2xl bg-slate-950">

            <div className="flex flex-col items-start justify-between gap-5 px-6 py-6 sm:flex-row sm:items-center lg:px-8">

              <div>

                <p className="text-[10px] font-bold uppercase tracking-[0.16em] text-blue-400">
                  Ready to begin?
                </p>

                <h2 className="mt-1 text-xl font-bold text-white">
                  Start the EHR data-quality workflow
                </h2>

                <p className="mt-1 text-sm text-slate-400">
                  Upload your dataset and begin the repair process.
                </p>

              </div>

              <Button
                onClick={() => navigate("/upload")}
                className="h-10 shrink-0 gap-2 rounded-lg bg-blue-600 px-5 text-sm hover:bg-blue-700"
              >
                Start Workflow
                <ArrowRight size={15} />
              </Button>

            </div>

          </section>

        </div>
      </div>
    </AppLayout>
  );
}