import {
  CheckCircle2,
  Circle,
} from "lucide-react";

interface Props {
  current: number;
}

const steps = [
  "Upload",
  "Column",
  "Assessment",
  "Execution",
  "Repair",
  "Explainability",
  "Audit",
  "Reports",
  "Download",
];

export default function WorkflowProgress({
  current,
}: Props) {
  return (
    <div className="w-full overflow-x-auto rounded-xl border border-blue-100 bg-gradient-to-r from-blue-50/70 via-white to-violet-50/60 p-4 shadow-sm sm:p-6 dark:border-blue-900/40 dark:from-blue-950/30 dark:via-background dark:to-violet-950/30">
      <div className="flex min-w-[800px] items-start">
        {steps.map((step, index) => {
          const stepNo = index + 1;
          const isCompleted = stepNo < current;
          const isCurrent = stepNo === current;

          return (
            <div
              key={`${step}-${index}`}
              className="flex flex-1 items-start"
            >
              <div className="flex min-w-[72px] flex-col items-center">
                {isCompleted ? (
                  <CheckCircle2
                    className="text-emerald-600 dark:text-emerald-400"
                    size={28}
                    aria-hidden="true"
                  />
                ) : isCurrent ? (
                  <div className="flex h-7 w-7 items-center justify-center rounded-full bg-blue-600 text-xs font-bold text-white shadow-md shadow-blue-200 dark:bg-blue-500 dark:shadow-blue-950/40">
                    {stepNo}
                  </div>
                ) : (
                  <Circle
                    className="text-slate-300 dark:text-slate-600"
                    size={28}
                    aria-hidden="true"
                  />
                )}

                <span
                  className={`mt-2 text-center text-xs font-medium ${
                    isCurrent
                      ? "text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {step}
                </span>
              </div>

              {index !== steps.length - 1 && (
                <div className="mx-2 mt-3.5 h-1 flex-1 rounded-full bg-slate-200 dark:bg-slate-700">
                  <div
                    className={`h-1 rounded-full transition-all ${
                      isCompleted
                        ? "w-full bg-emerald-500"
                        : "w-0 bg-slate-200 dark:bg-slate-700"
                    }`}
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}