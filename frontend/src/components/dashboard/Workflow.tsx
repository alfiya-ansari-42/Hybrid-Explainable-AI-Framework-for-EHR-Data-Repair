import {
  Upload,
  Database,
  SearchCheck,
  Settings2,
  Wrench,
  FileSearch,
  ClipboardCheck,
  FileText,
  Download,
} from "lucide-react";

const steps = [
  { icon: Upload, title: "Upload" },
  { icon: Database, title: "Columns" },
  { icon: SearchCheck, title: "Assessment" },
  { icon: Settings2, title: "Execution" },
  { icon: Wrench, title: "Repair" },
  { icon: FileSearch, title: "Explainability" },
  { icon: ClipboardCheck, title: "Audit" },
  { icon: FileText, title: "Reports" },
  { icon: Download, title: "Download" },
];

export default function Workflow() {
  return (
    <div className="rounded-xl border bg-white p-6 shadow-sm">
      <h2 className="mb-6 text-lg font-semibold">
        Workflow
      </h2>

      <div className="overflow-x-auto">
        <div className="flex min-w-[900px] items-center">
          {steps.map((step, index) => {
            const Icon = step.icon;

            return (
              <div
                key={`${step.title}-${index}`}
                className="flex flex-1 items-center"
              >
                <div className="flex min-w-[70px] flex-col items-center">
                  <div className="rounded-full bg-blue-100 p-3">
                    <Icon
                      className="text-blue-600"
                      size={22}
                      aria-hidden="true"
                    />
                  </div>

                  <p className="mt-2 text-center text-xs font-medium">
                    {step.title}
                  </p>
                </div>

                {index !== steps.length - 1 && (
                  <div className="mx-2 h-1 flex-1 rounded bg-slate-200" />
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}