import { Database } from "lucide-react";

interface Props {
  dashboard: {
    dataset_name: string;
    rows: number;
    columns: number;
    selected_column: string | null;
    execution_mode: string | null;
  };
}

export default function DatasetCard({ dashboard }: Props) {
  return (
    <div className="rounded-xl border bg-white p-6 shadow-sm">
      <div className="mb-5 flex items-center justify-between">
        <h2 className="text-lg font-semibold">
          Dataset Overview
        </h2>

        <Database className="text-blue-600" />
      </div>

      <div className="grid grid-cols-2 gap-5">

        <div>
          <p className="text-sm text-slate-500">Dataset</p>
          <h3 className="mt-1 text-lg font-semibold">
            {dashboard.dataset_name}
          </h3>
        </div>

        <div>
          <p className="text-sm text-slate-500">Rows</p>
          <h3 className="mt-1 text-lg font-semibold">
            {dashboard.rows}
          </h3>
        </div>

        <div>
          <p className="text-sm text-slate-500">Columns</p>
          <h3 className="mt-1 text-lg font-semibold">
            {dashboard.columns}
          </h3>
        </div>

        <div>
          <p className="text-sm text-slate-500">
            Selected Column
          </p>

          <h3 className="mt-1 text-lg font-semibold">
            {dashboard.selected_column ?? "-"}
          </h3>
        </div>

        <div>
          <p className="text-sm text-slate-500">
            Execution Mode
          </p>

          <h3 className="mt-1 text-lg font-semibold">
            {dashboard.execution_mode ?? "-"}
          </h3>
        </div>

      </div>
    </div>
  );
}