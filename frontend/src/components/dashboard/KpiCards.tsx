import {
  Database,
  Table,
  ShieldAlert,
  CheckCircle2,
} from "lucide-react";

interface Props {
  dashboard: {
    rows: number;
    columns: number;
    issues: number;
    repairs: number;
  };
}

export default function KpiCards({ dashboard }: Props) {
  const cards = [
    {
      title: "Rows",
      value: dashboard.rows,
      icon: Database,
      color: "bg-blue-100 text-blue-600",
    },
    {
      title: "Columns",
      value: dashboard.columns,
      icon: Table,
      color: "bg-green-100 text-green-600",
    },
    {
      title: "Detected Issues",
      value: dashboard.issues,
      icon: ShieldAlert,
      color: "bg-orange-100 text-orange-600",
    },
    {
      title: "Repairs",
      value: dashboard.repairs,
      icon: CheckCircle2,
      color: "bg-purple-100 text-purple-600",
    },
  ];

  return (
    <div className="grid grid-cols-4 gap-6">
      {cards.map((card) => {
        const Icon = card.icon;

        return (
          <div
            key={card.title}
            className="rounded-xl border bg-white p-6 shadow-sm"
          >
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-slate-500">
                  {card.title}
                </p>

                <h2 className="mt-2 text-3xl font-bold">
                  {card.value}
                </h2>
              </div>

              <div className={`rounded-xl p-3 ${card.color}`}>
                <Icon size={28} />
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}