interface Activity {
  id?: string | number;
  title: string;
  description?: string;
  timestamp?: string;
  status?: string;
}

interface Props {
  activities?: Activity[];
}

export default function RecentActivity({
  activities = [],
}: Props) {
  return (
    <div className="rounded-xl border bg-white p-6 shadow-sm">
      <h2 className="mb-5 text-lg font-semibold">
        Recent Activity
      </h2>

      {activities.length === 0 ? (
        <div className="flex min-h-[140px] items-center justify-center text-center">
          <div>
            <p className="text-sm font-medium text-slate-600">
              No recent activity
            </p>

            <p className="mt-1 text-xs text-slate-400">
              Repair and system activities will appear here.
            </p>
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          {activities.map((activity, index) => (
            <div
              key={activity.id ?? index}
              className="flex items-start justify-between gap-4 border-b pb-4 last:border-b-0 last:pb-0"
            >
              <div className="min-w-0">
                <p className="text-sm font-medium text-slate-800">
                  {activity.title}
                </p>

                {activity.description && (
                  <p className="mt-1 text-xs text-slate-500">
                    {activity.description}
                  </p>
                )}

                {activity.timestamp && (
                  <p className="mt-1 text-xs text-slate-400">
                    {activity.timestamp}
                  </p>
                )}
              </div>

              {activity.status && (
                <span className="shrink-0 rounded-full bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-600">
                  {activity.status}
                </span>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}