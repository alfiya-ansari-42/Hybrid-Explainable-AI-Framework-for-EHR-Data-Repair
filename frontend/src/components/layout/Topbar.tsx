import {
  Bell,
  Search,
  UserCircle2,
} from "lucide-react";

export default function Topbar() {
  return (
    <header className="flex min-h-16 items-center justify-between gap-4 border-b bg-background px-4 sm:px-6">
      <div className="min-w-0">
        <h2 className="truncate text-lg font-semibold text-foreground sm:text-xl">
          Healthcare Data Quality Workspace
        </h2>
      </div>

      <div className="flex shrink-0 items-center gap-2 sm:gap-4">
        <div className="hidden items-center gap-2 rounded-lg border bg-muted px-3 py-2 md:flex">
          <Search
            size={18}
            className="text-muted-foreground"
            aria-hidden="true"
          />

          <input
            type="search"
            placeholder="Search..."
            aria-label="Search workspace"
            className="w-40 bg-transparent text-sm text-foreground outline-none placeholder:text-muted-foreground lg:w-52"
          />
        </div>

        <button
          type="button"
          aria-label="Notifications"
          className="rounded-lg p-2 transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <Bell
            size={20}
            aria-hidden="true"
          />
        </button>

        <button
          type="button"
          aria-label="User profile"
          className="rounded-lg p-2 transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <UserCircle2
            size={28}
            aria-hidden="true"
          />
        </button>
      </div>
    </header>
  );
}