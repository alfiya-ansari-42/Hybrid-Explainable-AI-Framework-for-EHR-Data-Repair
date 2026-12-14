import type { ReactNode } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import Sidebar from "@/components/navigation/Sidebar";

interface AppLayoutProps {
  children: ReactNode;
}

/**
 * Maps each workflow page to the preceding stage.
 * Keeping this navigation in AppLayout makes it available consistently
 * across every page without duplicating buttons in individual page files.
 */
const previousLayerByPath: Record<string, { path: string; label: string }> = {
  "/upload": { path: "/dashboard", label: "Dashboard" },
  "/diagnosis": { path: "/upload", label: "Upload Dataset" },
  "/columns": { path: "/upload", label: "Upload Dataset" },
  "/assessment": { path: "/columns", label: "Column Selection" },
  "/execution": { path: "/assessment", label: "Quality Assessment" },
  "/direct-resolution": { path: "/execution", label: "Execution Mode" },
  "/repair": { path: "/execution", label: "Execution Mode" },
  "/explainability": { path: "/repair", label: "Hybrid Repair" },
  "/audit": { path: "/explainability", label: "Explainability" },
  "/reports": { path: "/audit", label: "Audit" },
  "/download": { path: "/reports", label: "Reports" },
};

export default function AppLayout({
  children,
}: AppLayoutProps) {
  const location = useLocation();
  const navigate = useNavigate();

  const previousLayer =
    previousLayerByPath[location.pathname] ??
    (location.pathname.startsWith("/column-details/")
      ? { path: "/diagnosis", label: "Dataset Diagnosis" }
      : null);

  return (
    <div className="flex min-h-screen bg-background text-foreground">
      <Sidebar />

      <main className="min-w-0 flex-1 overflow-y-auto">
        <div className="w-full p-4 sm:p-6 lg:p-8">
          {children}
        </div>
      </main>

      {previousLayer && (
        <div className="pointer-events-none fixed bottom-6 left-[19rem] z-40">
          <button
            type="button"
            onClick={() => navigate(previousLayer.path)}
            className="pointer-events-auto inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 shadow-md transition-colors hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:border-blue-700 dark:hover:bg-blue-950/40 dark:hover:text-blue-300"
            aria-label={`Go back to ${previousLayer.label}`}
          >
            <span aria-hidden="true">←</span>
            <span>Previous</span>
          </button>
        </div>
      )}
    </div>
  );
}
