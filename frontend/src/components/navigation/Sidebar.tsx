
import {
  LayoutDashboard,
  Upload,
  SearchCheck,
  Settings2,
  Wrench,
  Sparkles,
  ClipboardList,
  FileBarChart2,
  Download,
  BrainCircuit,
  Columns3,
} from "lucide-react";

import { NavLink } from "react-router-dom";


const sections = [

  {
    title: "WORKSPACE",
    items: [
      {
        icon: LayoutDashboard,
        label: "Dashboard",
        path: "/dashboard",
      },
    ],
  },

  {
    title: "LAYER 1 - Upload Dataset",
    items: [
      {
        icon: Upload,
        label: "Upload Dataset",
        path: "/upload",
      },
    ],
  },

  {
    title: "LAYER 2 - Dataset Analysis",
    items: [
      {
        icon: BrainCircuit,
        label: "AI Dataset Diagnosis",
        path: "/diagnosis",
      },
      {
        icon: Columns3,
        label: "Manual Column Selection",
        path: "/columns",
      },
    ],
  },

  {
    title: "LAYER 3 - Quality Assessment",
    items: [
      {
        icon: SearchCheck,
        label: "Quality Assessment",
        path: "/assessment",
      },
    ],
  },

  {
    title: "LAYER 4 - Execution Mode",
    items: [
      {
        icon: Settings2,
        label: "Execution Mode",
        path: "/execution",
      },
    ],
  },

  {
    title: "LAYER 5 - Hybrid Repair",
    items: [
      {
        icon: Wrench,
        label: "Hybrid Repair",
        path: "/repair",
      },
    ],
  },

  {
    title: "LAYER 6 - Explainability",
    items: [
      {
        icon: Sparkles,
        label: "Explainability",
        path: "/explainability",
      },
    ],
  },

  {
    title: "LAYER 7 - Audit",
    items: [
      {
        icon: ClipboardList,
        label: "Audit",
        path: "/audit",
      },
    ],
  },

  {
    title: "LAYER 8 - Reports",
    items: [
      {
        icon: FileBarChart2,
        label: "Reports",
        path: "/reports",
      },
    ],
  },

  {
    title: "LAYER 9 - Download",
    items: [
      {
        icon: Download,
        label: "Download",
        path: "/download",
      },
    ],
  },

];


export default function Sidebar() {

  return (

    <aside className="flex min-h-screen w-72 shrink-0 flex-col border-r bg-background text-foreground">


      {/* ================================================================
          BRAND
      ================================================================ */}

      <div className="border-b p-6">

        <h1 className="text-xl font-bold">
          Hybrid Explainable AI
        </h1>

        <p className="mt-1 text-sm text-muted-foreground">
          Healthcare Data Quality Platform
        </p>

      </div>


      {/* ================================================================
          NAVIGATION
      ================================================================ */}

      <div className="flex-1 space-y-6 overflow-y-auto px-4 py-5">

        {sections.map((section) => (

          <div key={section.title}>

            <p className="mb-2 px-2 text-xs font-semibold tracking-widest text-muted-foreground">
              {section.title}
            </p>


            <div className="space-y-1">

              {section.items.map((item) => {

                const Icon = item.icon;

                return (

                  <NavLink
                    key={item.label}
                    to={item.path}
                    end
                    className={({ isActive }) =>
                      `flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition-colors ${
                        isActive
                          ? "bg-primary text-primary-foreground"
                          : "text-foreground hover:bg-muted"
                      }`
                    }
                  >

                    <Icon
                      size={18}
                      aria-hidden="true"
                    />

                    <span>
                      {item.label}
                    </span>

                  </NavLink>

                );

              })}

            </div>

          </div>

        ))}

      </div>

    </aside>

  );

}
