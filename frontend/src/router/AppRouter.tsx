
import {
  BrowserRouter,
  Routes,
  Route,
  Navigate,
} from "react-router-dom";

import Dashboard from "@/pages/Dashboard";
import UploadDataset from "@/pages/UploadDataset";
import ColumnSelection from "@/pages/ColumnSelection";
import DatasetDiagnosis from "@/pages/DatasetDiagnosis";
import ColumnDetails from "@/pages/ColumnDetails";

// import Profiling from "@/pages/Profiling";

import QualityAssessment from "@/pages/QualityAssessment";
import ExecutionMode from "@/pages/ExecutionMode";
import DirectAutomatedResolution from "@/pages/DirectAutomatedResolution";
import HybridRepair from "@/pages/HybridRepair";
import Explainability from "@/pages/Explainability";
import Audit from "@/pages/Audit";
import Reports from "@/pages/Reports";
import Download from "@/pages/Download";

export default function AppRouter() {
  return (
    <BrowserRouter>
      <Routes>
        {/* Root */}
        <Route
          path="/"
          element={<Navigate to="/dashboard" replace />}
        />

        {/* Dashboard */}
        <Route
          path="/dashboard"
          element={<Dashboard />}
        />

        {/* Layer 1 — Data Acquisition */}
        <Route
          path="/upload"
          element={<UploadDataset />}
        />

        {/* Dataset-wide AI Diagnosis */}
        <Route
          path="/diagnosis"
          element={<DatasetDiagnosis />}
        />

        {/* Detailed analysis for an individual column */}
        <Route
          path="/column-details/:columnName"
          element={<ColumnDetails />}
        />

        {/* Existing manual column selection */}
        <Route
          path="/columns"
          element={<ColumnSelection />}
        />

        {/*
        <Route
          path="/profiling"
          element={<Profiling />}
        />
        */}

        {/* Layer 2 — Quality Assessment */}
        <Route
          path="/assessment"
          element={<QualityAssessment />}
        />

        {/* Layer 3 — Repair Execution */}
        <Route
          path="/execution"
          element={<ExecutionMode />}
        />

        {/* Layer 4A — Direct Automated Resolution */}
        <Route
          path="/direct-resolution"
          element={<DirectAutomatedResolution />}
        />

        {/* Layer 4B — Hybrid Repair */}
        <Route
          path="/repair"
          element={<HybridRepair />}
        />

        {/* Layer 5 — Explainability */}
        <Route
          path="/explainability"
          element={<Explainability />}
        />

        {/* Layer 6 — Audit */}
        <Route
          path="/audit"
          element={<Audit />}
        />

        {/* Layer 7 — Reports */}
        <Route
          path="/reports"
          element={<Reports />}
        />

        {/* Layer 8 — Download Center */}
        <Route
          path="/download"
          element={<Download />}
        />
      </Routes>
    </BrowserRouter>
  );
}
