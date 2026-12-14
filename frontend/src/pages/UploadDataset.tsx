
import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import {
  Upload,
  FileText,
  CheckCircle2,
  Loader2,
  ArrowRight,
  Database,
  BrainCircuit,
  Columns3,
} from "lucide-react";

import AppLayout from "@/components/layout/AppLayout";
import WorkflowProgress from "@/components/workflow/WorkflowProgress";
import { uploadDataset } from "@/services/uploadService";


export default function UploadDataset() {

  const inputRef = useRef<HTMLInputElement>(null);

  const navigate = useNavigate();

  const [file, setFile] = useState<File | null>(null);

  const [uploading, setUploading] = useState(false);

  const [uploaded, setUploaded] = useState(false);


  /* ==========================================================================
     UPLOAD DATASET
     ========================================================================== */

  async function handleUpload() {

    if (!file) {
      return;
    }

    try {

      setUploading(true);

      await uploadDataset(file);

      setUploaded(true);

      sessionStorage.setItem(
        "dataset_name",
        file.name
      );

    } catch (error: any) {

      console.error(error);

      alert(
        error?.response?.data?.detail ??
          error?.message ??
          "Upload failed."
      );

    } finally {

      setUploading(false);

    }

  }


  /* ==========================================================================
     SELECT A NEW FILE
     ========================================================================== */

  function handleFileChange(
    event: React.ChangeEvent<HTMLInputElement>
  ) {

    const selectedFile =
      event.target.files?.[0];

    if (!selectedFile) {
      return;
    }

    if (!selectedFile.name.toLowerCase().endsWith(".csv")) {

      alert("Please select a CSV file.");

      event.target.value = "";

      return;
    }

    setFile(selectedFile);

    setUploaded(false);

  }


  /* ==========================================================================
     NAVIGATION
     ========================================================================== */

  function handleStartDiagnosis() {

    navigate("/diagnosis");

  }


  function handleManualSelection() {

    navigate("/columns");

  }


  /* ==========================================================================
     PAGE
     ========================================================================== */

  return (

    <AppLayout>

      <div className="space-y-6 pb-8">


        {/* ================================================================
            PAGE HEADER
        ================================================================ */}

        <div>

          <div className="mb-1 flex items-center gap-2 text-sm font-medium text-blue-600">

            <span>Step 1 of 9</span>

            <span className="text-slate-300">•</span>

            <span>Data Quality Workflow</span>

          </div>


          <h1 className="text-3xl font-bold tracking-tight text-slate-900">
            Upload Dataset
          </h1>


          <p className="mt-1 text-sm text-slate-500">
            Upload the healthcare dataset that will be analyzed,
            assessed, repaired, and evaluated by the framework.
          </p>

        </div>


        {/* ================================================================
            WORKFLOW
        ================================================================ */}

        <WorkflowProgress current={1} />


        {/* ================================================================
            DATA ACQUISITION INFORMATION
        ================================================================ */}

        <div className="rounded-2xl border border-slate-200 bg-white px-6 py-5 shadow-sm">

          <div className="grid gap-6 md:grid-cols-3">


            {/* DATA SOURCE */}

            <div className="flex items-center gap-4">

              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-blue-50">

                <Database
                  size={21}
                  className="text-blue-600"
                />

              </div>


              <div>

                <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                  Data Source
                </p>

                <p className="mt-0.5 text-sm font-semibold text-slate-900">
                  Uploaded CSV Dataset
                </p>

              </div>

            </div>


            {/* SUPPORTED FORMAT */}

            <div className="flex items-center gap-4">

              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-emerald-50">

                <FileText
                  size={21}
                  className="text-emerald-600"
                />

              </div>


              <div>

                <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                  Supported Format
                </p>

                <p className="mt-0.5 text-sm font-semibold text-slate-900">
                  CSV
                </p>

              </div>

            </div>


            {/* CURRENT STATUS */}

            <div className="flex items-center gap-4">

              <div
                className={`flex h-11 w-11 items-center justify-center rounded-xl ${
                  uploaded
                    ? "bg-emerald-50"
                    : "bg-slate-50"
                }`}
              >

                <CheckCircle2
                  size={21}
                  className={
                    uploaded
                      ? "text-emerald-600"
                      : "text-slate-400"
                  }
                />

              </div>


              <div>

                <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                  Status
                </p>

                <p
                  className={`mt-0.5 text-sm font-semibold ${
                    uploaded
                      ? "text-emerald-600"
                      : "text-slate-500"
                  }`}
                >

                  {uploaded
                    ? "Dataset Uploaded"
                    : "Waiting for Upload"}

                </p>

              </div>

            </div>

          </div>

        </div>


        {/* ================================================================
            UPLOAD SECTION
        ================================================================ */}

        <div className="rounded-2xl border border-slate-200 bg-white p-8 shadow-sm">


          <div className="mb-5">

            <h2 className="text-base font-bold text-slate-900">
              Dataset Upload
            </h2>

            <p className="mt-1 text-xs text-slate-500">
              Select a CSV file to initialize the data-quality
              assessment workflow.
            </p>

          </div>


          {/* ==============================================================
              UPLOAD AREA
          ============================================================== */}

          <div
            onClick={() => inputRef.current?.click()}
            className={`cursor-pointer rounded-2xl border-2 border-dashed p-14 text-center transition ${
              uploaded
                ? "border-emerald-300 bg-emerald-50/40"
                : "border-slate-300 hover:border-blue-600 hover:bg-blue-50"
            }`}
          >

            {!uploaded ? (

              <>

                <Upload
                  size={54}
                  className="mx-auto text-blue-600"
                />


                <h2 className="mt-5 text-xl font-semibold text-slate-900">
                  Click to select a CSV file
                </h2>


                <p className="mt-2 text-sm text-slate-500">
                  Only CSV files are supported.
                </p>


                {file && (

                  <div className="mt-7 inline-flex items-center gap-3 rounded-lg bg-slate-100 px-5 py-3">

                    <FileText
                      size={20}
                      className="text-slate-600"
                    />

                    <span className="text-sm font-medium text-slate-800">
                      {file.name}
                    </span>

                  </div>

                )}

              </>

            ) : (

              <>

                <CheckCircle2
                  size={60}
                  className="mx-auto text-emerald-600"
                />


                <h2 className="mt-5 text-xl font-bold text-emerald-700">
                  Dataset Uploaded Successfully
                </h2>


                <p className="mt-2 text-sm text-slate-500">
                  Your dataset is ready for AI diagnosis
                  or manual column selection.
                </p>


                {file && (

                  <div className="mt-6 inline-flex items-center gap-3 rounded-lg bg-white px-5 py-3 shadow-sm">

                    <FileText
                      size={19}
                      className="text-emerald-600"
                    />

                    <span className="text-sm font-medium text-slate-800">
                      {file.name}
                    </span>

                  </div>

                )}

              </>

            )}

          </div>


          {/* ==============================================================
              FILE INPUT
          ============================================================== */}

          <input
            hidden
            ref={inputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleFileChange}
          />


          {/* ==============================================================
              UPLOAD BUTTON
          ============================================================== */}

          {!uploaded && (

            <button
              type="button"
              onClick={handleUpload}
              disabled={!file || uploading}
              className="mt-6 flex items-center gap-2 rounded-lg bg-blue-600 px-7 py-3 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
            >

              {uploading && (

                <Loader2
                  size={18}
                  className="animate-spin"
                />

              )}


              {uploading
                ? "Uploading Dataset..."
                : "Upload Dataset"}

            </button>

          )}


          {/* ==============================================================
              SUCCESS SUMMARY AND NEXT STEPS
          ============================================================== */}

          {uploaded && file && (

            <div className="mt-6 space-y-5">


              {/* SUCCESS INFORMATION */}

              <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-5">

                <p className="text-[11px] font-semibold uppercase tracking-wide text-emerald-700">
                  Uploaded Dataset
                </p>


                <p className="mt-1 text-sm font-semibold text-slate-900">
                  {file.name}
                </p>


                <p className="mt-1 text-xs text-slate-500">
                  Successfully loaded and ready for the next layer.
                </p>

              </div>


              {/* NEXT STEP */}

              <div>

                <h3 className="text-base font-bold text-slate-900">
                  Choose Your Next Step
                </h3>

                <p className="mt-1 text-xs leading-5 text-slate-500">
                  You can use AI to analyze the complete dataset
                  or continue with the existing manual workflow.
                </p>

              </div>


              {/* NAVIGATION OPTIONS */}

              <div className="grid gap-4 md:grid-cols-2">


                {/* AI DATASET DIAGNOSIS */}

                <div className="rounded-xl border border-blue-200 bg-blue-50/40 p-5">

                  <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-blue-100">

                    <BrainCircuit
                      size={22}
                      className="text-blue-700"
                    />

                  </div>


                  <h3 className="mt-4 text-sm font-bold text-slate-900">
                    AI Dataset Diagnosis
                  </h3>


                  <p className="mt-2 min-h-[60px] text-xs leading-5 text-slate-600">
                    Analyze all dataset columns, discover applicable
                    taxonomies, identify potential quality issues,
                    and receive AI-generated recommendations.
                  </p>


                  <button
                    type="button"
                    onClick={handleStartDiagnosis}
                    className="mt-5 flex w-full items-center justify-center gap-2 rounded-lg bg-blue-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-blue-700"
                  >

                    Start AI Diagnosis

                    <ArrowRight size={16} />

                  </button>

                </div>


                {/* MANUAL COLUMN SELECTION */}

                <div className="rounded-xl border border-slate-200 bg-white p-5">

                  <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-slate-100">

                    <Columns3
                      size={22}
                      className="text-slate-700"
                    />

                  </div>


                  <h3 className="mt-4 text-sm font-bold text-slate-900">
                    Manual Column Selection
                  </h3>


                  <p className="mt-2 min-h-[60px] text-xs leading-5 text-slate-600">
                    Select a specific column and taxonomy yourself
                    using the existing quality-assessment workflow.
                  </p>


                  <button
                    type="button"
                    onClick={handleManualSelection}
                    className="mt-5 flex w-full items-center justify-center gap-2 rounded-lg border border-slate-300 bg-white px-5 py-3 text-sm font-semibold text-slate-700 transition hover:bg-slate-50"
                  >

                    Continue Manually

                    <ArrowRight size={16} />

                  </button>

                </div>

              </div>

            </div>

          )}

        </div>

      </div>

    </AppLayout>

  );

}
