import { useEffect, useState } from "react";

import AppLayout from "@/components/layout/AppLayout";
import { getProfiling } from "@/services/profilingService";

interface ProfilingData {
  rows?: number;
  columns?: number;
  duplicate_rows?: number;
  column_types?: Record<string, unknown>;
}

export default function Profiling() {
  const [
    profile,
    setProfile,
  ] = useState<ProfilingData | null>(
    null
  );

  const [
    loading,
    setLoading,
  ] = useState(true);

  const [
    error,
    setError,
  ] = useState("");

  useEffect(() => {
    void loadProfile();
  }, []);

  async function loadProfile() {
    try {
      setLoading(true);
      setError("");

      const data =
        await getProfiling();

      console.log(
        "Profiling response:",
        data
      );

      setProfile(
        data ?? null
      );
    } catch (err) {
      console.error(
        "Profiling loading failed:",
        err
      );

      setError(
        "Unable to load profiling information."
      );

      setProfile(null);
    } finally {
      setLoading(false);
    }
  }

  if (loading) {
    return (
      <AppLayout>
        <div className="space-y-6">
          <div>
            <h1 className="text-3xl font-bold text-slate-900">
              Data Profiling
            </h1>

            <p className="mt-1 text-sm text-slate-500">
              Dataset quality overview
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-10 text-center shadow-sm">
            <p className="text-sm text-slate-500">
              Loading profiling...
            </p>
          </div>
        </div>
      </AppLayout>
    );
  }

  if (error || !profile) {
    return (
      <AppLayout>
        <div className="space-y-6">

          <div>
            <h1 className="text-3xl font-bold text-slate-900">
              Data Profiling
            </h1>

            <p className="mt-1 text-sm text-slate-500">
              Dataset quality overview
            </p>
          </div>

          <div className="rounded-xl border border-red-200 bg-red-50 p-6">
            <h2 className="font-semibold text-red-700">
              Unable to Load Profiling
            </h2>

            <p className="mt-1 text-sm text-red-600">
              {error ||
                "No profiling information is available."}
            </p>

            <button
              type="button"
              onClick={() =>
                void loadProfile()
              }
              className="mt-4 rounded-lg border border-red-300 bg-white px-4 py-2 text-sm font-medium text-red-700 hover:bg-red-50"
            >
              Retry
            </button>
          </div>

        </div>
      </AppLayout>
    );
  }

  const columnTypes =
    profile.column_types ??
    {};

  return (
    <AppLayout>
      <div className="space-y-6">

        {/* ================================================================
            PAGE HEADER
        ================================================================ */}

        <div>
          <h1 className="text-3xl font-bold text-slate-900">
            Data Profiling
          </h1>

          <p className="mt-1 text-sm text-slate-500">
            Dataset quality overview
          </p>
        </div>

        {/* ================================================================
            SUMMARY
        ================================================================ */}

        <div className="grid grid-cols-1 gap-6 md:grid-cols-3">

          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <p className="text-sm text-slate-500">
              Rows
            </p>

            <h2 className="mt-2 text-3xl font-bold text-slate-900">
              {profile.rows ??
                0}
            </h2>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <p className="text-sm text-slate-500">
              Columns
            </p>

            <h2 className="mt-2 text-3xl font-bold text-slate-900">
              {profile.columns ??
                0}
            </h2>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <p className="text-sm text-slate-500">
              Duplicate Rows
            </p>

            <h2 className="mt-2 text-3xl font-bold text-slate-900">
              {profile.duplicate_rows ??
                0}
            </h2>
          </div>

        </div>

        {/* ================================================================
            COLUMN INFORMATION
        ================================================================ */}

        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">

          <h2 className="mb-4 text-xl font-semibold text-slate-900">
            Columns
          </h2>

          {Object.keys(
            columnTypes
          ).length > 0 ? (
            <div className="overflow-x-auto">

              <table className="w-full">

                <thead>
                  <tr className="border-b border-slate-200">

                    <th className="py-3 text-left text-sm font-semibold text-slate-700">
                      Column
                    </th>

                    <th className="py-3 text-left text-sm font-semibold text-slate-700">
                      Data Type
                    </th>

                  </tr>
                </thead>

                <tbody>

                  {Object.entries(
                    columnTypes
                  ).map(
                    (
                      [
                        name,
                        type,
                      ]
                    ) => (
                      <tr
                        key={name}
                        className="border-b border-slate-100"
                      >

                        <td className="py-3 text-sm text-slate-800">
                          {name}
                        </td>

                        <td className="py-3 text-sm text-slate-600">
                          {String(
                            type
                          )}
                        </td>

                      </tr>
                    )
                  )}

                </tbody>

              </table>

            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50 p-5 text-sm text-slate-500">
              No column profiling information is available.
            </div>
          )}

        </div>

      </div>
    </AppLayout>
  );
}