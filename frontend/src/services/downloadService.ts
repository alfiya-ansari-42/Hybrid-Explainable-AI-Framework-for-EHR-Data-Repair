import api from "./api";

/* ==========================================================================
   REPAIRED DATASET
   ========================================================================== */

export async function downloadRepairedDataset() {
  window.open(
    `${api.defaults.baseURL}/api/download/repaired-dataset`,
    "_blank"
  );
}

/* ==========================================================================
   AUDIT LOG
   ========================================================================== */

export async function downloadAuditLog() {
  window.open(
    `${api.defaults.baseURL}/api/download/audit-log`,
    "_blank"
  );
}