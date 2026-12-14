import api from "./api";

export async function getAuditLog() {
  const response = await api.get("/api/audit/");

  return response.data;
}