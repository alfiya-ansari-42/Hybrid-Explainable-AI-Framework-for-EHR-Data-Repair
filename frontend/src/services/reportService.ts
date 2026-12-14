import api from "./api";

export async function getReport() {
  const response = await api.get("/api/reports/");

  return response.data;
}