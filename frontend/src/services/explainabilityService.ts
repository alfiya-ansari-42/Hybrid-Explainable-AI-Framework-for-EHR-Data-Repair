import api from "./api";

export async function getExplainability() {
  const response = await api.get("/api/explainability/");

  return response.data;
}