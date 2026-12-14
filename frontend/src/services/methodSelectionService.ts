import api from "./api";

export async function getMethodRecommendation() {
  const response = await api.post("/api/method-selection/");

  return response.data;
}