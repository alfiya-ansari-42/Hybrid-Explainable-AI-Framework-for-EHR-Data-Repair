
import api from "./api";

/**
 * Generate profiling information for the currently
 * uploaded dataset.
 *
 * The backend uses POST because profiling updates
 * the current application dataset state.
 */
export async function getProfiling() {
  const response = await api.post("/api/profiling/");

  return response.data;
}
