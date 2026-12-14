import api from "./api";

export async function getColumns() {
  const response = await api.get("/api/columns/");

  return response.data;
}

export async function selectColumn(column: string) {
  const response = await api.post("/api/columns/select", {
    column_name: column,
  });

  return response.data;
}

export async function getDatasetPreview() {
  const response = await api.get("/api/columns/preview");
  return response.data as {
    columns: string[];
    rows: (string | number | boolean | null)[][];
    indices: (string | number)[];
    total_rows: number;
  };
}
