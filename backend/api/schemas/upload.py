from pydantic import BaseModel
from typing import List, Dict, Any


class UploadResponse(BaseModel):
    rows: int
    columns: int
    column_names: List[str]
    missing_values: Dict[str, int]
    duplicate_rows: int
    preview: List[Dict[str, Any]]
    message: str