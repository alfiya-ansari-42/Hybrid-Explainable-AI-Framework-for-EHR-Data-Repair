from pydantic import BaseModel


class ColumnSelectionRequest(BaseModel):
    column_name: str