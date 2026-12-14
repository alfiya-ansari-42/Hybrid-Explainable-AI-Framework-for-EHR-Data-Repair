from fastapi import APIRouter

from backend.api.schemas.column import ColumnSelectionRequest
from backend.services.column_service import ColumnService


router = APIRouter()


@router.get("/")
def get_columns():
    """
    Return all available columns from the currently
    uploaded dataset.
    """

    return ColumnService.get_columns()


@router.get("/preview")
def get_dataset_preview():
    """Read-only preview of the first 10 rows of the current dataset."""
    return ColumnService.get_dataset_preview()


@router.post("/select")
def select_column(
    request: ColumnSelectionRequest,
):
    """
    Select one column for the current repair operation.
    """

    return ColumnService.select_column(
        request.column_name
    )