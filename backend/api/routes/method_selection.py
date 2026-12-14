from fastapi import APIRouter

from backend.services.method_selection_service import (
    MethodSelectionService,
)


router = APIRouter()


@router.post("/")
def method_selection():
    """
    Run LLM-based method selection for the currently
    selected column and detected quality issue.
    """

    return MethodSelectionService.run()