from fastapi import APIRouter

from backend.api.schemas.assessment import AssessmentRequest
from backend.services.assessment_service import (
    AssessmentService,
)


router = APIRouter()


@router.post("/")
def assess_dataset(request: AssessmentRequest):
    """
    Run quality assessment using the taxonomy explicitly
    selected by the user.

    The frontend provides:
    - selected_taxonomy
    - related_columns
    - unit_column (when applicable)
    - combined_value_unit (when applicable)

    The backend passes these selections to the assessment
    service instead of asking the system/LLM to determine
    the taxonomy.
    """

    return AssessmentService.assess_dataset(
        request
    )