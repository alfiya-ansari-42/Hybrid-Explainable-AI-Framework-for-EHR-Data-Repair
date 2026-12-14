from fastapi import APIRouter

from backend.api.schemas.execution import ExecutionRequest
from backend.services.execution_service import ExecutionService


router = APIRouter()


@router.post("/")
def set_execution_mode(
    request: ExecutionRequest,
):
    """
    Set the execution mode for the currently selected
    repair operation.

    Supported execution modes:

        Human-in-the-Loop
            The downstream Hybrid Repair workflow generates
            a repair proposal and waits for the user's decision.

        Fully Automatic
            The downstream Hybrid Repair workflow can execute
            the repair without requiring human approval.

        Direct Automated Resolution
            Uses the existing dedicated direct-resolution
            workflow for supported taxonomies.

    Execution-mode normalization and validation are handled
    by ExecutionService. This route intentionally does not
    duplicate that logic or introduce a separate method-
    recommendation layer.
    """

    return ExecutionService.set_execution_mode(
        request.execution_mode
    )