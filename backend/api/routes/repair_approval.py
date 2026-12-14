from fastapi import APIRouter

from backend.services.repair_service import RepairService


router = APIRouter()


@router.post("/")
def approve_repair():
    """
    Approve and execute the currently pending repair proposal.

    The RepairService is responsible for:
    - validating that a proposal exists;
    - ensuring the proposal was approved;
    - applying the approved value;
    - preserving the original value when repair_failed;
    - completing the repair operation.
    """

    return RepairService.execute_repair()