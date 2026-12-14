from fastapi import APIRouter

from backend.services.profiling_service import ProfilingService


router = APIRouter()


@router.post("/")
def profile_dataset():
    """
    Generate profiling information for the currently
    uploaded dataset.
    """

    return ProfilingService.profile_dataset()