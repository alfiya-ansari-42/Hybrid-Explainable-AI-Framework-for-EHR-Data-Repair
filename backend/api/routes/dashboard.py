from fastapi import APIRouter

from backend.services.dashboard_service import DashboardService


router = APIRouter(
    prefix="/api/dashboard",
    tags=["Dashboard"],
)


@router.get("/")
def get_dashboard():
    """
    Return high-level information about the current
    repair session.
    """

    return DashboardService.get_dashboard()