from typing import Any, Dict, Optional

from fastapi import APIRouter
from pydantic import BaseModel

from backend.services.direct_resolution_service import (
    DirectResolutionService,
)


router = APIRouter(
    tags=["Direct Automated Resolution"]
)


# ============================================================
# REQUEST MODELS
# ============================================================

class PlaceholderResolutionRequest(BaseModel):
    """
    Request for resolving Placeholder Values.

    Supported strategies depend on the selected column type:

        Numerical:
            - mean
            - median
            - custom

        Categorical:
            - mode
            - custom
    """

    strategy: str
    custom_value: Optional[Any] = None


# ============================================================
# WORKFLOW INFORMATION
# ============================================================

@router.get(
    "/",
    response_model=Dict[str, Any],
)
def get_direct_resolution_context():
    """
    Return the DAR workflow context for the selected taxonomy.

    This endpoint is used by the frontend to determine which
    direct-resolution interface should be displayed.
    """

    taxonomy = DirectResolutionService._taxonomy()

    if taxonomy == (
        DirectResolutionService.PLACEHOLDER_TAXONOMY
    ):
        return (
            DirectResolutionService
            .get_placeholder_options()
        )

    if taxonomy == (
        DirectResolutionService.DUPLICATE_TAXONOMY
    ):
        return (
            DirectResolutionService
            .get_duplicate_information()
        )

    # Let the service perform the standard context validation
    # and return its normal HTTP error for unsupported taxonomies.
    DirectResolutionService._validate_context()

    return {
        "success": True,
        "taxonomy": taxonomy,
        "message": (
            "Direct Automated Resolution is available "
            "for Placeholder Values and Duplicate Records."
        ),
    }


# ============================================================
# PLACEHOLDER OPTIONS
# ============================================================

@router.get(
    "/placeholder-options",
    response_model=Dict[str, Any],
)
def get_placeholder_options():
    """
    Return available Placeholder Values DAR options.

    Numerical columns:
        - Mean
        - Median
        - Custom Value

    Categorical/text columns:
        - Mode
        - Custom Value
    """

    return (
        DirectResolutionService
        .get_placeholder_options()
    )


# ============================================================
# PLACEHOLDER RESOLUTION
# ============================================================

@router.post(
    "/placeholder",
    response_model=Dict[str, Any],
)
def resolve_placeholders(
    request: PlaceholderResolutionRequest,
):
    """
    Resolve Placeholder Values using the selected strategy.

    The actual repair is performed by
    DirectResolutionService.
    """

    return (
        DirectResolutionService
        .resolve_placeholders(
            strategy=request.strategy,
            custom_value=request.custom_value,
        )
    )


# ============================================================
# DUPLICATE INFORMATION
# ============================================================

@router.get(
    "/duplicates",
    response_model=Dict[str, Any],
)
def get_duplicate_information():
    """
    Return duplicate-record information required by
    the Direct Automated Resolution UI.
    """

    return (
        DirectResolutionService
        .get_duplicate_information()
    )


# ============================================================
# CLEAR DUPLICATE RECORDS
# ============================================================

@router.post(
    "/duplicates/clear",
    response_model=Dict[str, Any],
)
def clear_duplicates():
    """
    Remove duplicate records while retaining the first
    occurrence of each exact duplicate.
    """

    return (
        DirectResolutionService
        .clear_duplicates()
    )
