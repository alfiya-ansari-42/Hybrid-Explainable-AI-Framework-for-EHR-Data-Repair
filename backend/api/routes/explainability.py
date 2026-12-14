from dataclasses import asdict

from fastapi import APIRouter, HTTPException

from backend.services.explainability_service import (
    ExplainabilityService,
)


router = APIRouter()


@router.get("/")
def get_explainability():
    """
    Generate explainability information for all
    completed repair operations in the current session.
    """

    try:
        result = (
            ExplainabilityService
            .generate_explanation()
        )

        # ---------------------------------
        # Aggregated Explainability Response
        # ---------------------------------

        if (
            isinstance(result, dict)
            and "explanations" in result
        ):
            return {
                "total_operations": (
                    result["total_operations"]
                ),
                "explanations": [
                    asdict(explanation)
                    for explanation
                    in result["explanations"]
                ],
            }

        # ---------------------------------
        # Single Explanation Fallback
        # ---------------------------------

        return asdict(result)

    # ---------------------------------
    # Expected Service Errors
    # ---------------------------------

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )

    # ---------------------------------
    # Unexpected Errors
    # ---------------------------------

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )