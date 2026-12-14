
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.api.schemas.review_request import ReviewRequest
from backend.core.state import app_state
from backend.services.repair_service import RepairService


router = APIRouter(tags=["Repair"])


class RepairRequest(BaseModel):
    method: Optional[str] = None
    column: Optional[str] = None


class RowModification(BaseModel):
    row_index: Any
    new_value: Any


class LegacyReviewRequest(BaseModel):
    decision: str
    repairs: Optional[list[RowModification]] = None
    new_value: Any | None = None
    reason: str | None = None
    additional_information: str | None = None
    updated_prompt: str | None = None
    row_index: Any | None = None
    row_indices: list[Any] | None = None
    proposal_id: str | None = None
    comment: str | None = None
    repair_strategy: Literal[
        "mean",
        "median",
        "custom",
        "knn",
    ] | None = None

    def to_review_request(self) -> ReviewRequest:
        row_indices = self.row_indices
        new_value = self.new_value

        if self.repairs:
            row_indices = [r.row_index for r in self.repairs]
            if new_value is None:
                new_value = self.repairs[0].new_value

        return ReviewRequest(
            decision=self.decision.lower(),
            new_value=new_value,
            reason=self.reason,
            additional_information=self.additional_information,
            updated_prompt=self.updated_prompt,
            row_index=self.row_index,
            row_indices=row_indices,
            proposal_id=self.proposal_id,
            comment=self.comment,
            repair_strategy=self.repair_strategy,
        )


@router.post("/execute", response_model=Dict[str, Any])
def execute_repair(request: Optional[RepairRequest] = None):
    """Generate the selected repair/proposal."""
    try:
        if request is not None and request.column:
            app_state.selected_column = request.column

        # Layer 3 remains the authority for repair-method selection.
        # Layer 4 execution mode is already stored in app_state and is
        # interpreted by RepairService. Do not introduce a second method
        # recommendation/dispatch decision here.
        result = RepairService.repair()

        # Keep the selected execution mode visible at the API boundary so
        # the frontend and downstream explainability/audit/report layers can
        # retain the same context for both HITL and Fully Automatic runs.
        if isinstance(result, dict):
            result.setdefault(
                "execution_mode",
                RepairService._execution_mode(),
            )

        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to execute repair: {exc}",
        ) from exc


@router.get("/pending", response_model=Dict[str, Any])
def get_pending_repair():
    try:
        return RepairService._medical_review_payload()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve pending repair: {exc}",
        ) from exc


@router.post("/review", response_model=Dict[str, Any])
def review_repair(request: ReviewRequest):
    try:
        result = RepairService.review(request)

        # Review is the commit/decision boundary for Human-in-the-Loop.
        # Preserve the canonical mode in the response without changing the
        # existing review contract or repair implementation.
        if isinstance(result, dict):
            result.setdefault(
                "execution_mode",
                RepairService._execution_mode(),
            )

        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to process repair review: {exc}",
        ) from exc


@router.post("/accept", response_model=Dict[str, Any])
def accept_repair():
    return review_repair(ReviewRequest(decision="approve"))


@router.post("/modify", response_model=Dict[str, Any])
def modify_repair(request: LegacyReviewRequest):
    return review_repair(request.to_review_request())


@router.post("/reject", response_model=Dict[str, Any])
def reject_repair():
    return review_repair(ReviewRequest(decision="reject"))


@router.get("/explainability", response_model=Dict[str, Any])
def repair_explainability():
    assessment = getattr(app_state, "assessment", None)
    result = getattr(app_state, "repair_result", None)
    metadata = getattr(result, "metadata", {}) or {}
    return {
        "success": True,
        "execution_mode": RepairService._execution_mode(),
        "selected_column": getattr(
            assessment,
            "column_name",
            getattr(app_state, "selected_column", None),
        ),
        "reasoning": getattr(result, "reasoning", None)
        or getattr(assessment, "reasoning", None),
        "recommendation": getattr(result, "recommendation", None)
        or getattr(assessment, "recommendation", None),
        "evidence": metadata.get(
            "evidence",
            metadata.get("supporting_evidence", []),
        ),
        "metadata": metadata,
    }


@router.get("/audit", response_model=Dict[str, Any])
def repair_audit():
    return {
        "success": True,
        "execution_mode": RepairService._execution_mode(),
        "operations": getattr(app_state, "repair_operations", []) or [],
        "repair_history": getattr(app_state, "repair_history", []) or [],
    }


@router.get("/report", response_model=Dict[str, Any])
def repair_report():
    result = getattr(app_state, "repair_result", None)
    return {
        "success": True,
        "execution_mode": RepairService._execution_mode(),
        "repair_result": result.summary() if result is not None else None,
    }


@router.post("/reset", response_model=Dict[str, Any])
def reset_repair():
    RepairService._clear_medical_pending_proposal()
    assessment = getattr(app_state, "assessment", None)
    if assessment is not None and isinstance(
        getattr(assessment, "metadata", None),
        dict,
    ):
        assessment.metadata["medical_llm_attempt"] = 0
        assessment.metadata["medical_llm_attempts_used"] = 0
        assessment.metadata.pop("medical_llm_retry_reason", None)
        assessment.metadata.pop("additional_information", None)
        assessment.metadata.pop("updated_prompt", None)

    return {
        "success": True,
        "status": "reset",
        "message": "Repair review state has been reset.",
    }
