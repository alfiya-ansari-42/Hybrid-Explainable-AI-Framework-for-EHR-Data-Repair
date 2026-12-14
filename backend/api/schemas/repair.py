from typing import Any, List, Optional

from pydantic import BaseModel


class RowModification(BaseModel):
    row_index: Any
    new_value: Any


class RepairRequest(BaseModel):
    """
    Request model for generating a repair proposal.
    """

    method: Optional[str] = None
    column: Optional[str] = None


class RepairResponse(BaseModel):
    """
    Generic response model for repair execution.
    """

    success: bool = True
    status: str
    message: Optional[str] = None
    operation_id: Optional[str] = None

    selected_column: Optional[str] = None
    taxonomy: Optional[str] = None
    repair_method: Optional[str] = None
    execution_mode: Optional[str] = None

    confidence: float = 0.0

    total_rows: int = 0
    affected_rows_count: int = 0
    repaired_count: int = 0
    affected_rate: float = 0.0

    reasoning: Optional[str] = None
    recommendation: Optional[str] = None

    metadata: dict[str, Any] = {}


class LegacyReviewRequest(BaseModel):
    """
    Backward-compatible repair review request.

    Supports both the older repairs[] format and the newer
    row_indices / new_value format.
    """

    decision: str

    repairs: Optional[List[RowModification]] = None

    new_value: Any | None = None

    reason: str | None = None
    additional_information: str | None = None
    updated_prompt: str | None = None

    row_index: Any | None = None
    row_indices: List[Any] | None = None

    proposal_id: str | None = None
    comment: str | None = None

    def to_review_request(self):
        """
        Convert the legacy request into the current ReviewRequest model.
        """

        from backend.api.schemas.review_request import ReviewRequest

        row_indices = self.row_indices
        new_value = self.new_value

        if self.repairs:
            row_indices = [
                repair.row_index
                for repair in self.repairs
            ]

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
        )