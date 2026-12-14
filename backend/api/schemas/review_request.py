
from typing import Any, Literal

from pydantic import BaseModel


class ReviewRequest(BaseModel):
    """
    Request model for Human-in-the-Loop and medical LLM repair review.

    Supported decisions:
    - approve: accept the current proposal and apply it.
    - modify: provide a user-approved/manual value and apply it.
    - reject: reject the current proposal without applying it.
    - retry: request another LLM suggestion.
    """

    decision: Literal[
        "approve",
        "modify",
        "reject",
        "keep_nan",
        "retry",
        "batch",
    ]

    # Human-in-the-Loop / manual value
    new_value: Any | None = None

    # LLM retry / review feedback
    reason: str | None = None
    additional_information: str | None = None
    updated_prompt: str | None = None

    # Optional row / proposal identification
    row_index: Any | None = None
    row_indices: list[Any] | None = None
    proposal_id: str | None = None

    # Backward-compatible grouped modifications.
    repairs: list[dict[str, Any]] | None = None

    # Atomic grouped Human-in-the-Loop review.
    review_groups: list[dict[str, Any]] | None = None

    # Optional reviewer comment
    comment: str | None = None

    # Statistical Anomaly repair strategy. KNN selects its neighbour count
    # automatically from held-out validation; the client never supplies K.
    repair_strategy: Literal[
        "mean",
        "median",
        "custom",
        "knn",
    ] | None = None
