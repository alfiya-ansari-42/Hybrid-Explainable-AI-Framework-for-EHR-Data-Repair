from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RepairOperation:
    """
    Represents one repair operation performed during the
    current sequential repair workflow.

    A repair operation keeps the complete context required
    for review, audit, explainability, and reporting.
    """

    operation_id: str

    column: Optional[str] = None

    taxonomy: Optional[str] = None

    repair_method: Optional[str] = None

    execution_mode: Optional[str] = None

    status: str = "pending"

    confidence: float = 0.0

    reasoning: Optional[str] = None

    recommendation: Optional[str] = None

    # Number of rows detected as affected by this operation.
    affected_rows_count: int = 0

    # Total rows considered during this operation.
    total_rows: int = 0

    # Affected rows / total rows.
    affected_rate: float = 0.0

    repaired_count: int = 0

    # Individual row-level changes.
    changes: List[Dict[str, Any]] = field(
        default_factory=list
    )

    # Original values before repair.
    before_values: Dict[str, Any] = field(
        default_factory=dict
    )

    # Values produced by the repair.
    after_values: Dict[str, Any] = field(
        default_factory=dict
    )

    execution_time_seconds: Optional[float] = None

    timestamp: Optional[str] = None

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )

    # Human-review information.
    review_status: Optional[str] = None

    reviewed_by: Optional[str] = None

    review_timestamp: Optional[str] = None

    review_comment: Optional[str] = None

    def calculate_affected_rate(self) -> float:
        """Calculate and store the percentage of affected rows."""

        if self.total_rows <= 0:
            self.affected_rate = 0.0
        else:
            self.affected_rate = (
                self.affected_rows_count / self.total_rows
            )

        return self.affected_rate

    def to_dict(self) -> Dict[str, Any]:
        """Return the repair operation as a serializable dictionary."""

        return {
            "operation_id": self.operation_id,
            "column": self.column,
            "taxonomy": self.taxonomy,
            "repair_method": self.repair_method,
            "execution_mode": self.execution_mode,
            "status": self.status,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "recommendation": self.recommendation,
            "affected_rows_count": self.affected_rows_count,
            "total_rows": self.total_rows,
            "affected_rate": self.affected_rate,
            "repaired_count": self.repaired_count,
            "changes": self.changes,
            "before_values": self.before_values,
            "after_values": self.after_values,
            "execution_time_seconds": self.execution_time_seconds,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "review_status": self.review_status,
            "reviewed_by": self.reviewed_by,
            "review_timestamp": self.review_timestamp,
            "review_comment": self.review_comment,
        }