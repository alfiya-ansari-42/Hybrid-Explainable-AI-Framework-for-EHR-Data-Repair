from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class AuditEntry:
    """
    Represents one audit event in the repair session.

    Each repair operation and each human-review decision
    is stored as an independent audit entry.
    """

    timestamp: str

    column: Optional[str]

    clinical_entity: Optional[str]

    taxonomy: Optional[str]

    repair_method: Optional[str]

    execution_mode: Optional[str]

    confidence: float

    repaired_count: int

    status: str

    reasoning: Optional[str]

    recommendation: Optional[str]

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )

    # Sequential repair tracking
    operation_id: Optional[str] = None

    total_rows: int = 0

    affected_rows_count: int = 0

    affected_rate: float = 0.0

    execution_time_seconds: Optional[float] = None

    before_value: Any = None

    after_value: Any = None