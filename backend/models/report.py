from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class Report:
    """
    Represents one repair-operation report.

    Each column repair is represented as an independent
    report entry within the aggregated repair session.
    """

    dataset_name: str

    total_rows: int

    total_columns: int

    selected_column: Optional[str]

    clinical_entity: Optional[str]

    taxonomy: Optional[str]

    repair_method: Optional[str]

    execution_mode: Optional[str]

    confidence: float

    repaired_count: int

    repair_status: str

    reasoning: Optional[str]

    recommendation: Optional[str]

    metadata: dict[str, Any]

    # Sequential repair tracking
    operation_id: Optional[str] = None

    affected_rows_count: int = 0

    affected_rate: float = 0.0

    execution_time_seconds: float = 0.0

    timestamp: Optional[str] = None

    before_value: Any = None

    after_value: Any = None