from dataclasses import dataclass
from typing import Any


@dataclass
class Explainability:
    selected_column: str

    clinical_entity: str

    detected_taxonomy: str

    recommended_method: str

    confidence: float

    execution_mode: str

    repair_status: str

    reasoning: str

    recommendation: str

    metadata: dict[str, Any]

    # Sequential repair session information
    operation_id: str | None = None

    repaired_count: int = 0

    total_rows: int = 0

    affected_rows_count: int = 0

    affected_rate: float = 0.0

    before_value: Any = None

    after_value: Any = None

    execution_time_seconds: float = 0.0

    timestamp: str | None = None