"""
Repair Result

Represents the outcome of a repair operation.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import pandas as pd

from modules.common.repair_method import RepairMethod


@dataclass
class RepairResult:
    """
    Stores the result of a repair operation.
    """

    success: bool

    repaired_dataframe: pd.DataFrame

    repaired_count: int

    repair_method: Optional[RepairMethod]

    confidence: float

    reasoning: str

    recommendation: str

    message: str

    before_value: Any = None

    after_value: Any = None

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )

    @property
    def has_changes(self) -> bool:
        """
        Returns True if at least one value was repaired.
        """

        return self.repaired_count > 0

    def summary(self) -> dict:
        """
        Return the repair result as a dictionary.
        """

        return {
            "success": self.success,
            "repair_method": (
                self.repair_method.value
                if self.repair_method
                else None
            ),
            "confidence": self.confidence,
            "repaired_count": self.repaired_count,
            "message": self.message,
            "reasoning": self.reasoning,
            "recommendation": self.recommendation,
            "before_value": self.before_value,
            "after_value": self.after_value,
            "metadata": self.metadata,
        }

    def __str__(self) -> str:

        method = (
            self.repair_method.value
            if self.repair_method
            else "None"
        )

        return (
            f"RepairResult("
            f"success={self.success}, "
            f"method='{method}', "
            f"repaired_count={self.repaired_count}, "
            f"confidence={self.confidence:.2f})"
        )