"""
Decision Trace

Stores the complete explainability trail for a repair
decision made by the framework.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict

from modules.common.clinical_entity import ClinicalEntity
from modules.common.taxonomy import Taxonomy
from modules.common.repair_method import RepairMethod


@dataclass
class DecisionTrace:
    """
    Represents the end-to-end decision process for
    repairing a single EHR column.
    """

    column_name: str

    clinical_entity: ClinicalEntity

    detected_taxonomy: Taxonomy

    recommended_method: RepairMethod

    execution_mode: str

    confidence: float

    reasoning: str

    repair_applied: bool

    repair_successful: bool

    timestamp: datetime = field(
        default_factory=datetime.now
    )

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )

    def summary(self) -> dict:
        """
        Return the decision trace as a dictionary.
        """

        return {
            "timestamp": self.timestamp.isoformat(),
            "column_name": self.column_name,
            "clinical_entity": self.clinical_entity.value,
            "detected_taxonomy": self.detected_taxonomy.value,
            "recommended_method": self.recommended_method.value,
            "execution_mode": self.execution_mode,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "repair_applied": self.repair_applied,
            "repair_successful": self.repair_successful,
            "metadata": self.metadata,
        }

    def __str__(self) -> str:

        return (
            f"DecisionTrace("
            f"column='{self.column_name}', "
            f"entity='{self.clinical_entity.value}', "
            f"taxonomy='{self.detected_taxonomy.value}', "
            f"method='{self.recommended_method.value}', "
            f"mode='{self.execution_mode}', "
            f"applied={self.repair_applied}, "
            f"success={self.repair_successful})"
        )