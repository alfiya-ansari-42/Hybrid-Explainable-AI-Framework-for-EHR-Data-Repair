"""
Assessment Result

Represents the outcome of the LLM assessment for a
selected EHR column.
"""

from dataclasses import dataclass, field
from typing import Any, Dict

from modules.common.clinical_entity import ClinicalEntity
from modules.common.taxonomy import Taxonomy
from modules.common.repair_method import RepairMethod


@dataclass
class AssessmentResult:
    """
    Stores the assessment produced by the LLM.
    """

    column_name: str

    clinical_entity: ClinicalEntity

    detected_taxonomy: Taxonomy

    recommended_method: RepairMethod

    confidence: float

    reasoning: str

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )

    @property
    def is_high_confidence(self) -> bool:
        """
        Returns True if confidence is >= 0.80.
        """

        return self.confidence >= 0.80

    def summary(self) -> dict:
        """
        Return the assessment as a dictionary.
        """

        return {
            "column_name": self.column_name,
            "clinical_entity": self.clinical_entity.value,
            "taxonomy": self.detected_taxonomy.value,
            "recommended_method": self.recommended_method.value,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "metadata": self.metadata,
        }

    def __str__(self) -> str:

        return (
            f"AssessmentResult("
            f"column='{self.column_name}', "
            f"entity='{self.clinical_entity.value}', "
            f"taxonomy='{self.detected_taxonomy.value}', "
            f"method='{self.recommended_method.value}', "
            f"confidence={self.confidence:.2f})"
        )