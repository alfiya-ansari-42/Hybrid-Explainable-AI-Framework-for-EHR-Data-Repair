"""
Repair Method Enumeration

Defines the repair strategies supported by the
Hybrid Explainable AI Framework.
"""

from enum import Enum


class RepairMethod(Enum):
    """
    Supported repair methods.
    """

    RULE_BASED = "Rule-Based Repair"

    STATISTICAL = "Statistical Repair"

    LLM_BASED = "LLM-Based Repair"

    UNKNOWN = "Unknown"

    @classmethod
    def values(cls):
        """
        Return all repair method values.
        """
        return [method.value for method in cls]

    @classmethod
    def has_value(cls, value: str) -> bool:
        """
        Check whether a value exists in the enumeration.
        """
        return value in cls.values()

    def __str__(self):
        return self.value