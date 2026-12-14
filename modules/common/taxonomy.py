"""
Taxonomy Enumeration

Defines the supported data quality issue categories
used throughout the Hybrid Explainable AI Framework.
"""

from enum import Enum


class Taxonomy(Enum):
    """
    Supported data quality taxonomies.

    The framework uses exactly seven error taxonomies:

    1. Placeholder Values
    2. Duplicate Records
    3. Statistical Anomalies
    4. Implausible Values
    5. Temporal Inconsistencies
    6. Unit Inconsistencies
    7. Semantic & Contextual Inconsistencies

    Missing Values is intentionally not included.
    Unknown is intentionally not included because the system
    now requires the user to explicitly select one of the
    seven supported taxonomies.
    """

    PLACEHOLDER_VALUES = "Placeholder Values"

    DUPLICATE_RECORDS = "Duplicate Records"

    STATISTICAL_ANOMALIES = "Statistical Anomalies"

    IMPLAUSIBLE_VALUES = "Implausible Values"

    TEMPORAL_INCONSISTENCIES = "Temporal Inconsistencies"

    UNIT_INCONSISTENCIES = "Unit Inconsistencies"

    SEMANTIC_CONTEXTUAL_INCONSISTENCIES = (
        "Semantic & Contextual Inconsistencies"
    )

    @classmethod
    def values(cls):
        """
        Return all supported taxonomy values.
        """
        return [
            taxonomy.value
            for taxonomy in cls
        ]

    @classmethod
    def has_value(cls, value: str) -> bool:
        """
        Check whether a value exists in the supported
        taxonomy enumeration.
        """
        return value in cls.values()

    def __str__(self):
        return self.value