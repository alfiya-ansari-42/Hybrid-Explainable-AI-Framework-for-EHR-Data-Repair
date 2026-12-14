"""
Clinical Constants

Contains framework-wide constants used for
validation, profiling, repair, and explainability.
"""


class ClinicalConstants:
    """
    Centralized constants for the Hybrid Explainable AI
    Framework.
    """

    # =====================================================
    # Placeholder Values
    # =====================================================

    PLACEHOLDER_VALUES = {
        "xxx",
        "xxxx",
        "test",
        "dummy",
        "placeholder",
        "tbd",
        "nil",
    }

    # =====================================================
    # Age Constraints
    # =====================================================

    MIN_AGE = 0
    MAX_AGE = 120

    # =====================================================
    # Gender Values
    # =====================================================

    VALID_GENDERS = {
        "male",
        "female",
        "other",
        "unknown",
    }

    # =====================================================
    # Confidence Scores
    # =====================================================

    DEFAULT_RULE_CONFIDENCE = 0.95

    DEFAULT_STATISTICAL_CONFIDENCE = 0.90

    DEFAULT_LLM_CONFIDENCE = 0.85

    # =====================================================
    # Statistical Thresholds
    # =====================================================

    DEFAULT_ZSCORE_THRESHOLD = 3.0

    DEFAULT_IQR_FACTOR = 1.5

    # =====================================================
    # Display
    # =====================================================

    MAX_SAMPLE_VALUES = 10

    PREVIEW_ROWS = 10

    # =====================================================
    # Supported Date Formats
    # =====================================================

    DATE_FORMATS = [
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%m/%d/%Y",
        "%Y/%m/%d",
        "%d/%m/%Y",
    ]

    # =====================================================
    # Framework Messages
    # =====================================================

    SUCCESS = "Success"

    FAILED = "Failed"

    SKIPPED = "Skipped"