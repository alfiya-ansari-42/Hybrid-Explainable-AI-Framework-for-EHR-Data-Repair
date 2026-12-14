from typing import List, Literal, Optional

from pydantic import BaseModel, Field


# ============================================================================
# ALLOWED ERROR TAXONOMIES
# ============================================================================
#
# The system uses exactly these seven error taxonomies.
# Missing Values is intentionally NOT included.
#
# ============================================================================

TaxonomyName = Literal[
    "Placeholder Values",
    "Duplicate Records",
    "Statistical Anomalies",
    "Implausible Values",
    "Temporal Inconsistencies",
    "Unit Inconsistencies",
    "Semantic & Contextual Inconsistencies",
]


# ============================================================================
# ASSESSMENT REQUEST
# ============================================================================

class AssessmentRequest(BaseModel):
    """
    Request sent by the frontend when running a quality assessment.

    The user explicitly selects the error taxonomy.
    The backend must therefore use this taxonomy for routing instead of
    asking an LLM or another layer to guess the taxonomy.
    """

    selected_taxonomy: TaxonomyName = Field(
        ...,
        description=(
            "The error taxonomy explicitly selected by the user."
        ),
    )

    related_columns: List[str] = Field(
        default_factory=list,
        description=(
            "Additional columns explicitly selected by the user "
            "for taxonomy-specific comparisons."
        ),
    )

    # ------------------------------------------------------------------------
    # UNIT INCONSISTENCY SUPPORT
    # ------------------------------------------------------------------------
    #
    # For Unit Inconsistencies:
    #
    #   Example 1:
    #       primary column = valuenum
    #       unit column    = valueuom
    #
    #   Example 2:
    #       primary column contains both value and unit:
    #       "120 mg/dL"
    #
    # In the first case, unit_column identifies the separate unit column.
    # In the second case, combined_value_unit is True.
    #
    # ------------------------------------------------------------------------

    unit_column: Optional[str] = Field(
        default=None,
        description=(
            "Unit column selected by the user when measurement values "
            "and units are stored in separate columns."
        ),
    )

    combined_value_unit: bool = Field(
        default=False,
        description=(
            "True when the selected primary column contains both the "
            "measurement value and its unit."
        ),
    )

    iqr_multiplier: Optional[float] = Field(
        default=None,
        ge=0.5,
        le=3.0,
        description=(
            "IQR fence multiplier selected by the user for Statistical "
            "Anomalies or Implausible Values. Defaults to 1.5 when omitted. "
            "Allowed range: 0.5 to 3.0."
        ),
    )

    # Optional grouping identifier for unit-inconsistency assessment.
    # This column provides context only: rows sharing an identifier are
    # NOT assumed to have equal measurement values.
    grouping_column: Optional[str] = Field(
        default=None,
        description=(
            "Optional user-selected grouping/context column, such as itemid. "
            "It is used only as contextual evidence and must not imply that "
            "measurement values within a group should be equal."
        ),
    )