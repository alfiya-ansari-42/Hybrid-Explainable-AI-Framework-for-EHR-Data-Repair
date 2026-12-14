"""
Base Rule Repair

Base class for deterministic rule-based repair strategies.
"""

from abc import ABC, abstractmethod

import pandas as pd

from modules.common.ehr_dataset import EHRDataset
from modules.common.assessment_result import AssessmentResult
from modules.common.repair_result import RepairResult
from modules.common.repair_method import RepairMethod


class BaseRuleRepair(ABC):
    """
    Abstract base class for rule-based repair engines.

    This class provides the common workflow shared by all
    rule-based repair strategies:

    1. Preserve the current dataframe.
    2. Execute the category-specific repair rule.
    3. Extract before/after values.
    4. Preserve human-review metadata.
    5. Build a standardized RepairResult.
    """

    def __init__(self):
        self.repair_method = RepairMethod.RULE_BASED

    # =====================================================
    # SAFE VALUE CONVERSION FOR RESULT SERIALIZATION
    # =====================================================

    @staticmethod
    def _safe_value(value):
        """
        Convert pandas-specific values into values that can be
        safely passed through the application's result pipeline.

        This does NOT change the dataframe itself.

        Examples
        --------
        numpy.nan / pandas.NA
            -> None

        numpy scalar
            -> native Python scalar

        Timestamp
            -> ISO-compatible string

        Timedelta
            -> string representation
        """

        if value is None:
            return None

        # pandas missing values
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        # pandas Timestamp
        if isinstance(
            value,
            pd.Timestamp,
        ):
            return value.isoformat()

        # pandas Timedelta
        if isinstance(
            value,
            pd.Timedelta,
        ):
            return str(value)

        # numpy scalar values
        if hasattr(
            value,
            "item",
        ):
            try:
                return value.item()
            except (ValueError, TypeError):
                pass

        return value

    # =====================================================
    # FIND FIRST AFFECTED ROW
    # =====================================================

    @staticmethod
    def _get_first_affected_row(
        metadata,
        dataframe,
    ):
        """
        Find the first valid affected row from repair metadata.

        Supports:
        - affected_rows
        - row_indices
        """

        affected_rows = metadata.get(
            "affected_rows",
            [],
        )

        if not affected_rows:
            affected_rows = metadata.get(
                "row_indices",
                [],
            )

        if not affected_rows:
            return None

        # Row-label metadata cannot identify one specific record when the
        # dataframe index contains duplicate labels. Avoid returning an
        # ambiguous label that would make ``DataFrame.at`` yield a Series
        # instead of a single before/after value. The repair itself is not
        # affected; only optional summary-value extraction is skipped.
        if not dataframe.index.is_unique:
            return None

        for row in affected_rows:
            try:
                if row in dataframe.index:
                    return row
            except (TypeError, ValueError):
                # Ignore malformed metadata entries rather than allowing
                # optional summary extraction to interrupt the repair.
                continue

        return None

    # =====================================================
    # MAIN REPAIR PIPELINE
    # =====================================================

    def repair(
        self,
        dataset: EHRDataset,
        assessment: AssessmentResult,
    ) -> RepairResult:

        # ---------------------------------------
        # Preserve original dataframe
        # ---------------------------------------

        original_dataframe = (
            dataset.current_data.copy(
                deep=True
            )
        )

        # ---------------------------------------
        # Execute repair
        # ---------------------------------------

        repaired_dataframe, count, metadata = (
            self.apply_rule(
                original_dataframe.copy(
                    deep=True
                ),
                assessment,
            )
        )

        # ---------------------------------------
        # Defensive metadata handling
        # ---------------------------------------

        if metadata is None:
            metadata = {}

        if not isinstance(
            metadata,
            dict,
        ):
            metadata = {
                "repair_metadata": metadata
            }

        # ---------------------------------------
        # Column
        # ---------------------------------------

        column = assessment.column_name

        # ---------------------------------------
        # Extract before / after values
        # ---------------------------------------

        before_value = None
        after_value = None

        first_row = (
            self._get_first_affected_row(
                metadata,
                original_dataframe,
            )
        )

        if first_row is not None:

            # Before value
            if (
                column in
                original_dataframe.columns
            ):

                before_value = (
                    original_dataframe.at[
                        first_row,
                        column,
                    ]
                )

            # After value
            if (
                column in
                repaired_dataframe.columns
                and first_row in
                repaired_dataframe.index
            ):

                after_value = (
                    repaired_dataframe.at[
                        first_row,
                        column,
                    ]
                )

        # ---------------------------------------
        # If the repair engine supplied an
        # explicit replacement value, prefer it
        # when the extracted value is unavailable.
        # ---------------------------------------

        replacement_value = metadata.get(
            "replacement_value"
        )

        if (
            after_value is None
            and replacement_value is not None
        ):

            after_value = replacement_value

        # ---------------------------------------
        # Human Override Metadata
        # ---------------------------------------

        final_value = (
            assessment.metadata.get(
                "final_replacement_value"
            )
        )

        if final_value is not None:

            metadata[
                "replacement_value"
            ] = final_value

            metadata[
                "repair_source"
            ] = "Human Reviewer"

        else:

            metadata[
                "repair_source"
            ] = "AI Recommendation"

        # ---------------------------------------
        # Preserve useful repair information
        # ---------------------------------------

        metadata[
            "column"
        ] = column

        metadata[
            "affected_rows"
        ] = metadata.get(
            "affected_rows",
            metadata.get(
                "row_indices",
                [],
            ),
        )

        metadata[
            "actual_repaired_count"
        ] = count

        # ---------------------------------------
        # Standardize before / after values
        # ---------------------------------------

        before_value = self._safe_value(
            before_value
        )

        after_value = self._safe_value(
            after_value
        )

        metadata[
            "before_value"
        ] = before_value

        metadata[
            "after_value"
        ] = after_value

        # ---------------------------------------
        # Success
        # ---------------------------------------

        success = (
            count > 0
        )

        # ---------------------------------------
        # Return standardized RepairResult
        # ---------------------------------------

        return RepairResult(
            success=success,

            repaired_dataframe=
                repaired_dataframe,

            repaired_count=count,

            repair_method=
                self.repair_method,

            confidence=0.95,

            reasoning=(
                "Repair was performed using "
                "deterministic clinical rules."
            ),

            recommendation=(
                assessment
                .recommended_method
                .value
            ),

            message=(
                "Rule-based repair completed."
                if success
                else
                "No rule-based repair applied."
            ),

            before_value=
                before_value,

            after_value=
                after_value,

            metadata=metadata,
        )

    # =====================================================
    # CATEGORY-SPECIFIC REPAIR RULE
    # =====================================================

    @abstractmethod
    def apply_rule(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):
        """
        Apply the specific rule for the repair category.

        Each subclass must return:

            dataframe,
            repaired_count,
            metadata
        """

        pass