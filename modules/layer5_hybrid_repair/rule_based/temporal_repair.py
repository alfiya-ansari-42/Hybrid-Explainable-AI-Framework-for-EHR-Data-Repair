"""
Temporal Repair

Repairs unparseable temporal values using explicit,
row-specific replacement proposals.

Chronological contradictions (for example, discharge before
admission) must be detected by the temporal assessment layer.
"""

import pandas as pd

from modules.common.assessment_result import AssessmentResult

from .base_rule_repair import BaseRuleRepair


class TemporalRepair(BaseRuleRepair):
    """
    Handles temporal inconsistency repair.
    """

    # =====================================================
    # TEMPORAL VALUE CONVERSION
    # =====================================================

    @staticmethod
    def _coerce_temporal_value(
        series: pd.Series,
        value,
    ):
        """
        Convert a human-provided temporal value into a
        pandas Timestamp compatible with the column.

        Invalid human input raises a controlled ValueError
        instead of silently becoming NaT.
        """

        if value is None or value is pd.NA:

            raise ValueError(
                "A replacement date/time value is required."
            )

        try:

            replacement = pd.to_datetime(
                value,
                errors="raise",
            )

        except (
            TypeError,
            ValueError,
        ) as exc:

            raise ValueError(
                f"'{value}' is not a valid date/time "
                f"value for column '{series.name}'."
            ) from exc

        # -------------------------------------------------
        # Ensure a single scalar value
        # -------------------------------------------------

        if isinstance(
            replacement,
            pd.DatetimeIndex,
        ):

            if len(replacement) != 1:

                raise ValueError(
                    f"'{value}' must represent a single "
                    f"date/time value."
                )

            replacement = replacement[0]

        # -------------------------------------------------
        # Final validation
        # -------------------------------------------------

        if pd.isna(replacement):

            raise ValueError(
                f"'{value}' is not a valid date/time "
                f"value for column '{series.name}'."
            )

        return replacement

    # =====================================================
    # APPLY REPAIR RULE
    # =====================================================

    def apply_rule(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):
        """
        Repair unparseable date/time values only when explicit,
        validated replacements are supplied.

        Supported metadata:
          - replacement_values: mapping of dataframe index -> value
          - final_replacement_value: one value, allowed only when
            exactly one affected row exists

        This rule does not infer historically correct timestamps and
        does not detect parseable chronological contradictions.
        """

        column = assessment.column_name

        # -----------------------------------------
        # Validate column
        # -----------------------------------------

        if column not in dataframe.columns:

            return dataframe, 0, {
                "error": "Column not found."
            }

        # -----------------------------------------
        # Preserve original values
        # -----------------------------------------

        original = (
            dataframe[column].copy()
        )

        # -----------------------------------------
        # Convert values for validation
        # -----------------------------------------

        converted_dates = pd.to_datetime(
            dataframe[column],
            errors="coerce",
        )

        # -----------------------------------------
        # Detect invalid temporal values
        # -----------------------------------------

        invalid_mask = (
            converted_dates.isna()
            & original.notna()
        )

        # -----------------------------------------
        # Determine affected rows
        # -----------------------------------------

        error_rows = (
            assessment.metadata.get(
                "error_rows",
                [],
            )
        )

        if error_rows:

            affected_rows = [
                row
                for row in error_rows
                if row in dataframe.index
                and bool(
                    invalid_mask.loc[row]
                )
            ]

        else:

            affected_rows = (
                dataframe.index[
                    invalid_mask
                ].tolist()
            )

        invalid_count = len(
            affected_rows
        )

        # -----------------------------------------
        # No temporal inconsistencies
        # -----------------------------------------

        if invalid_count == 0:

            return dataframe, 0, {
                "message":
                    "No temporal inconsistencies found.",

                "affected_rows":
                    [],
            }

        # -----------------------------------------
        # Read explicit row-specific replacement proposals
        # -----------------------------------------

        replacement_values = assessment.metadata.get(
            "replacement_values",
            {},
        )

        # Permit JSON-style keys by matching their string form to
        # the actual dataframe index. This avoids silently skipping
        # rows when indices were serialized as strings.
        normalized_replacements = {}
        if isinstance(replacement_values, dict):
            for index_value, proposed_value in replacement_values.items():
                matched_index = next(
                    (
                        row for row in affected_rows
                        if row == index_value or str(row) == str(index_value)
                    ),
                    None,
                )
                if matched_index is not None:
                    normalized_replacements[matched_index] = proposed_value

        human_value = assessment.metadata.get(
            "final_replacement_value"
        )

        if human_value is not None:
            if len(affected_rows) != 1:
                return dataframe, 0, {
                    "error": (
                        "A single replacement value cannot safely be "
                        "applied to multiple affected rows. Supply "
                        "'replacement_values' with a separate value for "
                        "each affected row."
                    ),
                    "column": column,
                    "repair_source": "Human Reviewer",
                    "affected_rows": affected_rows,
                    "invalid_dates_found": invalid_count,
                }
            normalized_replacements[affected_rows[0]] = human_value

        missing_replacements = [
            row for row in affected_rows
            if row not in normalized_replacements
        ]

        if missing_replacements:
            return dataframe, 0, {
                "error": (
                    "Explicit replacement date/time values are required "
                    "for every affected row. This rule will not invent "
                    "timestamps or reuse one value across multiple rows."
                ),
                "column": column,
                "repair_source": "No replacement supplied",
                "affected_rows": affected_rows,
                "rows_missing_replacements": missing_replacements,
                "invalid_dates_found": invalid_count,
            }

        # Validate each replacement before changing any data.
        validated_replacements = {}
        try:
            for row in affected_rows:
                validated_replacements[row] = self._coerce_temporal_value(
                    dataframe[column],
                    normalized_replacements[row],
                )
        except ValueError as exc:
            return dataframe, 0, {
                "error": str(exc),
                "column": column,
                "repair_source": "Explicit proposal validation",
                "affected_rows": affected_rows,
                "invalid_dates_found": invalid_count,
            }

        repair_source = (
            "Human Reviewer"
            if human_value is not None
            else "Row-specific proposal"
        )

        # -----------------------------------------
        # Apply replacement to a copy so a failed assignment or
        # validation cannot leave the caller's DataFrame partially changed.
        # -----------------------------------------

        repaired_dataframe = dataframe.copy(deep=True)

        try:

            for row, replacement in validated_replacements.items():
                repaired_dataframe.at[row, column] = replacement

        except (
            TypeError,
            ValueError,
        ) as exc:

            return dataframe, 0, {
                "error": (
                    f"Unable to apply temporal "
                    f"replacement '{replacement}' "
                    f"to column '{column}'. "
                    f"Expected dtype: "
                    f"{dataframe[column].dtype}. "
                    f"Details: {str(exc)}"
                ),
                "column": column,
                "provided_value":
                    human_value,
                "repair_source":
                    repair_source,
                "affected_rows":
                    affected_rows,
            }

        # -----------------------------------------
        # Normalize complete column
        # -----------------------------------------

        repaired_dataframe[column] = pd.to_datetime(
            repaired_dataframe[column],
            errors="coerce",
        )

        # -----------------------------------------
        # Verify repair
        # -----------------------------------------

        remaining_invalid = (
            pd.to_datetime(
                repaired_dataframe.loc[
                    affected_rows,
                    column,
                ],
                errors="coerce",
            )
            .isna()
            .sum()
        )

        actual_repaired_count = (
            invalid_count
            - int(remaining_invalid)
        )

        # -----------------------------------------
        # Metadata
        # -----------------------------------------

        metadata = {
            "column":
                column,

            "invalid_dates_found":
                invalid_count,

            "replacement_values":
                {
                    str(row): str(value)
                    for row, value in validated_replacements.items()
                },

            "affected_rows":
                affected_rows,

            "method":
                "Explicit row-specific temporal value repair",

            "repair_source":
                repair_source,

            "column_dtype":
                str(
                    repaired_dataframe[column].dtype
                ),

            "remaining_invalid_dates":
                int(
                    remaining_invalid
                ),

            "actual_repaired_count":
                actual_repaired_count,
        }

        # -----------------------------------------
        # Return
        # -----------------------------------------

        return (
            repaired_dataframe,
            actual_repaired_count,
            metadata,
        )