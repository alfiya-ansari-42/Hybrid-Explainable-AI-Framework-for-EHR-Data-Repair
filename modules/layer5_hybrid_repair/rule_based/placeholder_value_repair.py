"""
Placeholder Value Repair

Repairs placeholder values commonly found in EHR datasets.
"""

import pandas as pd

from modules.common.assessment_result import AssessmentResult
from modules.common.placeholder_values import (
    placeholder_mask as shared_placeholder_mask,
)

from .base_rule_repair import BaseRuleRepair


class PlaceholderValueRepair(BaseRuleRepair):
    """
    Handles placeholder value replacement.
    """

    # Kept for backward compatibility with code that may reference
    # PlaceholderValueRepair.PLACEHOLDER_VALUES directly.
    #
    # Detection itself is delegated to the shared placeholder utility
    # so Layer 2 Quality Assessment and Layer 5 Rule-Based Repair use
    # the same placeholder vocabulary.
    PLACEHOLDER_VALUES = {
        "",
        "na",
        "n/a",
        "n.a.",
        "n.a",
        "null",
        "none",
        "nil",
        "not available",
        "not applicable",
        "unknown",
        "unk",
        "unspecified",
        "missing",
        "no data",
        "no value",
        "not recorded",
        "not known",
        "not provided",
        "not documented",
        "undefined",
        "-",
        "--",
        "---",
        "_",
        "__",
        "___",
        ".",
        "..",
        "...",
        "?",
        "??",
        "???",
        "/",
        "//",
        "\\",
        "-1",
        "-9",
        "-99",
        "-999",
        "-9999",
        "-99999",
        "-999999",
        "999",
        "9999",
        "99999",
        "999999",
    }

    # =====================================================
    # PLACEHOLDER DETECTION
    # =====================================================

    @staticmethod
    def _placeholder_mask(
        series: pd.Series,
    ) -> pd.Series:
        """
        Detect placeholders using the shared project-wide
        placeholder vocabulary.

        This includes:
            - actual missing values
            - textual placeholders
            - placeholder symbols
            - strong numeric sentinel values

        Ambiguous numeric values such as 0 and 1 are not globally
        classified as placeholders.
        """

        return shared_placeholder_mask(
            series,
            include_missing=True,
        )

    # =====================================================
    # HUMAN VALUE VALIDATION / CONVERSION
    # =====================================================

    @staticmethod
    def _coerce_replacement_value(
        series: pd.Series,
        value,
    ):
        """
        Convert a human-provided replacement value into
        a value compatible with the selected column.

        Placeholder repair supports both numerical and textual
        columns. Numerical replacement values are converted to
        numeric values when possible. Categorical/text values are
        normalized to strings.

        Categorical columns are handled separately so that
        a new category can be safely added before assignment.
        """

        if value is None or value is pd.NA:

            raise ValueError(
                "A replacement value is required."
            )

        # -------------------------------------------------
        # Categorical column
        # -------------------------------------------------

        if isinstance(
            series.dtype,
            pd.CategoricalDtype,
        ):

            return str(value)

        # -------------------------------------------------
        # Numeric column
        # -------------------------------------------------

        if pd.api.types.is_numeric_dtype(
            series
        ):

            try:
                numeric_value = pd.to_numeric(
                    value,
                    errors="raise",
                )

            except (
                TypeError,
                ValueError,
            ) as exc:

                raise ValueError(
                    "The replacement value must be "
                    "numeric for a numerical column."
                ) from exc

            if pd.isna(numeric_value):

                raise ValueError(
                    "The replacement value must be "
                    "a valid number."
                )

            try:
                import math
                if not math.isfinite(float(numeric_value)):
                    raise ValueError(
                        "The replacement value must be finite."
                    )
            except (TypeError, OverflowError) as exc:
                raise ValueError(
                    "The replacement value must be a finite number."
                ) from exc

            return numeric_value

        # -------------------------------------------------
        # String / object column
        # -------------------------------------------------

        if (
            pd.api.types.is_object_dtype(
                series
            )
            or pd.api.types.is_string_dtype(
                series
            )
        ):

            return str(value)

        # -------------------------------------------------
        # Defensive fallback
        # -------------------------------------------------

        return value

    # =====================================================
    # APPLY REPAIR RULE
    # =====================================================

    def apply_rule(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):

        column = assessment.column_name

        # -----------------------------------------
        # Validate column
        # -----------------------------------------

        if column not in dataframe.columns:

            return dataframe, 0, {
                "error": "Column not found."
            }

        # Stage all edits on a deep copy. If validation or assignment
        # fails later, the caller's original DataFrame remains unchanged.
        dataframe = dataframe.copy(deep=True)
        series = dataframe[column]

        # -----------------------------------------
        # Normalize / detect placeholders
        # -----------------------------------------

        placeholder_mask = (
            self._placeholder_mask(
                series
            )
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
                    placeholder_mask.loc[row]
                )
            ]

        else:

            affected_rows = (
                dataframe.index[
                    placeholder_mask
                ].tolist()
            )

        repaired_count = len(
            affected_rows
        )

        # -----------------------------------------
        # No placeholder values
        # -----------------------------------------

        if repaired_count == 0:

            return dataframe, 0, {
                "message":
                    "No placeholder values found.",

                "affected_rows":
                    [],
            }

        # -----------------------------------------
        # Preserve original dtype information
        # -----------------------------------------

        original_dtype = str(
            dataframe[column].dtype
        )

        is_numeric = (
            pd.api.types.is_numeric_dtype(
                series
            )
        )

        # Object/string columns can contain numerical
        # values mixed with textual placeholders. Detect
        # whether the valid values are predominantly numeric.
        if not is_numeric:

            valid_values = series.loc[
                ~placeholder_mask
            ]

            if not valid_values.empty:

                numeric_values = pd.to_numeric(
                    valid_values,
                    errors="coerce",
                )

                numeric_count = int(
                    numeric_values.notna().sum()
                )

                numeric_ratio = (
                    numeric_count
                    / len(valid_values)
                )

                if numeric_ratio >= 0.90:

                    is_numeric = True

        # -----------------------------------------
        # Temporarily mark affected values missing
        # -----------------------------------------

        dataframe.loc[
            affected_rows,
            column,
        ] = pd.NA

        # -----------------------------------------
        # Human Override
        # -----------------------------------------

        human_value = (
            assessment.metadata.get(
                "final_replacement_value"
            )
        )

        if human_value is not None:

            try:

                replacement = (
                    self._coerce_replacement_value(
                        dataframe[column],
                        human_value,
                    )
                )

            except ValueError as exc:

                return dataframe, 0, {
                    "error": str(exc),
                    "column": column,
                    "provided_value":
                        human_value,
                    "repair_source":
                        "Human Reviewer",
                    "affected_rows":
                        affected_rows,
                }

            repair_source = (
                "Human Reviewer"
            )

        # -----------------------------------------
        # AI / Automatic Replacement
        # -----------------------------------------

        else:

            if is_numeric:

                valid_numeric = pd.to_numeric(
                    dataframe[column],
                    errors="coerce",
                ).dropna()

                if valid_numeric.empty:

                    replacement = "Unknown"

                else:

                    # Round mean-based placeholder replacements to
                    # one decimal place to avoid long floating-point
                    # values such as 5.6666666667.
                    replacement = round(
                        float(valid_numeric.mean()),
                        1,
                    )

            else:

                remaining_mode = (
                    dataframe[column].mode()
                )

                if remaining_mode.empty:

                    replacement = "Unknown"

                else:

                    replacement = (
                        remaining_mode.iloc[0]
                    )

            repair_source = (
                "AI Recommendation"
            )

        # -----------------------------------------
        # Numeric replacement safety
        # -----------------------------------------

        if is_numeric:

            try:

                replacement = pd.to_numeric(
                    replacement,
                    errors="raise",
                )

            except (
                TypeError,
                ValueError,
            ) as exc:

                return dataframe, 0, {
                    "error": (
                        "Unable to convert replacement "
                        f"value '{replacement}' to numeric."
                    ),
                    "column": column,
                    "provided_value":
                        human_value,
                    "repair_source":
                        repair_source,
                    "affected_rows":
                        affected_rows,
                }

            import math
            if pd.isna(replacement) or not math.isfinite(float(replacement)):

                return dataframe, 0, {
                    "error": (
                        "The numerical replacement value "
                        "must be finite and cannot be missing."
                    ),
                    "column": column,
                    "provided_value":
                        human_value,
                    "repair_source":
                        repair_source,
                    "affected_rows":
                        affected_rows,
                }

            # Convert object/string numeric columns to a numeric
            # series before applying the replacement. This is
            # important when the original column contains values
            # such as ["45", "52", "NA"].
            if not pd.api.types.is_numeric_dtype(
                dataframe[column]
            ):

                dataframe[column] = pd.to_numeric(
                    dataframe[column],
                    errors="coerce",
                )

        # -----------------------------------------
        # Categorical safety
        # -----------------------------------------

        if isinstance(
            dataframe[column].dtype,
            pd.CategoricalDtype,
        ):

            if replacement not in (
                dataframe[column]
                .cat
                .categories
            ):

                dataframe[column] = (
                    dataframe[column]
                    .cat
                    .add_categories(
                        [replacement]
                    )
                )

        # -----------------------------------------
        # Apply replacement
        # -----------------------------------------

        try:

            dataframe.loc[
                affected_rows,
                column,
            ] = replacement

        except (
            TypeError,
            ValueError,
        ) as exc:

            return dataframe, 0, {
                "error": (
                    f"Unable to apply replacement "
                    f"value '{replacement}' to "
                    f"column '{column}'. "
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
        # Verify replacement
        # -----------------------------------------

        remaining_placeholder_mask = (
            self._placeholder_mask(
                dataframe[column]
            )
        )

        remaining_placeholders = int(
            remaining_placeholder_mask.loc[
                affected_rows
            ].sum()
        )

        actual_repaired_count = (
            repaired_count
            - remaining_placeholders
        )

        # -----------------------------------------
        # Metadata
        # -----------------------------------------

        metadata = {
            "column":
                column,

            "replaced_values":
                actual_repaired_count,

            "replacement_value":
                replacement,

            "affected_rows":
                affected_rows,

            "repair_source":
                repair_source,

            "column_dtype":
                str(
                    dataframe[column].dtype
                ),

            "original_column_dtype":
                original_dtype,

            "remaining_placeholders":
                remaining_placeholders,

            "actual_repaired_count":
                actual_repaired_count,
        }

        # -----------------------------------------
        # Return
        # -----------------------------------------

        return (
            dataframe,
            actual_repaired_count,
            metadata,
        )
