"""
Missing Value Repair

Repairs missing EHR values using deterministic rules.
"""

import math
import pandas as pd

from modules.common.assessment_result import AssessmentResult

from .base_rule_repair import BaseRuleRepair


class MissingValueRepair(BaseRuleRepair):
    """
    Handles missing value repair.
    """

    # =====================================================
    # TYPE-SAFE HUMAN VALUE CONVERSION
    # =====================================================

    @staticmethod
    def _coerce_replacement_value(
        series: pd.Series,
        value,
    ):
        """
        Convert a human-provided replacement value into a value
        compatible with the selected column's pandas dtype.

        Examples
        --------
        float64 column:
            "1090" -> 1090.0

        int64 column:
            "1090" -> 1090

        object/string column:
            "Tamil" -> "Tamil"

        boolean column:
            "true" -> True

        datetime column:
            "2026-08-16" -> Timestamp("2026-08-16")

        timedelta column:
            "2 days" -> Timedelta("2 days")
        """

        dtype = series.dtype

        # -------------------------------------------------
        # Missing user value
        # -------------------------------------------------

        if value is None or value is pd.NA:
            raise ValueError(
                "A replacement value is required."
            )

        # -------------------------------------------------
        # Datetime
        # -------------------------------------------------

        if pd.api.types.is_datetime64_any_dtype(dtype):

            try:
                converted = pd.to_datetime(
                    value,
                    errors="raise",
                )

                return converted

            except Exception as exc:
                raise ValueError(
                    f"'{value}' is not a valid datetime value "
                    f"for column '{series.name}'."
                ) from exc

        # -------------------------------------------------
        # Timedelta
        # -------------------------------------------------

        if pd.api.types.is_timedelta64_dtype(dtype):

            try:
                converted = pd.to_timedelta(
                    value,
                    errors="raise",
                )

                return converted

            except Exception as exc:
                raise ValueError(
                    f"'{value}' is not a valid timedelta value "
                    f"for column '{series.name}'."
                ) from exc

        # -------------------------------------------------
        # Boolean
        # -------------------------------------------------

        if pd.api.types.is_bool_dtype(dtype):

            if isinstance(value, bool):
                return value

            if isinstance(value, str):

                normalized = value.strip().lower()

                true_values = {
                    "true",
                    "1",
                    "yes",
                    "y",
                    "t",
                }

                false_values = {
                    "false",
                    "0",
                    "no",
                    "n",
                    "f",
                }

                if normalized in true_values:
                    return True

                if normalized in false_values:
                    return False

            if isinstance(value, (int, float)):

                if value == 1:
                    return True

                if value == 0:
                    return False

            raise ValueError(
                f"'{value}' is not a valid boolean value "
                f"for column '{series.name}'. "
                f"Use True/False, Yes/No, or 1/0."
            )

        # -------------------------------------------------
        # Integer
        # -------------------------------------------------

        if pd.api.types.is_integer_dtype(dtype):

            try:
                numeric_value = pd.to_numeric(
                    value,
                    errors="raise",
                )

                numeric_value = float(numeric_value)

                if not math.isfinite(numeric_value):
                    raise ValueError(
                        f"'{value}' must be a finite integer value "
                        f"for column '{series.name}'."
                    )

                if not numeric_value.is_integer():
                    raise ValueError(
                        f"'{value}' is not a valid integer value "
                        f"for column '{series.name}'."
                    )

                integer_value = int(numeric_value)

                # Nullable integer dtype such as Int64
                if str(dtype).startswith("Int"):
                    return integer_value

                return integer_value

            except ValueError:
                raise

            except Exception as exc:
                raise ValueError(
                    f"'{value}' is not a valid integer value "
                    f"for column '{series.name}'."
                ) from exc

        # -------------------------------------------------
        # Floating-point numeric columns
        # -------------------------------------------------

        if pd.api.types.is_float_dtype(dtype):

            try:
                converted = float(
                    pd.to_numeric(
                        value,
                        errors="raise",
                    )
                )

                if not math.isfinite(converted):
                    raise ValueError(
                        f"'{value}' must be a finite numeric value "
                        f"for column '{series.name}'."
                    )

                return converted

            except Exception as exc:
                raise ValueError(
                    f"'{value}' is not a valid numeric value "
                    f"for column '{series.name}'."
                ) from exc

        # -------------------------------------------------
        # Other numeric columns
        # -------------------------------------------------

        if pd.api.types.is_numeric_dtype(dtype):

            try:
                converted = pd.to_numeric(
                    value,
                    errors="raise",
                )
                if isinstance(converted, (int, float)) and not math.isfinite(float(converted)):
                    raise ValueError(
                        f"'{value}' must be a finite numeric value "
                        f"for column '{series.name}'."
                    )
                return converted

            except Exception as exc:
                raise ValueError(
                    f"'{value}' is not a valid numeric value "
                    f"for column '{series.name}'."
                ) from exc

        # -------------------------------------------------
        # Categorical columns
        # -------------------------------------------------

        if isinstance(
            dtype,
            pd.CategoricalDtype,
        ):

            # Existing category
            if value in series.cat.categories:
                return value

            # New category will be added before assignment
            return value

        # -------------------------------------------------
        # String columns
        # -------------------------------------------------

        if pd.api.types.is_string_dtype(dtype):

            return str(value)

        # -------------------------------------------------
        # Object / mixed columns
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

        series = dataframe[column]

        # -----------------------------------------
        # Determine affected rows
        # -----------------------------------------

        error_rows = assessment.metadata.get(
            "error_rows",
            [],
        )

        if error_rows:

            affected_rows = [
                row
                for row in error_rows
                if row in dataframe.index
                and pd.isna(
                    dataframe.at[row, column]
                )
            ]

        else:

            affected_rows = dataframe.index[
                dataframe[column].isna()
            ].tolist()

        missing_before = len(
            affected_rows
        )

        # -----------------------------------------
        # No missing values
        # -----------------------------------------

        if missing_before == 0:

            return dataframe, 0, {
                "message":
                    "No missing values found."
            }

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
                        series,
                        human_value,
                    )
                )

            except ValueError as exc:

                return dataframe, 0, {
                    "error": str(exc),
                    "column": column,
                    "provided_value": human_value,
                    "repair_source": "Human Reviewer",
                }

            repair_source = "Human Reviewer"

        # -----------------------------------------
        # AI / Automatic Replacement
        # -----------------------------------------

        else:

            if pd.api.types.is_numeric_dtype(
                series
            ):

                replacement = series.median()

            elif isinstance(
                series.dtype,
                pd.CategoricalDtype,
            ):

                mode = series.mode()

                if mode.empty:
                    replacement = "Unknown"
                else:
                    replacement = mode.iloc[0]

            else:

                mode = series.mode()

                if mode.empty:
                    replacement = "Unknown"
                else:
                    replacement = mode.iloc[0]

            repair_source = "AI Recommendation"

        # -----------------------------------------
        # Stage changes on a copy so a failed assignment cannot
        # leave the caller's DataFrame partially modified.
        working_dataframe = dataframe.copy(deep=True)
        working_series = working_dataframe[column]

        # -----------------------------------------
        # Categorical dtype handling
        # -----------------------------------------

        if isinstance(
            working_series.dtype,
            pd.CategoricalDtype,
        ):

            if replacement not in (
                working_series.cat.categories
            ):

                working_dataframe[column] = (
                    working_series.cat.add_categories(
                        [replacement]
                    )
                )

        # -----------------------------------------
        # Apply replacement
        # -----------------------------------------

        try:

            working_dataframe.loc[
                affected_rows,
                column,
            ] = replacement

        except (TypeError, ValueError) as exc:

            return dataframe, 0, {
                "error": (
                    f"Unable to apply replacement "
                    f"value '{replacement}' to "
                    f"column '{column}'. "
                    f"Expected dtype: {series.dtype}. "
                    f"Details: {str(exc)}"
                ),
                "column": column,
                "provided_value": human_value,
                "repair_source": repair_source,
            }

        # -----------------------------------------
        # Verify repair
        # -----------------------------------------

        remaining_missing = int(
            working_dataframe.loc[
                affected_rows,
                column,
            ].isna().sum()
        )

        actual_repaired_count = (
            missing_before - remaining_missing
        )

        # -----------------------------------------
        # Metadata
        # -----------------------------------------

        metadata = {
            "column": column,
            "replacement_value": replacement,
            "original_missing_values":
                missing_before,
            "affected_rows":
                affected_rows,
            "repair_source":
                repair_source,
            "column_dtype":
                str(working_dataframe[column].dtype),
            "remaining_missing_values":
                remaining_missing,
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