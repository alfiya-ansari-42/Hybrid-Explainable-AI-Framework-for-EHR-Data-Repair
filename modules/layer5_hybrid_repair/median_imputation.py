"""
Median Imputation

Repairs missing numerical EHR values using median-based
statistical imputation.
"""

import pandas as pd

from modules.common.assessment_result import AssessmentResult

from .base_statistical_repair import BaseStatisticalRepair


class MedianImputation(BaseStatisticalRepair):
    """
    Performs median value imputation.
    """

    @staticmethod
    def _coerce_numeric_value(series: pd.Series, value, require_integral=True):
        """Validate and coerce a replacement to a finite numeric value."""
        if value is None or value is pd.NA:
            raise ValueError("A numeric replacement value is required.")

        try:
            numeric_value = pd.to_numeric(value, errors="raise")
            numeric_float = float(numeric_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"'{value}' is not a valid numeric value for column '{series.name}'."
            ) from exc

        import math
        if not math.isfinite(numeric_float):
            raise ValueError("The replacement value must be finite (not NaN or infinity).")

        if pd.api.types.is_integer_dtype(series.dtype) and require_integral:
            if not numeric_float.is_integer():
                raise ValueError(
                    f"'{value}' is not a valid integer value for column '{series.name}'."
                )
            return int(numeric_float)

        if pd.api.types.is_integer_dtype(series.dtype) and numeric_float.is_integer():
            return int(numeric_float)

        if pd.api.types.is_float_dtype(series.dtype):
            return numeric_float

        return numeric_value

    def apply_statistical_method(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):
        """Replace missing numerical values with the median or an approved human value."""
        column = assessment.column_name

        if column not in dataframe.columns:
            return dataframe, 0, {"error": "Column not found."}

        series = dataframe[column]
        if not pd.api.types.is_numeric_dtype(series):
            return dataframe, 0, {
                "message": "Median imputation requires numeric data."
            }

        missing_mask = series.isna()
        affected_rows = dataframe.index[missing_mask].tolist()
        missing_count = len(affected_rows)
        if missing_count == 0:
            return dataframe, 0, {
                "message": "No missing values found.",
                "affected_rows": [],
            }

        human_value = (assessment.metadata or {}).get("final_replacement_value")
        if human_value is not None:
            try:
                replacement_value = self._coerce_numeric_value(series, human_value)
            except ValueError as exc:
                return dataframe, 0, {
                    "error": str(exc),
                    "column": column,
                    "provided_value": human_value,
                    "repair_source": "Human Reviewer",
                    "affected_rows": affected_rows,
                }
            repair_source = "Human Reviewer"
        else:
            try:
                replacement_value = self._coerce_numeric_value(series, series.median(), require_integral=False)
            except (TypeError, ValueError, OverflowError) as exc:
                return dataframe, 0, {
                    "error": f"Unable to calculate a valid column median: {exc}",
                    "column": column,
                    "affected_rows": affected_rows,
                }
            repair_source = "AI Recommendation"

        # Stage the assignment on a copy so a failed cast/validation cannot
        # leave the caller's DataFrame partially modified.
        staged = dataframe.copy(deep=True)
        try:
            staged.loc[missing_mask, column] = replacement_value
            repaired_values = pd.to_numeric(
                staged.loc[missing_mask, column], errors="coerce"
            )
        except (TypeError, ValueError, OverflowError) as exc:
            return dataframe, 0, {
                "error": f"Unable to apply replacement value to column '{column}': {exc}",
                "column": column,
                "provided_value": human_value,
                "repair_source": repair_source,
                "affected_rows": affected_rows,
            }

        if repaired_values.isna().any() or not repaired_values.map(
            lambda value: __import__("math").isfinite(float(value))
        ).all():
            return dataframe, 0, {
                "error": "Median imputation failed validation; no changes were applied.",
                "column": column,
                "affected_rows": affected_rows,
            }

        # Commit only after all staged values have passed validation.
        dataframe.loc[missing_mask, column] = staged.loc[missing_mask, column]
        metadata = {
            "column": column,
            "method": "Median Imputation",
            "replacement_value": replacement_value,
            "repair_source": repair_source,
            "missing_values_repaired": missing_count,
            "affected_rows": affected_rows,
            "column_dtype": str(dataframe[column].dtype),
            "remaining_missing": int(dataframe.loc[missing_mask, column].isna().sum()),
        }
        return dataframe, missing_count, metadata
