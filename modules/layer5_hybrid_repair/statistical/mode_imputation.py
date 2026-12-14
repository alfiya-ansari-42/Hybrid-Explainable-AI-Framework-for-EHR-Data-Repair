"""
Mode Imputation

Repairs missing categorical EHR values using
mode-based statistical imputation.
"""

import pandas as pd

from modules.common.assessment_result import AssessmentResult

from .base_statistical_repair import BaseStatisticalRepair


class ModeImputation(BaseStatisticalRepair):
    """
    Performs mode value imputation.
    """

    def apply_statistical_method(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):
        """
        Replace missing categorical values with the mode
        or a human-provided replacement value.
        """

        column = assessment.column_name

        if column not in dataframe.columns:
            return dataframe, 0, {
                "error": "Column not found."
            }

        series = dataframe[column]

        missing_mask = series.isna()
        missing_count = int(missing_mask.sum())

        if missing_count == 0:
            return dataframe, 0, {
                "message": (
                    "No missing values found."
                )
            }

        # -------------------------------------------------
        # Human-in-the-Loop Override
        # -------------------------------------------------

        human_value = assessment.metadata.get(
            "final_replacement_value"
        )

        if human_value is not None:
            # A categorical replacement must be a single, non-missing
            # scalar. Reject invalid input before modifying any rows.
            if not pd.api.types.is_scalar(human_value):
                return dataframe, 0, {
                    "error": "Replacement value must be a scalar."
                }

            try:
                if bool(pd.isna(human_value)):
                    return dataframe, 0, {
                        "error": "Replacement value cannot be missing."
                    }
            except (TypeError, ValueError):
                return dataframe, 0, {
                    "error": "Replacement value is invalid."
                }

            replacement_value = human_value
            repair_source = "Human Reviewer"
        else:
            mode_values = series.mode()

            if mode_values.empty:
                return dataframe, 0, {
                    "message": "No mode value available."
                }

            replacement_value = mode_values.iloc[0]
            repair_source = "AI Recommendation"

        # Stage the assignment on a copy so pandas dtype/category errors
        # cannot leave the caller's DataFrame partially modified.
        repaired_dataframe = dataframe.copy(deep=True)
        try:
            repaired_dataframe.loc[
                missing_mask,
                column,
            ] = replacement_value
        except (TypeError, ValueError, OverflowError) as exc:
            return dataframe, 0, {
                "error": "Replacement is incompatible with the column dtype.",
                "details": str(exc),
            }

        metadata = {
            "column": column,
            "method": "Mode Imputation",
            "replacement_value": replacement_value,
            "repair_source": repair_source,
            "missing_values_repaired": missing_count,
            "remaining_missing_values": int(
                repaired_dataframe[column].isna().sum()
            ),
        }

        return (
            repaired_dataframe,
            missing_count,
            metadata,
        )
