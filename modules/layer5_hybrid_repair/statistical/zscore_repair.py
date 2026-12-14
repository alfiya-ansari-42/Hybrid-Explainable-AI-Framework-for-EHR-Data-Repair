"""
Z-Score Repair

Detects and repairs statistical anomalies using
Z-score based outlier detection.
"""

import math

import pandas as pd

from modules.common.assessment_result import AssessmentResult

from .base_statistical_repair import BaseStatisticalRepair


class ZScoreRepair(BaseStatisticalRepair):
    """Performs Z-score based anomaly repair."""

    ZSCORE_THRESHOLD = 3.0

    def apply_statistical_method(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):
        """Detect outliers and safely repair the affected rows."""
        column = assessment.column_name

        if column not in dataframe.columns:
            return dataframe, 0, {"error": "Column not found."}

        series = dataframe[column]
        if not pd.api.types.is_numeric_dtype(series):
            return dataframe, 0, {
                "message": "Z-score repair requires numeric data."
            }

        metadata_in = getattr(assessment, "metadata", {}) or {}
        if not isinstance(metadata_in, dict):
            return dataframe, 0, {
                "error": "Assessment metadata must be a dictionary."
            }

        human_value = metadata_in.get("final_replacement_value")
        error_rows = metadata_in.get("error_rows", [])

        if error_rows is None:
            error_rows = []
        if not isinstance(error_rows, (list, tuple, set, pd.Index)):
            return dataframe, 0, {
                "error": "Affected rows must be provided as a list-like value."
            }

        if human_value is None:
            # Exclude non-finite values from statistics as well as nulls.
            numeric_values = pd.to_numeric(series, errors="coerce")
            finite_mask = numeric_values.map(
                lambda value: pd.notna(value) and math.isfinite(float(value))
            )
            values = numeric_values[finite_mask]

            if len(values) < 5:
                return dataframe, 0, {
                    "message": "Insufficient data points for Z-score analysis."
                }

            mean = float(values.mean())
            std = float(values.std())
            if not math.isfinite(mean) or not math.isfinite(std) or std == 0:
                return dataframe, 0, {
                    "message": "No usable statistical variation found."
                }

            z_scores = ((numeric_values - mean) / std).abs()
            anomaly_mask = z_scores.gt(self.ZSCORE_THRESHOLD).fillna(False)
            # Use row positions to avoid ambiguous .loc writes with duplicate index labels.
            affected_positions = [
                position
                for position, is_anomaly in enumerate(anomaly_mask.tolist())
                if bool(is_anomaly)
            ]
            replacement_value = float(values.median())
            repair_source = "AI Recommendation"
        else:
            if not error_rows:
                return dataframe, 0, {
                    "message": "No affected rows available for repair."
                }

            try:
                replacement_value = float(human_value)
            except (TypeError, ValueError):
                return dataframe, 0, {
                    "error": "Replacement value must be numeric."
                }
            if not math.isfinite(replacement_value):
                return dataframe, 0, {
                    "error": "Replacement value must be finite."
                }

            # error_rows follows the existing API's index-label convention.
            # A label matching multiple rows intentionally affects each matching row,
            # consistent with the previous .loc behavior.
            row_labels = set(error_rows)
            affected_positions = [
                position
                for position, label in enumerate(dataframe.index)
                if label in row_labels
            ]
            repair_source = "Human Reviewer"

        if not math.isfinite(float(replacement_value)):
            return dataframe, 0, {
                "error": "Calculated replacement value must be finite."
            }

        if not affected_positions:
            return dataframe, 0, {
                "message": "No statistical anomalies found or no supplied rows matched."
            }

        # Stage the assignment on a copy so failed assignments do not mutate input.
        repaired = dataframe.copy(deep=True)
        column_position = repaired.columns.get_loc(column)
        try:
            for position in affected_positions:
                repaired.iloc[position, column_position] = replacement_value
        except (TypeError, ValueError, OverflowError) as exc:
            return dataframe, 0, {
                "error": f"Replacement could not be applied: {exc}"
            }

        affected_labels = [dataframe.index[position] for position in affected_positions]
        result_metadata = {
            "column": column,
            "method": "Z-score Outlier Repair",
            "threshold": self.ZSCORE_THRESHOLD,
            "anomalies_replaced": len(affected_positions),
            "replacement_value": replacement_value,
            "repair_source": repair_source,
            "affected_rows": affected_labels,
        }

        return repaired, len(affected_positions), result_metadata
