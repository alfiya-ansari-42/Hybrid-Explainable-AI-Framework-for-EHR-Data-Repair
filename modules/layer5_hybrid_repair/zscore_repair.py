"""
Z-Score Repair

Detects and repairs statistical anomalies using
Z-score based outlier detection.
"""

import pandas as pd

from modules.common.assessment_result import AssessmentResult

from .base_statistical_repair import BaseStatisticalRepair


class ZScoreRepair(BaseStatisticalRepair):
    """
    Performs Z-score based anomaly repair.
    """

    ZSCORE_THRESHOLD = 3.0

    # =====================================================
    # NUMERIC VALUE CONVERSION
    # =====================================================

    @staticmethod
    def _coerce_numeric_value(
        series: pd.Series,
        value,
    ):
        """
        Convert a human-provided replacement value into
        a value compatible with the numeric column.

        Invalid values raise a controlled ValueError
        instead of being assigned as strings.
        """

        if value is None or value is pd.NA:

            raise ValueError(
                "A numeric replacement value is required."
            )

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
                f"'{value}' is not a valid numeric "
                f"value for column '{series.name}'."
            ) from exc

        # -----------------------------------------
        # Integer columns
        # -----------------------------------------

        if pd.api.types.is_integer_dtype(
            series.dtype
        ):

            numeric_float = float(
                numeric_value
            )

            if not numeric_float.is_integer():

                raise ValueError(
                    f"'{value}' is not a valid integer "
                    f"value for column '{series.name}'."
                )

            return int(
                numeric_float
            )

        # -----------------------------------------
        # Floating-point columns
        # -----------------------------------------

        if pd.api.types.is_float_dtype(
            series.dtype
        ):

            return float(
                numeric_value
            )

        # -----------------------------------------
        # Other numeric columns
        # -----------------------------------------

        return numeric_value

    # =====================================================
    # APPLY STATISTICAL METHOD
    # =====================================================

    def apply_statistical_method(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):
        """
        Detect outliers using Z-score and repair only the
        affected rows.
        """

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
        # Validate numeric data
        # -----------------------------------------

        if not pd.api.types.is_numeric_dtype(
            series
        ):

            return dataframe, 0, {
                "message": (
                    "Z-score repair requires "
                    "numeric data."
                )
            }

        # -----------------------------------------
        # Human replacement value
        # -----------------------------------------

        human_value = (
            assessment.metadata.get(
                "final_replacement_value"
            )
        )

        # -----------------------------------------
        # Error rows from assessment
        # -----------------------------------------

        error_rows = (
            assessment.metadata.get(
                "error_rows",
                [],
            )
        )

        # -----------------------------------------
        # Valid values for Z-score calculation
        # -----------------------------------------

        values = series.dropna()

        # =================================================
        # AI / Automatic Repair
        # =================================================

        if human_value is None:

            if len(values) < 5:

                return dataframe, 0, {
                    "message": (
                        "Insufficient data points "
                        "for Z-score analysis."
                    )
                }

            # -----------------------------------------
            # Calculate mean and standard deviation
            # -----------------------------------------

            mean = values.mean()
            std = values.std()

            if pd.isna(std) or std == 0:

                return dataframe, 0, {
                    "message": (
                        "No statistical variation found."
                    )
                }

            # -----------------------------------------
            # Calculate Z-scores
            # -----------------------------------------

            z_scores = (
                (series - mean) / std
            ).abs()

            anomaly_mask = (
                z_scores
                > self.ZSCORE_THRESHOLD
            )

            affected_rows = (
                dataframe.index[
                    anomaly_mask
                ].tolist()
            )

            # -----------------------------------------
            # Median replacement
            # -----------------------------------------

            replacement_value = (
                series.median()
            )

            if pd.isna(
                replacement_value
            ):

                return dataframe, 0, {
                    "message": (
                        "Unable to calculate a "
                        "valid median replacement."
                    )
                }

            repair_source = (
                "AI Recommendation"
            )

        # =================================================
        # Human Repair
        # =================================================

        else:

            if not error_rows:

                return dataframe, 0, {
                    "message": (
                        "No affected rows available "
                        "for repair."
                    )
                }

            # -----------------------------------------
            # Keep only rows that still exist
            # -----------------------------------------

            affected_rows = [
                row
                for row in error_rows
                if row in dataframe.index
            ]

            if not affected_rows:

                return dataframe, 0, {
                    "message": (
                        "None of the affected rows "
                        "exist in the current dataset."
                    )
                }

            # -----------------------------------------
            # Validate human numeric value
            # -----------------------------------------

            try:

                replacement_value = (
                    self._coerce_numeric_value(
                        series,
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
        # Count anomalies
        # -----------------------------------------

        anomaly_count = len(
            affected_rows
        )

        if anomaly_count == 0:

            return dataframe, 0, {
                "message": (
                    "No statistical anomalies found."
                ),
                "affected_rows":
                    [],
            }

        # -----------------------------------------
        # Apply replacement safely
        # -----------------------------------------

        try:

            dataframe.loc[
                affected_rows,
                column,
            ] = replacement_value

        except (
            TypeError,
            ValueError,
        ) as exc:

            return dataframe, 0, {
                "error": (
                    f"Unable to apply replacement "
                    f"value '{replacement_value}' "
                    f"to column '{column}'. "
                    f"Expected dtype: "
                    f"{series.dtype}. "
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
        # Verify repaired values
        # -----------------------------------------

        repaired_values = pd.to_numeric(
            dataframe.loc[
                affected_rows,
                column,
            ],
            errors="coerce",
        )

        invalid_results = int(
            repaired_values.isna().sum()
        )

        if invalid_results > 0:

            return dataframe, 0, {
                "error": (
                    "Z-score replacement produced "
                    "invalid numeric values."
                ),
                "column": column,
                "affected_rows":
                    affected_rows,
                "invalid_results":
                    invalid_results,
            }

        # -----------------------------------------
        # Metadata
        # -----------------------------------------

        metadata = {
            "column":
                column,

            "method":
                "Z-score Outlier Repair",

            "threshold":
                self.ZSCORE_THRESHOLD,

            "anomalies_replaced":
                anomaly_count,

            "replacement_value":
                replacement_value,

            "repair_source":
                repair_source,

            "affected_rows":
                affected_rows,

            "column_dtype":
                str(
                    dataframe[column].dtype
                ),

            "actual_repaired_count":
                anomaly_count,
        }

        # -----------------------------------------
        # Return
        # -----------------------------------------

        return (
            dataframe,
            anomaly_count,
            metadata,
        )