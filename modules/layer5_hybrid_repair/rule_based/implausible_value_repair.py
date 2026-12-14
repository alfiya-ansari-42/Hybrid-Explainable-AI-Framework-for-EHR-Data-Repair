"""
Implausible Value Repair

Repairs clinically implausible numeric values using
healthcare domain rules and context-aware replacement
strategies.
"""

import pandas as pd

from modules.common.assessment_result import AssessmentResult

from .base_rule_repair import BaseRuleRepair


class ImplausibleValueRepair(BaseRuleRepair):
    """
    Handles implausible value correction.

    Age-specific repair strategy:
        - Missing values only -> mean of valid values
        - Outliers only -> median of valid, non-outlier values
        - Missing + outliers -> median of valid, non-outlier values
        - No missing/outliers -> no repair

    For other clinically implausible numeric columns, the
    existing median-based replacement behavior is retained.
    """

    # =====================================================
    # HUMAN VALUE CONVERSION
    # =====================================================

    @staticmethod
    def _coerce_numeric_value(
        series: pd.Series,
        value,
    ):
        """
        Convert a human-provided replacement value into
        a numeric value compatible with the column dtype.
        """

        if value is None or value is pd.NA:
            raise ValueError(
                "A replacement value is required."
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
        # Ensure scalar value
        # -----------------------------------------

        if not isinstance(
            numeric_value,
            (int, float)
        ):
            try:
                numeric_value = numeric_value.item()
            except (
                AttributeError,
                ValueError,
            ):
                pass

        # -----------------------------------------
        # Integer columns
        # -----------------------------------------

        if pd.api.types.is_integer_dtype(
            series.dtype
        ):

            try:
                numeric_float = float(
                    numeric_value
                )
            except (
                TypeError,
                ValueError,
            ) as exc:

                raise ValueError(
                    f"'{value}' is not a valid integer "
                    f"value for column '{series.name}'."
                ) from exc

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

            try:
                return float(
                    numeric_value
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
        # Other numeric columns
        # -----------------------------------------

        return numeric_value

    # =====================================================
    # AGE REPAIR STRATEGY
    # =====================================================

    @staticmethod
    def _calculate_age_replacement(
        series: pd.Series,
        iqr_multiplier: float = 1.5,
        iqr_outlier_rows=None,
    ):
        """
        Determine the appropriate replacement value for age.

        Rules:
            Missing only:
                mean of valid ages

            Outliers only:
                median of valid, non-outlier ages

            Missing + outliers:
                median of valid, non-outlier ages

        Missing values are not treated as statistical
        outliers.
        """

        # -----------------------------------------
        # Missing values
        # -----------------------------------------

        missing_mask = series.isna()

        # -----------------------------------------
        # Clinical validity
        #
        # Age outside 0-120 is clinically implausible.
        # -----------------------------------------

        clinical_invalid_mask = (
            (series < 0)
            | (series > 120)
        )

        # -----------------------------------------
        # Statistical outlier detection
        #
        # IQR method is applied only to non-missing,
        # clinically valid ages.
        # -----------------------------------------

        valid_for_statistics = series[
            ~missing_mask
            & ~clinical_invalid_mask
        ]

        statistical_outlier_mask = pd.Series(
            False,
            index=series.index,
        )

        if len(valid_for_statistics) >= 4:

            q1 = valid_for_statistics.quantile(0.25)
            q3 = valid_for_statistics.quantile(0.75)

            iqr = q3 - q1

            if iqr > 0:

                lower_bound = q1 - (float(iqr_multiplier) * iqr)
                upper_bound = q3 + (float(iqr_multiplier) * iqr)

                statistical_outlier_mask = (
                    (series < lower_bound)
                    | (series > upper_bound)
                )

                statistical_outlier_mask = (
                    statistical_outlier_mask
                    & ~missing_mask
                    & ~clinical_invalid_mask
                )

        # Keep the exact IQR rows selected during assessment as well.
        # This ensures repair uses the same screening result even when
        # clinical-invalid values influenced the detector's quartiles.
        if iqr_outlier_rows:
            statistical_outlier_mask |= pd.Series(
                series.index.isin(set(iqr_outlier_rows)),
                index=series.index,
            )

        # -----------------------------------------
        # All problematic rows
        # -----------------------------------------

        problem_mask = (
            missing_mask
            | clinical_invalid_mask
            | statistical_outlier_mask
        )

        missing_count = int(
            missing_mask.sum()
        )

        outlier_count = int(
            (
                clinical_invalid_mask
                | statistical_outlier_mask
            ).sum()
        )

        # -----------------------------------------
        # No problem
        # -----------------------------------------

        if not problem_mask.any():

            return {
                "replacement": None,
                "missing_mask": missing_mask,
                "outlier_mask": (
                    clinical_invalid_mask
                    | statistical_outlier_mask
                ),
                "missing_count": 0,
                "outlier_count": 0,
                "strategy": "No repair required.",
            }

        # -----------------------------------------
        # Values used for statistics
        #
        # Exclude:
        #   - missing values
        #   - clinically invalid values
        #   - statistical outliers
        # -----------------------------------------

        clean_values = series[
            ~missing_mask
            & ~clinical_invalid_mask
            & ~statistical_outlier_mask
        ]

        if clean_values.empty:

            return {
                "replacement": None,
                "missing_mask": missing_mask,
                "outlier_mask": (
                    clinical_invalid_mask
                    | statistical_outlier_mask
                ),
                "missing_count": missing_count,
                "outlier_count": outlier_count,
                "strategy": (
                    "Unable to calculate replacement: "
                    "no valid values remain."
                ),
            }

        # -----------------------------------------
        # Missing + outlier
        # -----------------------------------------

        if (
            missing_count > 0
            and outlier_count > 0
        ):

            replacement = clean_values.median()

            strategy = (
                "Missing values and statistical/"
                "clinically implausible values are "
                "replaced with the median of valid "
                "non-outlier ages."
            )

        # -----------------------------------------
        # Missing only
        # -----------------------------------------

        elif missing_count > 0:

            replacement = clean_values.mean()

            strategy = (
                "Missing ages are replaced with "
                "the mean of valid ages."
            )

        # -----------------------------------------
        # Outliers only
        # -----------------------------------------

        else:

            replacement = clean_values.median()

            strategy = (
                "Statistical/clinically implausible "
                "ages are replaced with the median "
                "of valid non-outlier ages."
            )

        return {
            "replacement": replacement,
            "missing_mask": missing_mask,
            "outlier_mask": (
                clinical_invalid_mask
                | statistical_outlier_mask
            ),
            "missing_count": missing_count,
            "outlier_count": outlier_count,
            "strategy": strategy,
        }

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
        # Validate numeric column
        # -----------------------------------------

        if not pd.api.types.is_numeric_dtype(
            series
        ):

            return dataframe, 0, {
                "message":
                    "Column is not numeric."
            }

        # -----------------------------------------
        # Determine clinical rule
        # -----------------------------------------

        column_name = column.lower()

        invalid_mask = pd.Series(
            False,
            index=dataframe.index,
        )

        clinical_rule = None

        is_age_column = "age" in column_name

        if is_age_column:

            invalid_mask = (
                (series < 0)
                | (series > 120)
            )

            clinical_rule = (
                "Age must be between 0 and 120."
            )

        elif (
            "heart" in column_name
            or column_name == "hr"
            or "pulse" in column_name
        ):

            invalid_mask = (
                (series < 20)
                | (series > 250)
            )

            clinical_rule = (
                "Heart rate / pulse must be "
                "between 20 and 250."
            )

        elif (
            "temperature" in column_name
            or "temp" in column_name
        ):

            invalid_mask = (
                (series < 25)
                | (series > 45)
            )

            clinical_rule = (
                "Temperature must be between "
                "25 and 45."
            )

        elif "weight" in column_name:

            invalid_mask = (
                (series <= 0)
                | (series > 500)
            )

            clinical_rule = (
                "Weight must be greater than 0 "
                "and no more than 500."
            )

        elif "height" in column_name:

            invalid_mask = (
                (series <= 0)
                | (series > 300)
            )

            clinical_rule = (
                "Height must be greater than 0 "
                "and no more than 300."
            )

        else:

            return dataframe, 0, {
                "message":
                    "No predefined clinical rule available."
            }

        # -----------------------------------------
        # AGE-SPECIFIC ANALYSIS
        #
        # Scan the entire age column so that
        # missing values and statistical outliers
        # are considered together.
        # -----------------------------------------

        age_analysis = None

        if is_age_column:

            age_analysis = (
                self._calculate_age_replacement(
                    series,
                    iqr_multiplier=float(
                        assessment.metadata.get("iqr_multiplier", 1.5)
                    ),
                    iqr_outlier_rows=assessment.metadata.get(
                        "iqr_outlier_rows", []
                    ),
                )
            )

            age_missing_mask = (
                age_analysis["missing_mask"]
            )

            age_outlier_mask = (
                age_analysis["outlier_mask"]
            )

            combined_age_problem_mask = (
                age_missing_mask
                | age_outlier_mask
            )

            # -----------------------------------------
            # Determine rows reported by assessment.
            #
            # If assessment supplied error rows,
            # preserve them but also include all
            # age-specific missing/outlier rows so
            # the complete age column is repaired.
            # -----------------------------------------

            error_rows = (
                assessment.metadata.get(
                    "error_rows",
                    [],
                )
            )

            assessment_rows = set(
                row
                for row in error_rows
                if row in dataframe.index
            )

            detected_age_rows = set(
                dataframe.index[
                    combined_age_problem_mask
                ].tolist()
            )

            affected_rows = list(
                assessment_rows
                | detected_age_rows
            )

            affected_rows = [
                row
                for row in dataframe.index
                if row in affected_rows
            ]

            missing_rows = [
                row
                for row in affected_rows
                if bool(
                    age_missing_mask.loc[row]
                )
            ]

            outlier_rows = [
                row
                for row in affected_rows
                if bool(
                    age_outlier_mask.loc[row]
                )
            ]

            missing_count = len(
                missing_rows
            )

            outlier_count = len(
                outlier_rows
            )

            invalid_count = len(
                affected_rows
            )

            # -----------------------------------------
            # No age issues
            # -----------------------------------------

            if invalid_count == 0:

                return dataframe, 0, {
                    "message":
                        "No missing or implausible "
                        "age values found.",
                    "affected_rows":
                        [],
                }

        else:

            # -----------------------------------------
            # Determine affected rows for other
            # implausible numeric columns
            # -----------------------------------------

            error_rows = (
                assessment.metadata.get(
                    "error_rows",
                    [],
                )
            )

            assessed_iqr_rows = set(
                assessment.metadata.get("iqr_outlier_rows", [])
            )

            if error_rows:

                affected_rows = [
                    row
                    for row in error_rows
                    if row in dataframe.index
                    and (
                        bool(invalid_mask.loc[row])
                        or row in assessed_iqr_rows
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
            # No implausible values
            # -----------------------------------------

            if invalid_count == 0:

                return dataframe, 0, {
                    "message":
                        "No implausible values found.",
                    "affected_rows":
                        [],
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

            repair_strategy = (
                "Human-provided replacement value."
            )

        # -----------------------------------------
        # Age Automatic Replacement
        # -----------------------------------------

        elif is_age_column:

            replacement = (
                age_analysis["replacement"]
            )

            if replacement is None:

                return dataframe, 0, {
                    "error":
                        age_analysis["strategy"],
                    "column":
                        column,
                    "affected_rows":
                        affected_rows,
                }

            # Ensure replacement is compatible
            # with the age column dtype.

            replacement = (
                self._coerce_numeric_value(
                    series,
                    replacement,
                )
            )

            repair_source = (
                "Age Repair Strategy"
            )

            repair_strategy = (
                age_analysis["strategy"]
            )

        # -----------------------------------------
        # Other Automatic Replacement
        # -----------------------------------------

        else:

            iqr_invalid_mask = pd.Series(
                series.index.isin(assessed_iqr_rows),
                index=series.index,
            )

            valid_values = series[
                ~invalid_mask & ~iqr_invalid_mask
            ]

            if valid_values.empty:

                return dataframe, 0, {
                    "error":
                        "No valid numeric values are "
                        "available to calculate a "
                        "replacement.",
                    "column": column,
                    "affected_rows":
                        affected_rows,
                }

            replacement = (
                valid_values.median()
            )

            repair_source = (
                "AI Recommendation"
            )

            repair_strategy = (
                "Clinical plausibility rule "
                "with median replacement."
            )

        # -----------------------------------------
        # Final safety check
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
        # Metadata
        # -----------------------------------------

        metadata = {
            "column":
                column,

            "invalid_values_replaced":
                invalid_count,

            "replacement_value":
                replacement,

            "affected_rows":
                affected_rows,

            "method":
                repair_strategy,

            "clinical_rule":
                clinical_rule,

            "repair_source":
                repair_source,

            "column_dtype":
                str(
                    dataframe[column].dtype
                ),

            "actual_repaired_count":
                invalid_count,
        }

        # -----------------------------------------
        # Additional age-specific metadata
        # -----------------------------------------

        if is_age_column:

            metadata.update({
                "missing_values_replaced":
                    missing_count,

                "outlier_values_replaced":
                    outlier_count,

                "missing_rows":
                    missing_rows,

                "outlier_rows":
                    outlier_rows,

                "age_repair_strategy":
                    age_analysis["strategy"],
            })

        # -----------------------------------------
        # Return
        # -----------------------------------------

        return (
            dataframe,
            invalid_count,
            metadata,
        )