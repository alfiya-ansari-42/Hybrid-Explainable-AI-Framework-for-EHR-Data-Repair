"""
IQR Repair

Detects and repairs statistical anomalies using
Interquartile Range (IQR) based outlier detection.

For Statistical Anomalies, the repair candidates are calculated
from the non-anomalous numerical observations. The caller may
choose Mean, Median, or a custom numeric replacement.
"""

import math

import pandas as pd

from modules.common.assessment_result import AssessmentResult

from .base_statistical_repair import BaseStatisticalRepair


class IQRRepair(BaseStatisticalRepair):
    """
    Performs IQR-based anomaly detection and repair.

    Statistical Anomalies are expected to be numerical values.
    IQR is used to identify the affected rows; the selected
    replacement strategy determines which value is written to
    those rows.
    """

    IQR_FACTOR = 1.5

    @staticmethod
    def _numeric_replacement(value):
        """Return a finite numeric replacement or ``None``."""
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return None

        if not math.isfinite(numeric_value):
            return None

        return numeric_value

    @staticmethod
    def _safe_assign(
        dataframe: pd.DataFrame,
        column: str,
        affected_rows,
        replacement_value: float,
    ) -> None:
        """
        Safely assign a numerical replacement.

        Mean/median may produce a float even when the original column
        is integer typed. Promote that column to float only when the
        selected replacement cannot be represented as an integer.
        """
        if (
            pd.api.types.is_integer_dtype(dataframe[column])
            and not float(replacement_value).is_integer()
        ):
            dataframe[column] = dataframe[column].astype(float)

        dataframe.loc[
            affected_rows,
            column,
        ] = replacement_value

    def apply_statistical_method(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):
        """
        Detect outliers using IQR and repair only the affected rows.

        Supported strategies:
          - mean
          - median
          - custom

        ``median`` remains the default when no explicit strategy is
        supplied, preserving the previous behaviour.
        """

        column = assessment.column_name

        if column not in dataframe.columns:
            return dataframe, 0, {
                "error": "Column not found."
            }

        series = dataframe[column]

        if not pd.api.types.is_numeric_dtype(series):
            return dataframe, 0, {
                "message": "IQR repair requires numeric data."
            }

        metadata = assessment.metadata or {}

        explicit_strategy = (
            metadata.get("repair_strategy")
            or metadata.get("replacement_strategy")
        )

        human_value = metadata.get(
            "final_replacement_value"
        )

        # The existing review API supplies the selected numeric value
        # through final_replacement_value. If no explicit strategy
        # accompanies that request, resolve it against the Mean/Median
        # candidates calculated below.
        strategy = (
            str(explicit_strategy).strip().lower()
            if explicit_strategy is not None
            else ("custom" if human_value is not None else "median")
        )

        if strategy not in {"mean", "median", "custom"}:
            return dataframe, 0, {
                "error": (
                    "Unsupported statistical repair strategy. "
                    "Use mean, median, or custom."
                )
            }

        error_rows = metadata.get(
            "error_rows",
            [],
        )

        # Convert to numeric and exclude NaN/inf from all statistical
        # calculations. Statistical Anomalies are numerical by design.
        values = pd.to_numeric(
            series,
            errors="coerce",
        )

        finite_mask = values.notna() & values.map(
            lambda value: math.isfinite(float(value))
        )

        clean_values = values[finite_mask]

        if len(clean_values) < 5:
            return dataframe, 0, {
                "message": (
                    "Insufficient data points "
                    "for IQR analysis."
                )
            }

        # -------------------------------------------------
        # Detect anomalies
        # -------------------------------------------------

        q1 = clean_values.quantile(0.25)
        q3 = clean_values.quantile(0.75)
        iqr = q3 - q1

        lower_bound = (
            q1 - self.IQR_FACTOR * iqr
        )

        upper_bound = (
            q3 + self.IQR_FACTOR * iqr
        )

        anomaly_mask = (
            (values < lower_bound)
            | (values > upper_bound)
        )

        detected_affected_rows = dataframe.index[
            anomaly_mask.fillna(False)
        ].tolist()

        # When the assessment already contains explicitly detected
        # error rows, honor them only if they still refer to rows in
        # the current dataframe and those rows contain finite numeric
        # values. This prevents stale or malformed assessment metadata
        # from causing an invalid assignment or replacing missing data.
        if error_rows:
            valid_index = dataframe.index
            affected_rows = []
            seen_rows = set()
            for row in error_rows:
                try:
                    exists = row in valid_index
                except (TypeError, ValueError):
                    exists = False

                if not exists:
                    continue

                try:
                    current_value = values.loc[row]
                    # Duplicate dataframe index labels can return a
                    # Series; handle them as a group rather than
                    # treating the label as one scalar row.
                    current_values = (
                        current_value.tolist()
                        if isinstance(current_value, pd.Series)
                        else [current_value]
                    )
                    all_finite = all(
                        pd.notna(value) and math.isfinite(float(value))
                        for value in current_values
                    )
                except (TypeError, ValueError, OverflowError):
                    all_finite = False

                try:
                    already_seen = row in seen_rows
                except TypeError:
                    already_seen = True

                if all_finite and not already_seen:
                    affected_rows.append(row)
                    try:
                        seen_rows.add(row)
                    except TypeError:
                        pass
        else:
            affected_rows = detected_affected_rows

        anomaly_count = len(affected_rows)

        if anomaly_count == 0:
            return dataframe, 0, {
                "message": "No IQR anomalies found.",
                "column": column,
                "method": "IQR Outlier Repair",
                "iqr_factor": self.IQR_FACTOR,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
            }

        # -------------------------------------------------
        # Candidate replacement values
        # -------------------------------------------------

        # Calculate candidates from non-anomalous values so the outliers
        # do not influence the values that will replace themselves.
        non_anomalous_values = clean_values[
            ~anomaly_mask.fillna(False)
        ]

        if len(non_anomalous_values) == 0:
            non_anomalous_values = clean_values

        mean_replacement = float(
            non_anomalous_values.mean()
        )

        median_replacement = float(
            non_anomalous_values.median()
        )

        # -------------------------------------------------
        # Resolve selected strategy
        # -------------------------------------------------

        if explicit_strategy is None and human_value is not None:
            reviewed_value = self._numeric_replacement(
                human_value
            )

            if reviewed_value is None:
                return dataframe, 0, {
                    "error": (
                        "Custom replacement value must be "
                        "a finite numeric value."
                    )
                }

            # The current review API sends the selected replacement
            # value rather than a separate strategy field. Match it
            # against the candidates so Mean/Median remain visible in
            # the repair metadata and audit trail.
            if math.isclose(
                reviewed_value,
                mean_replacement,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                strategy = "mean"
            elif math.isclose(
                reviewed_value,
                median_replacement,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                strategy = "median"
            else:
                strategy = "custom"

        if strategy == "mean":
            replacement_value = mean_replacement
            repair_source = "Mean Replacement"

        elif strategy == "median":
            replacement_value = median_replacement
            repair_source = "Median Replacement"

        else:
            if human_value is None:
                return dataframe, 0, {
                    "error": (
                        "A custom numeric replacement value "
                        "is required."
                    )
                }

            replacement_value = self._numeric_replacement(
                human_value
            )

            if replacement_value is None:
                return dataframe, 0, {
                    "error": (
                        "Custom replacement value must be "
                        "a finite numeric value."
                    )
                }

            repair_source = "Custom Value"

        # -------------------------------------------------
        # Apply repair safely
        # -------------------------------------------------

        if not math.isfinite(float(replacement_value)):
            return dataframe, 0, {
                "error": "Replacement value must be finite."
            }

        self._safe_assign(
            dataframe,
            column,
            affected_rows,
            replacement_value,
        )

        metadata_out = {
            "column": column,
            "method": "IQR Outlier Repair",
            "iqr_factor": self.IQR_FACTOR,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "anomalies_replaced": anomaly_count,
            "replacement_value": replacement_value,
            "repair_strategy": strategy,
            "repair_source": repair_source,
            "mean_replacement_value": mean_replacement,
            "median_replacement_value": median_replacement,
            "replacement_candidates": {
                "mean": mean_replacement,
                "median": median_replacement,
            },
            "affected_rows": affected_rows,
        }

        return (
            dataframe,
            anomaly_count,
            metadata_out,
        )
