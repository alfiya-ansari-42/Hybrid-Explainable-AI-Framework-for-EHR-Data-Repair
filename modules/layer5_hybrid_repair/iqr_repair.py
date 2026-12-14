
"""
IQR Repair

Detects and repairs statistical anomalies using
Interquartile Range (IQR) based outlier detection.

For Statistical Anomalies, the repair candidates are calculated
from the non-anomalous numerical observations. The caller may
choose Mean, Median, or a custom numeric replacement.
"""

import math

import numpy as np
import pandas as pd

from modules.common.assessment_result import AssessmentResult

from .base_statistical_repair import BaseStatisticalRepair


class IQRRepair(BaseStatisticalRepair):
    """
    Performs IQR-based anomaly detection and repair.

    Statistical Anomalies are numerical values. Numeric columns
    containing numbers stored as strings are also supported.

    IQR identifies affected rows; the selected replacement strategy
    determines which value is written to those rows.
    """

    IQR_FACTOR = 1.5

    @staticmethod
    def _numeric_replacement(value):
        """Return a finite numeric replacement or None."""
        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError):
            return None

        if not math.isfinite(numeric_value):
            return None

        return numeric_value

    @staticmethod
    def _safe_assign(dataframe, column, affected_rows, replacement_value):
        """
        Assign a numerical replacement without causing integer
        truncation or incompatible-dtype assignment problems.
        """
        replacement_value = float(replacement_value)

        if pd.api.types.is_integer_dtype(dataframe[column].dtype):
            if not replacement_value.is_integer():
                dataframe[column] = dataframe[column].astype(float)

        dataframe.loc[affected_rows, column] = replacement_value

    @staticmethod
    def _resolve_rows(requested_rows, dataframe):
        """
        Resolve supplied affected-row identifiers against the
        dataframe index, preserving row order and removing duplicates.
        """
        if requested_rows is None:
            return []

        affected_rows = []
        seen = set()
        valid_index = dataframe.index

        for requested in requested_rows:
            try:
                if requested in valid_index:
                    actual_index = requested
                else:
                    actual_index = next(
                        (
                            candidate
                            for candidate in valid_index
                            if str(candidate) == str(requested)
                        ),
                        None,
                    )
            except (TypeError, ValueError):
                actual_index = None

            if actual_index is None:
                continue

            try:
                if actual_index in seen:
                    continue
                seen.add(actual_index)
            except TypeError:
                continue

            affected_rows.append(actual_index)

        return affected_rows

    def apply_statistical_method(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):
        """
        Detect outliers using IQR and repair the affected rows.

        Supported strategies:
          - mean
          - median
          - custom

        Median remains the default when no strategy is specified.
        """
        if dataframe is None or dataframe.empty:
            return dataframe, 0, {
                "error": "The dataset is empty.",
            }

        column = getattr(assessment, "column_name", None)

        if not column or column not in dataframe.columns:
            return dataframe, 0, {
                "error": f"Column not found: {column!r}.",
            }

        series = dataframe[column]
        metadata = getattr(assessment, "metadata", None)

        if not isinstance(metadata, dict):
            metadata = {}

        explicit_strategy = (
            metadata.get("repair_strategy")
            or metadata.get("replacement_strategy")
        )

        human_value = metadata.get("final_replacement_value")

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
                ),
            }

        # -------------------------------------------------
        # Convert values safely
        # -------------------------------------------------
        #
        # Numeric strings such as "120" and "4500" are
        # accepted. Arbitrary categorical text is rejected.
        # The original dataframe is not modified by this
        # conversion; values are assigned only during repair.
        # -------------------------------------------------

        values = pd.to_numeric(series, errors="coerce")

        finite_mask = values.notna() & np.isfinite(values)

        # Reject genuine non-numeric text instead of silently
        # interpreting a mixed categorical column as numeric.
        original_present = series.notna()
        invalid_numeric = original_present & values.isna()

        if invalid_numeric.any():
            return dataframe, 0, {
                "error": (
                    f"IQR repair requires numeric data. "
                    f"Column '{column}' contains non-numeric values."
                ),
                "column": column,
                "method": "IQR Outlier Repair",
                "invalid_value_count": int(invalid_numeric.sum()),
            }

        clean_values = values[finite_mask]

        if len(clean_values) < 5:
            return dataframe, 0, {
                "message": "Insufficient data points for IQR analysis.",
                "column": column,
                "method": "IQR Outlier Repair",
                "valid_numeric_count": int(len(clean_values)),
            }

        # -------------------------------------------------
        # Detect anomalies using IQR
        # -------------------------------------------------

        q1 = clean_values.quantile(0.25)
        q3 = clean_values.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - self.IQR_FACTOR * iqr
        upper_bound = q3 + self.IQR_FACTOR * iqr

        anomaly_mask = (
            (values < lower_bound) | (values > upper_bound)
        ) & finite_mask

        detected_affected_rows = dataframe.index[
            anomaly_mask
        ].tolist()

        # -------------------------------------------------
        # Resolve affected rows from assessment metadata
        # -------------------------------------------------

        error_rows = metadata.get(
            "error_rows",
            metadata.get(
                "affected_row_indices",
                metadata.get("affected_rows", []),
            ),
        )

        if error_rows:
            requested_rows = self._resolve_rows(
                error_rows,
                dataframe,
            )

            # Only repair rows that still contain finite numerical
            # values and are actual IQR outliers. This avoids using
            # stale assessment indices to overwrite normal values.
            affected_rows = []

            for row in requested_rows:
                try:
                    row_positions = np.flatnonzero(
                        dataframe.index == row
                    )

                    if len(row_positions) == 0:
                        continue

                    # Use the label to check whether the row is an
                    # IQR outlier. Duplicate labels are handled by
                    # including the label when at least one instance
                    # is anomalous; assignment applies to that label.
                    if bool(anomaly_mask.loc[row].any()) if isinstance(
                        anomaly_mask.loc[row], pd.Series
                    ) else bool(anomaly_mask.loc[row]):
                        affected_rows.append(row)

                except (KeyError, TypeError, ValueError):
                    continue
        else:
            affected_rows = detected_affected_rows

        # Ensure that the output row list contains no duplicates.
        affected_rows = list(dict.fromkeys(affected_rows))
        anomaly_count = len(affected_rows)

        base_metadata = {
            "column": column,
            "method": "IQR Outlier Repair",
            "iqr_factor": self.IQR_FACTOR,
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "detected_anomaly_count": len(detected_affected_rows),
            "affected_rows": affected_rows,
            "anomalies_replaced": 0,
        }

        if anomaly_count == 0:
            base_metadata["message"] = "No IQR anomalies found."
            return dataframe, 0, base_metadata

        # -------------------------------------------------
        # Calculate replacement candidates
        # -------------------------------------------------
        #
        # Calculate candidates from non-anomalous observations
        # so extreme values do not influence their replacements.
        # -------------------------------------------------

        non_anomalous_values = clean_values[
            ~anomaly_mask.loc[clean_values.index]
        ]

        if non_anomalous_values.empty:
            non_anomalous_values = clean_values

        mean_replacement = float(non_anomalous_values.mean())
        median_replacement = float(non_anomalous_values.median())

        # -------------------------------------------------
        # Resolve the selected strategy
        # -------------------------------------------------

        if explicit_strategy is None and human_value is not None:
            reviewed_value = self._numeric_replacement(human_value)

            if reviewed_value is None:
                return dataframe, 0, {
                    **base_metadata,
                    "error": (
                        "Custom replacement value must be "
                        "a finite numeric value."
                    ),
                }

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
                    **base_metadata,
                    "error": (
                        "A custom numeric replacement value is required."
                    ),
                }

            replacement_value = self._numeric_replacement(human_value)

            if replacement_value is None:
                return dataframe, 0, {
                    **base_metadata,
                    "error": (
                        "Custom replacement value must be "
                        "a finite numeric value."
                    ),
                }

            repair_source = "Custom Value"

        if not math.isfinite(float(replacement_value)):
            return dataframe, 0, {
                **base_metadata,
                "error": "Replacement value must be finite.",
            }

        # -------------------------------------------------
        # Apply repair
        # -------------------------------------------------

        try:
            # Numeric strings require numeric conversion before
            # assigning a numeric replacement.
            if not pd.api.types.is_numeric_dtype(dataframe[column].dtype):
                dataframe[column] = values

            self._safe_assign(
                dataframe,
                column,
                affected_rows,
                replacement_value,
            )

        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            return dataframe, 0, {
                **base_metadata,
                "error": f"Unable to apply statistical repair: {exc}",
            }

        metadata_out = {
            **base_metadata,
            "anomalies_replaced": anomaly_count,
            "replacement_value": float(replacement_value),
            "repair_strategy": strategy,
            "repair_source": repair_source,
            "mean_replacement_value": mean_replacement,
            "median_replacement_value": median_replacement,
            "replacement_candidates": {
                "mean": mean_replacement,
                "median": median_replacement,
            },
            "affected_rows": affected_rows,
            "message": (
                f"Successfully repaired {anomaly_count} statistical "
                f"anomalies in '{column}' using {repair_source.lower()}."
            ),
        }

        return dataframe, anomaly_count, metadata_out
