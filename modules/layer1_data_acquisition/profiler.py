
"""
Dataset Profiler

Generates dataset-level and column-level descriptive statistics,
value distributions, and data-quality profiling information.

The profiling output is intended to support:
    1. Dataset-wide AI diagnosis.
    2. Column-wise data-quality analysis.
    3. Interactive frontend visualizations.
    4. Explainable taxonomy recommendations.

All statistical calculations are performed using Pandas.
The LLM is not responsible for calculating statistics.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from modules.common.ehr_dataset import EHRDataset


class DatasetProfiler:
    """
    Profiles an EHR dataset and stores the results
    inside the EHRDataset object.
    """

    TOP_VALUE_LIMIT = 20
    HISTOGRAM_BINS = 10

    @staticmethod
    def profile(dataset: EHRDataset) -> EHRDataset:
        """
        Generate complete dataset and column profiles.

        Parameters
        ----------
        dataset : EHRDataset
            Dataset to profile.

        Returns
        -------
        EHRDataset
            Updated dataset containing the profile.
        """

        dataframe = dataset.current_data

        if dataframe is None:
            raise ValueError("Dataset contains no dataframe.")

        profile = {
            "dataset": DatasetProfiler._dataset_summary(dataframe),
            "columns": DatasetProfiler._column_profiles(dataframe),
        }

        dataset.profile = profile

        return dataset

    # ==========================================================
    # DATASET SUMMARY
    # ==========================================================

    @staticmethod
    def _dataset_summary(
        dataframe: pd.DataFrame,
    ) -> Dict[str, Any]:

        total_rows = len(dataframe)
        total_columns = len(dataframe.columns)
        total_cells = total_rows * total_columns

        missing_values = int(
            dataframe.isna().sum().sum()
        )

        duplicate_rows = int(
            dataframe.duplicated().sum()
        )

        return {
            "rows": total_rows,
            "columns": total_columns,
            "total_cells": total_cells,
            "missing_values": missing_values,
            "missing_percentage": (
                round(missing_values / total_cells * 100, 2)
                if total_cells > 0
                else 0.0
            ),
            "duplicate_rows": duplicate_rows,
            "memory_usage_mb": round(
                dataframe.memory_usage(deep=True).sum()
                / (1024 * 1024),
                2,
            ),
        }

    # ==========================================================
    # COLUMN PROFILES
    # ==========================================================

    @staticmethod
    def _column_profiles(
        dataframe: pd.DataFrame,
    ) -> Dict[str, Dict[str, Any]]:

        profiles = {}

        for column in dataframe.columns:

            series = dataframe[column]

            profile = DatasetProfiler._base_column_profile(series)

            if pd.api.types.is_numeric_dtype(series):

                profile["column_category"] = "numerical"

                profile.update(
                    DatasetProfiler._numerical_profile(series)
                )

            elif pd.api.types.is_datetime64_any_dtype(series):

                profile["column_category"] = "datetime"

                profile.update(
                    DatasetProfiler._datetime_profile(series)
                )

            else:

                profile["column_category"] = "categorical"

                profile.update(
                    DatasetProfiler._categorical_profile(series)
                )

            profile["identifier_analysis"] = (
                DatasetProfiler._identifier_profile(
                    series,
                    column,
                )
            )

            profiles[str(column)] = profile

        return profiles

    # ==========================================================
    # BASE COLUMN PROFILE
    # ==========================================================

    @staticmethod
    def _base_column_profile(
        series: pd.Series,
    ) -> Dict[str, Any]:

        total_records = len(series)

        missing_count = int(series.isna().sum())

        non_null_count = int(series.notna().sum())

        unique_count = int(
            series.nunique(dropna=True)
        )

        return {
            "data_type": str(series.dtype),
            "total_records": total_records,
            "missing_values": missing_count,
            "missing_percentage": (
                round(missing_count / total_records * 100, 2)
                if total_records > 0
                else 0.0
            ),
            "non_null_values": non_null_count,
            "non_null_percentage": (
                round(non_null_count / total_records * 100, 2)
                if total_records > 0
                else 0.0
            ),
            "unique_values": unique_count,
            "uniqueness_percentage": (
                round(unique_count / non_null_count * 100, 2)
                if non_null_count > 0
                else 0.0
            ),
        }

    # ==========================================================
    # NUMERICAL PROFILE
    # ==========================================================

    @staticmethod
    def _numerical_profile(
        series: pd.Series,
    ) -> Dict[str, Any]:

        numeric = pd.to_numeric(
            series,
            errors="coerce",
        ).dropna()

        if numeric.empty:
            return {
                "statistics": None,
                "distribution": {
                    "histogram": [],
                    "outlier_count_iqr": 0,
                },
            }

        q1 = float(numeric.quantile(0.25))
        q2 = float(numeric.quantile(0.50))
        q3 = float(numeric.quantile(0.75))

        iqr = q3 - q1

        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)

        outlier_count = int(
            (
                (numeric < lower_bound)
                | (numeric > upper_bound)
            ).sum()
        )

        histogram = DatasetProfiler._histogram(numeric)

        statistics = {
            "minimum": DatasetProfiler._safe_float(numeric.min()),
            "maximum": DatasetProfiler._safe_float(numeric.max()),
            "mean": DatasetProfiler._safe_float(numeric.mean()),
            "median": DatasetProfiler._safe_float(numeric.median()),
            "standard_deviation": DatasetProfiler._safe_float(numeric.std()),
            "variance": DatasetProfiler._safe_float(numeric.var()),
            "q1": DatasetProfiler._safe_float(q1),
            "q2": DatasetProfiler._safe_float(q2),
            "q3": DatasetProfiler._safe_float(q3),
            "iqr": DatasetProfiler._safe_float(iqr),
            "lower_iqr_bound": DatasetProfiler._safe_float(lower_bound),
            "upper_iqr_bound": DatasetProfiler._safe_float(upper_bound),
        }

        return {
            "statistics": statistics,
            "distribution": {
                "histogram": histogram,
                "outlier_count_iqr": outlier_count,
                "outlier_percentage_iqr": round(
                    outlier_count / len(numeric) * 100,
                    2,
                ),
            },
        }

    # ==========================================================
    # HISTOGRAM
    # ==========================================================

    @staticmethod
    def _histogram(
        series: pd.Series,
    ) -> List[Dict[str, Any]]:

        values = series.dropna().to_numpy(dtype=float)

        if len(values) == 0:
            return []

        if len(np.unique(values)) == 1:
            return [{
                "bin_start": DatasetProfiler._safe_float(values[0]),
                "bin_end": DatasetProfiler._safe_float(values[0]),
                "count": int(len(values)),
            }]

        counts, edges = np.histogram(
            values,
            bins=min(
                DatasetProfiler.HISTOGRAM_BINS,
                len(np.unique(values)),
            ),
        )

        histogram = []

        for index, count in enumerate(counts):

            histogram.append({
                "bin_start": DatasetProfiler._safe_float(
                    edges[index]
                ),
                "bin_end": DatasetProfiler._safe_float(
                    edges[index + 1]
                ),
                "count": int(count),
            })

        return histogram

    # ==========================================================
    # CATEGORICAL PROFILE
    # ==========================================================

    @staticmethod
    def _categorical_profile(
        series: pd.Series,
    ) -> Dict[str, Any]:

        value_counts = series.value_counts(
            dropna=False,
        )

        total_records = len(series)

        unique_values = int(
            series.nunique(dropna=True)
        )

        top_values = []

        for value, count in value_counts.head(
            DatasetProfiler.TOP_VALUE_LIMIT
        ).items():

            is_missing = bool(pd.isna(value))

            top_values.append({
                "value": (
                    "<MISSING>"
                    if is_missing
                    else str(value)
                ),
                "count": int(count),
                "percentage": (
                    round(count / total_records * 100, 2)
                    if total_records > 0
                    else 0.0
                ),
                "is_missing": is_missing,
            })

        return {
            "value_counts": top_values,
            "value_counts_total": int(len(value_counts)),
            "value_counts_truncated": (
                len(value_counts) > DatasetProfiler.TOP_VALUE_LIMIT
            ),
            "unique_value_sample": [
                str(value)
                for value in series.dropna().unique()[
                    :DatasetProfiler.TOP_VALUE_LIMIT
                ]
            ],
        }

    # ==========================================================
    # DATETIME PROFILE
    # ==========================================================

    @staticmethod
    def _datetime_profile(
        series: pd.Series,
    ) -> Dict[str, Any]:

        dates = series.dropna()

        if dates.empty:

            return {
                "statistics": {
                    "earliest": None,
                    "latest": None,
                },
                "distribution": [],
            }

        earliest = dates.min()
        latest = dates.max()

        date_counts = (
            dates
            .dt.floor("D")
            .value_counts()
            .sort_index()
        )

        distribution = [
            {
                "date": str(date.date()),
                "count": int(count),
            }
            for date, count in date_counts.items()
        ]

        return {
            "statistics": {
                "earliest": earliest.isoformat(),
                "latest": latest.isoformat(),
                "unique_dates": int(
                    dates.dt.floor("D").nunique()
                ),
            },
            "distribution": distribution[:365],
            "distribution_truncated": len(distribution) > 365,
        }

    # ==========================================================
    # IDENTIFIER PROFILE
    # ==========================================================

    @staticmethod
    def _identifier_profile(
        series: pd.Series,
        column_name: str,
    ) -> Dict[str, Any]:

        non_null = series.dropna()

        total = len(non_null)

        unique = int(non_null.nunique())

        repeated_count = total - unique

        duplicate_frequency = (
            non_null.value_counts()
            .loc[lambda counts: counts > 1]
        )

        identifier_keywords = (
            "id",
            "identifier",
            "code",
            "key",
        )

        name_suggests_identifier = any(
            keyword in str(column_name).lower()
            for keyword in identifier_keywords
        )

        return {
            "name_suggests_identifier": name_suggests_identifier,
            "unique_values": unique,
            "repeated_values": repeated_count,
            "duplicate_value_groups": int(
                len(duplicate_frequency)
            ),
            "is_unique": bool(
                total > 0 and unique == total
            ),
        }

    # ==========================================================
    # SAFE NUMERICAL CONVERSION
    # ==========================================================

    @staticmethod
    def _safe_float(value: Any):

        if pd.isna(value):
            return None

        result = float(value)

        if not np.isfinite(result):
            return None

        return round(result, 6)
