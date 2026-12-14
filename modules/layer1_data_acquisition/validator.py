"""
Dataset Validator

Performs basic validation on an EHR dataset before it
enters the quality assessment pipeline.
"""

from typing import List

import pandas as pd

from modules.common.ehr_dataset import EHRDataset
from modules.common.validation_result import ValidationResult


class DatasetValidator:
    """
    Validates an EHR dataset.
    """

    @staticmethod
    def validate(dataset: EHRDataset) -> ValidationResult:
        """
        Validate the dataset.

        Parameters
        ----------
        dataset : EHRDataset
            Dataset to validate.

        Returns
        -------
        ValidationResult
            Validation outcome.
        """

        result = ValidationResult(is_valid=True)

        dataframe = dataset.current_data

        DatasetValidator._validate_empty_dataframe(
            dataframe,
            result,
        )

        if result.has_errors:
            return result

        DatasetValidator._validate_column_names(
            dataframe,
            result,
        )

        DatasetValidator._validate_duplicate_columns(
            dataframe,
            result,
        )

        DatasetValidator._validate_duplicate_rows(
            dataframe,
            result,
        )

        return result

    @staticmethod
    def _validate_empty_dataframe(
        dataframe: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """
        Check whether the dataset is empty.
        """

        if dataframe.empty:
            result.add_error(
                "Dataset contains no records."
            )

    @staticmethod
    def _validate_column_names(
        dataframe: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """
        Check for missing or empty column names.
        """

        missing_columns: List[str] = []

        for index, column in enumerate(dataframe.columns):

            if pd.isna(column):
                missing_columns.append(
                    f"Column {index + 1}"
                )
                continue

            if str(column).strip() == "":
                missing_columns.append(
                    f"Column {index + 1}"
                )

        if missing_columns:
            result.add_error(
                "Missing column names detected: "
                + ", ".join(missing_columns)
            )

    @staticmethod
    def _validate_duplicate_columns(
        dataframe: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """
        Check for duplicate column names.
        """

        duplicated = dataframe.columns[
            dataframe.columns.duplicated()
        ]

        if len(duplicated) > 0:

            duplicate_names = sorted(
                set(map(str, duplicated))
            )

            result.add_error(
                "Duplicate column names detected: "
                + ", ".join(duplicate_names)
            )

    @staticmethod
    def _validate_duplicate_rows(
        dataframe: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """
        Detect duplicate rows.
        """

        duplicate_count = int(
            dataframe.duplicated().sum()
        )

        if duplicate_count > 0:

            result.add_warning(
                f"{duplicate_count} duplicate "
                f"row(s) detected."
            )