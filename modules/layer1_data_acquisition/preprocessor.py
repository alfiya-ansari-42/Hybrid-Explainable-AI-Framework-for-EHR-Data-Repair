
"""
Dataset Preprocessor

Performs lightweight preprocessing while preserving the
clinical meaning of Electronic Health Record (EHR) data.
"""

import pandas as pd

from modules.common.ehr_dataset import EHRDataset


class DatasetPreprocessor:
    """
    Applies safe preprocessing operations to an EHR dataset.
    """

    @staticmethod
    def preprocess(dataset: EHRDataset) -> EHRDataset:
        """
        Preprocess the dataset.

        Operations performed:
        - Trim whitespace from string column names.
        - Replace empty strings with missing values.
        - Trim whitespace from string values.
        - Standardize missing value representations.

        Parameters
        ----------
        dataset : EHRDataset
            Dataset to preprocess.

        Returns
        -------
        EHRDataset
            Updated dataset.
        """

        dataframe = dataset.current_data.copy(deep=True)

        # Trim string column names without converting missing
        # or non-string column labels into strings.
        dataframe.columns = [
            column.strip()
            if isinstance(column, str)
            else column
            for column in dataframe.columns
        ]

        # Standardize common missing-value representations.
        dataframe.replace(
            {
                "": pd.NA,
                " ": pd.NA,
                "NA": pd.NA,
                "N/A": pd.NA,
                "NULL": pd.NA,
                "Null": pd.NA,
                "null": pd.NA,
                "None": pd.NA,
                "none": pd.NA,
                "?": pd.NA,
            },
            inplace=True,
        )

        object_columns = dataframe.select_dtypes(
            include=["object", "string"]
        ).columns

        for column in object_columns:
            dataframe[column] = dataframe[column].apply(
                DatasetPreprocessor._clean_string
            )

        dataset.update(dataframe)

        return dataset

    @staticmethod
    def _clean_string(value):
        """
        Clean string values while preserving missing values.
        """

        if pd.isna(value):
            return value

        if isinstance(value, str):
            value = value.strip()

            if value == "":
                return pd.NA

        return value
