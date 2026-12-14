"""
Dataset Uploader

Loads an EHR dataset from a CSV file and initializes
the central EHRDataset object used throughout the
framework.
"""

from pathlib import Path

import pandas as pd

from modules.common.ehr_dataset import EHRDataset


class DatasetUploader:
    """
    Handles loading EHR datasets from CSV files.
    """

    @staticmethod
    def load(csv_path: str | Path) -> EHRDataset:
        """
        Load a CSV dataset and create an EHRDataset.

        Parameters
        ----------
        csv_path : str | Path
            Path to the CSV dataset.

        Returns
        -------
        EHRDataset
            Initialized dataset object.

        Raises
        ------
        FileNotFoundError
            If the dataset does not exist.

        ValueError
            If the file is empty.

        RuntimeError
            If the dataset cannot be loaded.
        """

        csv_path = Path(csv_path)

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {csv_path}"
            )

        try:
            dataframe = pd.read_csv(csv_path,sep=None,engine="python",)

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load dataset: {exc}"
            ) from exc

        if dataframe.empty:
            raise ValueError(
                "The dataset is empty."
            )

        dataframe = dataframe.copy(deep=True)

        dataset = EHRDataset(
            original_data=dataframe.copy(deep=True),
            current_data=dataframe.copy(deep=True),
        )

        return dataset