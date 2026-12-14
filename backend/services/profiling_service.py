from fastapi import HTTPException

from backend.core.state import app_state

from modules.layer1_data_acquisition.profiler import (
    DatasetProfiler,
)


class ProfilingService:
    """
    Service responsible for generating dataset profiling
    information.

    Profiling is performed on the current dataset state.
    This means that after one or more repairs, profiling
    reflects the latest repaired dataframe.
    """

    @staticmethod
    def profile_dataset():

        # ---------------------------------
        # Dataset Validation
        # ---------------------------------

        if app_state.dataset is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload a dataset first.",
            )

        # ---------------------------------
        # Run Dataset Profiling
        # ---------------------------------

        dataset = DatasetProfiler.profile(
            app_state.dataset
        )

        # ---------------------------------
        # Store Updated Dataset State
        # ---------------------------------

        app_state.dataset = dataset

        # ---------------------------------
        # Return Profile
        # ---------------------------------

        return dataset.profile