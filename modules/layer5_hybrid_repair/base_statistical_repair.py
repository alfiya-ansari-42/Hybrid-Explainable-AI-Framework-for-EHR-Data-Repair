"""
Base Statistical Repair

Base class for statistical-based EHR data repair methods.
"""

from abc import ABC, abstractmethod

import pandas as pd

from modules.common.ehr_dataset import EHRDataset
from modules.common.assessment_result import AssessmentResult
from modules.common.repair_result import RepairResult
from modules.common.repair_method import RepairMethod


class BaseStatisticalRepair(ABC):
    """
    Abstract base class for statistical repair strategies.
    """

    def __init__(self):

        self.repair_method = (
            RepairMethod.STATISTICAL
        )

    def repair(
        self,
        dataset: EHRDataset,
        assessment: AssessmentResult,
    ) -> RepairResult:
        """
        Execute statistical repair.

        Parameters
        ----------
        dataset : EHRDataset

        assessment : AssessmentResult

        Returns
        -------
        RepairResult
        """

        repaired_dataframe, count, metadata = (
            self.apply_statistical_method(
                dataset.current_data.copy(deep=True),
                assessment,
            )
        )

        success = count > 0

        return RepairResult(
            success=success,
            repaired_dataframe=repaired_dataframe,
            repaired_count=count,
            repair_method=self.repair_method,
            confidence=0.90,
            reasoning=(
                "Repair was performed using "
                "statistical data quality techniques."
            ),
            recommendation=(
                assessment.recommended_method.value
            ),
            message=(
                "Statistical repair completed."
                if success
                else "No statistical repair applied."
            ),
            metadata=metadata,
        )

    @abstractmethod
    def apply_statistical_method(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):
        """
        Apply specific statistical repair method.

        Must be implemented by subclasses.
        """

        pass