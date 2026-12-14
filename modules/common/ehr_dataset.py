"""
EHR Dataset

Central data container shared across all layers of the
Hybrid Explainable AI Framework.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from modules.common.assessment_result import AssessmentResult
from modules.common.decision_trace import DecisionTrace


@dataclass
class EHRDataset:
    """
    Represents the complete lifecycle of an EHR dataset
    throughout the framework.
    """

    # =====================================================
    # Dataset
    # =====================================================

    original_data: pd.DataFrame

    current_data: pd.DataFrame

    repaired_data: Optional[pd.DataFrame] = None

    # =====================================================
    # Assessment
    # =====================================================

    profile: Dict[str, Any] = field(
        default_factory=dict
    )

    assessments: List[AssessmentResult] = field(
        default_factory=list
    )

    # =====================================================
    # Execution
    # =====================================================

    execution_mode: str = "Automatic"

    # =====================================================
    # Explainability
    # =====================================================

    decision_traces: List[DecisionTrace] = field(
        default_factory=list
    )

    audit_logs: List[Dict[str, Any]] = field(
        default_factory=list
    )

    reports: List[Dict[str, Any]] = field(
        default_factory=list
    )

    # =====================================================
    # Utility
    # =====================================================

    @property
    def rows(self) -> int:
        """
        Number of rows in the current dataset.
        """

        return len(self.current_data)

    @property
    def columns(self) -> int:
        """
        Number of columns in the current dataset.
        """

        return len(self.current_data.columns)

    @property
    def column_names(self) -> List[str]:
        """
        List of column names.
        """

        return self.current_data.columns.tolist()

    def update(
        self,
        dataframe: pd.DataFrame,
    ) -> None:
        """
        Replace the current working dataset.
        """

        self.current_data = dataframe

    def reset(self) -> None:
        """
        Restore the dataset to its original state.
        """

        self.current_data = self.original_data.copy(
            deep=True
        )

        self.repaired_data = None

        self.assessments.clear()

        self.decision_traces.clear()

        self.audit_logs.clear()

        self.reports.clear()

    def summary(self) -> dict:
        """
        Return a summary of the dataset state.
        """

        return {
            "rows": self.rows,
            "columns": self.columns,
            "execution_mode": self.execution_mode,
            "assessments": len(self.assessments),
            "decision_traces": len(self.decision_traces),
            "audit_logs": len(self.audit_logs),
            "reports": len(self.reports),
        }

    def __str__(self) -> str:

        return (
            f"EHRDataset("
            f"rows={self.rows}, "
            f"columns={self.columns}, "
            f"assessments={len(self.assessments)}, "
            f"execution_mode='{self.execution_mode}')"
        )