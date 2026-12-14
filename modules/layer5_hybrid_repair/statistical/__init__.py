"""
Statistical Repair Module

Contains statistical-based repair strategies for
numerical EHR data quality issues.
"""

from .base_statistical_repair import BaseStatisticalRepair
from .mean_imputation import MeanImputation
from .median_imputation import MedianImputation
from .mode_imputation import ModeImputation
from .zscore_repair import ZScoreRepair
from .iqr_repair import IQRRepair

__all__ = [
    "BaseStatisticalRepair",
    "MeanImputation",
    "MedianImputation",
    "ModeImputation",
    "ZScoreRepair",
    "IQRRepair",
]