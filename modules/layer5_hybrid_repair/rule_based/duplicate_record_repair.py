"""
Duplicate Record Repair

Removes duplicate EHR records using deterministic rules.
"""

import pandas as pd

from modules.common.assessment_result import AssessmentResult

from .base_rule_repair import BaseRuleRepair


class DuplicateRecordRepair(BaseRuleRepair):
    """
    Handles duplicate record removal.
    """

    def apply_rule(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):
        """
        Remove duplicate rows from the dataset.

        Duplicate records are removed by keeping the first
        occurrence and deleting subsequent identical rows.
        """

        original_row_count = len(dataframe)

        # Work with positional masks so duplicate index labels do not cause
        # ``.loc`` to remove unrelated rows sharing the same label.
        duplicate_mask = dataframe.duplicated(keep="first")

        error_rows = assessment.metadata.get("error_rows", [])
        if error_rows:
            error_row_labels = set()
            try:
                error_row_labels = set(error_rows)
            except TypeError:
                # Malformed metadata must not prevent deterministic detection.
                error_row_labels = set()

            assessed_mask = dataframe.index.isin(error_row_labels)
            affected_positions = [
                position
                for position, is_duplicate in enumerate(duplicate_mask.to_numpy())
                if is_duplicate and assessed_mask[position]
            ]
        else:
            affected_positions = [
                position
                for position, is_duplicate in enumerate(duplicate_mask.to_numpy())
                if is_duplicate
            ]

        affected_rows = [dataframe.index[position] for position in affected_positions]
        duplicate_count = len(affected_positions)

        if duplicate_count == 0:
            return (
                dataframe,
                0,
                {
                    "message": "No duplicate records found.",
                    "duplicates_removed": 0,
                    "affected_rows": [],
                    "method": "Exact duplicate row removal",
                    "repair_source": (
                        "Human Reviewer"
                        if assessment.metadata.get("final_replacement_value") is not None
                        else "AI Recommendation"
                    ),
                },
            )

        original_indices = affected_rows.copy()

        # Drop by position rather than index label: index labels are not
        # guaranteed to be unique, and dropping by label could remove extra rows.
        removed_positions = set(affected_positions)
        keep_mask = [position not in removed_positions for position in range(len(dataframe))]
        dataframe = dataframe.iloc[keep_mask].reset_index(drop=True)

        # =====================================================
        # METADATA
        # =====================================================

        metadata = {
            "duplicates_removed":
                duplicate_count,

            "affected_rows":
                original_indices,

            "removed_row_indices":
                original_indices,

            "method":
                "Exact duplicate row removal",

            "repair_source":
                (
                    "Human Reviewer"
                    if assessment.metadata.get(
                        "final_replacement_value"
                    ) is not None
                    else
                    "AI Recommendation"
                ),

            "original_row_count": original_row_count,

            "final_row_count": len(dataframe),
        }

        # =====================================================
        # RETURN
        # =====================================================

        return (
            dataframe,
            duplicate_count,
            metadata,
        )