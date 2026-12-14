"""
Assessment Summary

Builds a structured summary of detected data quality
issues for downstream LLM-based repair method selection.
"""

from typing import Any, Dict, List

from modules.common.ehr_dataset import EHRDataset


class AssessmentSummary:
    """
    Creates a summarized view of detected quality issues.
    """

    @staticmethod
    def build(
        dataset: EHRDataset,
        detected_issues: Dict[str, List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """
        Build a structured assessment summary.

        Parameters
        ----------
        dataset : EHRDataset
            Current EHR dataset.

        detected_issues : dict
            Output produced by IssueDetector.

        Returns
        -------
        dict
            Structured assessment summary.
        """

        summary = {
            "dataset": {
                "rows": dataset.rows,
                "columns": dataset.columns,
            },
            "overall": {
                "columns_with_issues": 0,
                "total_issue_types": 0,
                "total_issue_instances": 0,
            },
            "columns": {},
        }

        columns_with_issues = 0
        total_issue_types = 0
        total_issue_instances = 0

        for column, issues in detected_issues.items():

            if issues:
                columns_with_issues += 1

            issue_types = len(issues)

            issue_instances = sum(
                issue.get("count", 0)
                for issue in issues
            )

            total_issue_types += issue_types
            total_issue_instances += issue_instances

            summary["columns"][column] = {
                "issue_types": issue_types,
                "issue_instances": issue_instances,
                "issues": [
                    {
                        "taxonomy": issue["taxonomy"].value,
                        "count": issue.get("count", 0),
                    }
                    for issue in issues
                ],
            }

        summary["overall"] = {
            "columns_with_issues": columns_with_issues,
            "total_issue_types": total_issue_types,
            "total_issue_instances": total_issue_instances,
        }

        return summary