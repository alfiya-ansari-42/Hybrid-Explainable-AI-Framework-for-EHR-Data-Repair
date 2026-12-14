
"""
Quality Assessor

Coordinates Layer 2 of the Hybrid Explainable AI
Framework by detecting data quality issues and building
the quality assessment for the user-selected column.

The user explicitly selects the taxonomy and any
required related columns. No taxonomy selection is
performed by an LLM.
"""

from typing import Any, Dict, List, Optional

from modules.common.ehr_dataset import EHRDataset

from .issue_detector import IssueDetector
from .assessment_summary import AssessmentSummary


class QualityAssessor:
    """
    Coordinates the quality assessment process.

    The user explicitly provides:
    - the primary column,
    - the error taxonomy,
    - related columns when required,
    - the unit column for Unit Inconsistencies,
    - whether value and unit are combined,
    - optional grouping/context column for unit-related evidence.

    These selections are passed directly to IssueDetector.

    IssueDetector therefore performs only the requested
    taxonomy assessment instead of automatically selecting
    or evaluating unrelated taxonomies.
    """

    @staticmethod
    def assess(
        dataset: EHRDataset,
        column: str,
        selected_taxonomy: Optional[str] = None,
        related_columns: Optional[List[str]] = None,
        unit_column: Optional[str] = None,
        combined_value_unit: bool = False,
        grouping_column: Optional[str] = None,
        iqr_multiplier: float = 1.5,
    ) -> EHRDataset:
        """
        Assess the selected column using the taxonomy
        explicitly selected by the user.

        Parameters
        ----------
        dataset : EHRDataset
            Current dataset.

        column : str
            Primary column selected by the user.

        selected_taxonomy : Optional[str]
            One of the seven supported error taxonomies.

        related_columns : Optional[List[str]]
            Additional columns explicitly selected by the
            user for cross-column comparisons.

        unit_column : Optional[str]
            Unit column selected by the user when the value
            and unit are stored separately.

        combined_value_unit : bool
            True when the primary column contains both the
            measurement value and its unit.

        grouping_column : Optional[str]
            Optional grouping/context column selected by the user.
            It is context only; rows in the same group are not assumed
            to have equal measurement values.

        iqr_multiplier : float
            User-selected IQR fence multiplier (0.5 to 3.0) for Statistical
            Anomalies or Implausible Values. Implausible Values combines
            IQR screening with its existing clinical plausibility rules.

        Returns
        -------
        EHRDataset
            Dataset containing the quality assessment.
        """

        # --------------------------------------------------
        # Validate dataset
        # --------------------------------------------------

        if dataset is None:
            raise ValueError(
                "Dataset cannot be None."
            )

        if dataset.current_data is None:
            raise ValueError(
                "Dataset current_data cannot be None."
            )

        # --------------------------------------------------
        # Validate selected column
        # --------------------------------------------------

        if not column:
            raise ValueError(
                "A primary column must be selected."
            )

        if column not in dataset.current_data.columns:
            raise ValueError(
                f"Selected column '{column}' does not "
                "exist in the dataset."
            )

        # --------------------------------------------------
        # Normalize optional selections
        # --------------------------------------------------

        if related_columns is None:
            related_columns = []

        # Remove duplicates while preserving order.
        related_columns = list(
            dict.fromkeys(
                related_columns
            )
        )

        # --------------------------------------------------
        # Validate related columns
        # --------------------------------------------------

        invalid_related_columns = [
            related_column
            for related_column in related_columns
            if related_column
            not in dataset.current_data.columns
        ]

        if invalid_related_columns:
            raise ValueError(
                "The following related columns do not exist "
                f"in the dataset: {invalid_related_columns}"
            )

        # --------------------------------------------------
        # Validate unit column
        # --------------------------------------------------

        if unit_column is not None:

            if unit_column not in dataset.current_data.columns:
                raise ValueError(
                    f"Selected unit column '{unit_column}' "
                    "does not exist in the dataset."
                )

            if unit_column == column:
                raise ValueError(
                    "The unit column cannot be the same as "
                    "the selected primary value column."
                )

        # --------------------------------------------------
        # Validate optional grouping/context column
        # --------------------------------------------------

        if grouping_column is not None:
            grouping_column = grouping_column.strip() or None

        if grouping_column is not None:
            if grouping_column not in dataset.current_data.columns:
                raise ValueError(
                    f"Selected grouping column '{grouping_column}' "
                    "does not exist in the dataset."
                )

            if grouping_column == column:
                raise ValueError(
                    "The grouping column cannot be the same as "
                    "the selected primary value column."
                )

            if grouping_column == unit_column:
                raise ValueError(
                    "The grouping column cannot be the same as "
                    "the selected unit column."
                )

        # --------------------------------------------------
        # Unit taxonomy validation
        # --------------------------------------------------

        if selected_taxonomy == "Unit Inconsistencies":

            if (
                unit_column is None
                and not combined_value_unit
            ):
                raise ValueError(
                    "Unit Inconsistencies requires either "
                    "a separate unit column or combined "
                    "value-and-unit mode."
                )

        # --------------------------------------------------
        # Detect issues
        # --------------------------------------------------
        #
        # The taxonomy is explicitly selected by the user.
        # No LLM is used to determine the taxonomy.
        #
        # IssueDetector receives the complete user context:
        #
        # - selected column
        # - selected taxonomy
        # - related columns
        # - unit column
        # - combined value/unit mode
        #
        # The detector itself routes execution to the
        # requested taxonomy.
        # --------------------------------------------------

        detected_issues = IssueDetector.detect(
            dataset,
            selected_column=column,
            selected_taxonomy=selected_taxonomy,
            related_columns=related_columns,
            unit_column=unit_column,
            combined_value_unit=combined_value_unit,
            grouping_column=grouping_column,
            iqr_multiplier=iqr_multiplier,
        )

        # --------------------------------------------------
        # Get issues for selected column
        # --------------------------------------------------

        selected_column_issues = (
            detected_issues.get(
                column,
                [],
            )
        )

        # --------------------------------------------------
        # Safety filter
        #
        # Only return the taxonomy explicitly selected
        # by the user.
        #
        # This prevents unrelated taxonomy results from
        # leaking into the assessment response.
        # --------------------------------------------------

        if selected_taxonomy is not None:

            filtered_issues = []

            for issue in selected_column_issues:

                taxonomy_value = issue.get(
                    "taxonomy"
                )

                if hasattr(
                    taxonomy_value,
                    "value",
                ):
                    taxonomy_value = (
                        taxonomy_value.value
                    )

                if (
                    str(taxonomy_value)
                    == selected_taxonomy
                ):
                    filtered_issues.append(
                        issue
                    )

            selected_column_issues = (
                filtered_issues
            )

        # --------------------------------------------------
        # Build assessment summary
        # --------------------------------------------------

        selected_issues: Dict[
            str,
            List[Dict[str, Any]],
        ] = {
            column: selected_column_issues
        }

        assessment_summary = (
            AssessmentSummary.build(
                dataset,
                selected_issues,
            )
        )

        # --------------------------------------------------
        # Build downstream repair context
        # --------------------------------------------------
        #
        # The old architecture had a separate user-facing LLM
        # Method Recommendation layer between Quality Assessment
        # and Execution Mode. That layer is intentionally removed
        # from the current architecture.
        #
        # Assessment information remains available to downstream
        # layers through an architecture-neutral repair context.
        #
        # Layer 4 chooses the execution mode.
        # Layer 5 chooses/executes the appropriate repair strategy.
        # --------------------------------------------------

        affected_rows = []

        for issue in selected_column_issues:

            issue_rows = issue.get(
                "affected_row_indices",
                issue.get("rows", []),
            )

            if issue_rows:
                affected_rows.extend(
                    issue_rows
                )

        # Remove duplicate row indices while preserving order.
        affected_rows = list(
            dict.fromkeys(
                affected_rows
            )
        )

        # Contextual/semantic repair may still require LLM
        # reasoning. This does not perform taxonomy detection.
        requires_llm_review = (
            selected_taxonomy
            == "Semantic & Contextual Inconsistencies"
            and bool(selected_column_issues)
        )

        repair_context = {
            "selected_column": column,

            "selected_taxonomy": (
                selected_taxonomy
            ),

            "affected_row_indices": (
                affected_rows
            ),

            "affected_row_count": (
                len(affected_rows)
            ),

            "related_columns": (
                related_columns
            ),

            "unit_column": (
                unit_column
            ),

            "combined_value_unit": (
                combined_value_unit
            ),
            "grouping_column": grouping_column,
            "grouping_is_context_only": True,
            "iqr_multiplier": (
                float(iqr_multiplier)
                if selected_taxonomy in {
                    "Statistical Anomalies",
                    "Implausible Values",
                }
                else None
            ),

            "requires_llm_review": (
                requires_llm_review
            ),

            "issues": selected_column_issues,
        }

        # --------------------------------------------------
        # Store assessment
        # --------------------------------------------------

        dataset.profile[
            "quality_assessment"
        ] = {
            "selected_column": column,

            "selected_taxonomy": (
                selected_taxonomy
            ),

            "related_columns": (
                related_columns
            ),

            "unit_column": (
                unit_column
            ),

            "combined_value_unit": (
                combined_value_unit
            ),
            "grouping_column": grouping_column,
            "grouping_is_context_only": True,
            "iqr_multiplier": (
                float(iqr_multiplier)
                if selected_taxonomy in {
                    "Statistical Anomalies",
                    "Implausible Values",
                }
                else None
            ),

            "issues": selected_issues,

            "summary": assessment_summary,

            # Downstream layers consume this context directly.
            "repair_context": repair_context,
        }

        return dataset
