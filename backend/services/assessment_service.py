from typing import Any, Dict, List

import pandas as pd
from fastapi import HTTPException

from backend.api.schemas.assessment import AssessmentRequest
from backend.core.state import app_state

from modules.layer2_quality_assessment.quality_assessor import (
    QualityAssessor,
)


class AssessmentService:
    """
    Service responsible for running the quality assessment for the
    column, taxonomy, and related information explicitly selected
    by the user.

    The frontend selects:
        1. Primary column
        2. Error taxonomy
        3. Related columns when required
        4. Unit column when required
        5. Combined value/unit mode when required
        6. Optional grouping/context column (context only)

    This service passes those selections directly to Layer 2 and
    prepares a detailed response for the Assessment page.
    """

    @staticmethod
    def _taxonomy_value(issue: Dict[str, Any]) -> str:
        """
        Convert a taxonomy enum or string into a plain string.
        """
        taxonomy = issue.get("taxonomy")

        if hasattr(taxonomy, "value"):
            return str(taxonomy.value)

        return str(taxonomy)

    @staticmethod
    def _extract_row_indices(issue: Dict[str, Any]) -> List[Any]:
        """
        Extract affected row indices from the different row-index
        fields that may be produced by Layer 2.

        Supported fields:
            - row_indices
            - rows
            - affected_rows
            - error_rows
        """

        possible_fields = (
            "row_indices",
            "rows",
            "affected_row_indices",
            "error_rows",
        )

        raw_indices = None

        for field in possible_fields:
            if field in issue:
                raw_indices = issue.get(field)

                if raw_indices is not None:
                    break

        if raw_indices is None:
            return []

        if not isinstance(raw_indices, (list, tuple, set)):
            raw_indices = [raw_indices]

        cleaned_indices = []

        for value in raw_indices:
            try:
                if pd.isna(value):
                    continue
            except (TypeError, ValueError):
                pass

            cleaned_indices.append(value)

        # Remove duplicates while preserving the original order.
        unique_indices = list(dict.fromkeys(cleaned_indices))

        # Try to sort numerically when possible.
        try:
            unique_indices = sorted(
                unique_indices,
                key=lambda value: int(value),
            )
        except (TypeError, ValueError):
            try:
                unique_indices = sorted(
                    unique_indices,
                    key=lambda value: str(value),
                )
            except Exception:
                pass

        return unique_indices

    @staticmethod
    def _safe_value(value: Any) -> Any:
        """
        Convert pandas/numpy values into JSON-safe values.

        NaN and NaT are returned as None.
        """
        if value is None:
            return None

        # Convert numpy scalar values.
        if hasattr(value, "item"):
            try:
                value = value.item()
            except (ValueError, TypeError):
                pass

        # Convert pandas missing values.
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        # Convert timestamps into strings.
        if isinstance(value, pd.Timestamp):
            return value.isoformat()

        return value

    @staticmethod
    def _build_affected_records(
        dataset: Any,
        row_indices: List[Any],
    ) -> List[Dict[str, Any]]:
        """
        Build complete records for all affected rows.

        Each record contains:
            - row_index
            - every original dataframe column

        This allows the frontend to display the affected records
        as a dataframe.
        """

        current_data = getattr(
            dataset,
            "current_data",
            None,
        )

        if current_data is None:
            return []

        if not isinstance(current_data, pd.DataFrame):
            return []

        affected_records: List[Dict[str, Any]] = []

        for row_index in row_indices:

            # Pandas indices may be integers, strings, etc.
            if row_index not in current_data.index:
                # Try integer conversion when appropriate.
                try:
                    converted_index = int(row_index)

                    if converted_index in current_data.index:
                        row_index = converted_index
                    else:
                        continue

                except (ValueError, TypeError):
                    continue

            try:
                row = current_data.loc[row_index]
            except Exception:
                continue

            # If a dataframe happens to have duplicate index labels,
            # .loc can return a dataframe rather than a Series.
            if isinstance(row, pd.DataFrame):
                for duplicate_index, duplicate_row in row.iterrows():

                    record = {
                        "row_index": AssessmentService._safe_value(
                            duplicate_index
                        )
                    }

                    for column_name, value in duplicate_row.items():
                        record[str(column_name)] = (
                            AssessmentService._safe_value(value)
                        )

                    affected_records.append(record)

                continue

            record = {
                "row_index": AssessmentService._safe_value(
                    row_index
                )
            }

            for column_name, value in row.items():
                record[str(column_name)] = (
                    AssessmentService._safe_value(value)
                )

            affected_records.append(record)

        return affected_records

    @staticmethod
    def _build_issue_result(
        dataset: Any,
        issue: Dict[str, Any],
        total_rows: int,
    ) -> Dict[str, Any]:
        """
        Convert a Layer 2 issue into the frontend-friendly
        assessment result structure.
        """

        taxonomy = AssessmentService._taxonomy_value(issue)

        row_indices = AssessmentService._extract_row_indices(
            issue
        )

        affected_rows = len(row_indices)

        if total_rows > 0:
            affected_rate = round(
                (affected_rows / total_rows) * 100,
                2,
            )
        else:
            affected_rate = 0.0

        affected_records = (
            AssessmentService._build_affected_records(
                dataset,
                row_indices,
            )
        )

        # Preserve all detector-specific information while also
        # providing the standard fields expected by the frontend.
        details = {}

        ignored_fields = {
            "taxonomy",
            "detected",
            "count",
            "rows",
            "row_indices",
            "affected_row_indices",
            "affected_rows",
            "error_rows",
        }

        for key, value in issue.items():
            if key in ignored_fields:
                continue

            details[key] = value

        return {
            "taxonomy": taxonomy,

            "count": int(
                issue.get(
                    "count",
                    affected_rows,
                )
                or 0
            ),

            "affected_rows": affected_rows,

            "affected_row_indices": row_indices,

            "affected_rate": affected_rate,

            "affected_records": affected_records,

            "details": details,
        }

    @staticmethod
    def assess_dataset(
        request: AssessmentRequest,
    ):
        """
        Run quality assessment for the currently selected column.

        The taxonomy is explicitly selected by the user.
        No LLM is used to decide which taxonomy should be assessed.
        """

        # ============================================================
        # VALIDATION
        # ============================================================

        if app_state.dataset is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload a dataset first.",
            )

        if app_state.selected_column is None:
            raise HTTPException(
                status_code=400,
                detail="Please select a column first.",
            )

        selected_column = app_state.selected_column

        dataframe = getattr(
            app_state.dataset,
            "current_data",
            None,
        )

        if dataframe is None:
            raise HTTPException(
                status_code=400,
                detail="The uploaded dataset does not contain data.",
            )

        if not isinstance(dataframe, pd.DataFrame):
            raise HTTPException(
                status_code=400,
                detail="The current dataset is not a valid dataframe.",
            )

        if selected_column not in dataframe.columns:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Selected column '{selected_column}' "
                    "does not exist in the dataset."
                ),
            )

        # ============================================================
        # VALIDATE REQUEST-LOCAL USER SELECTIONS
        # ============================================================

        requested_related_columns = list(
            dict.fromkeys(request.related_columns or [])
        )

        invalid_related_columns = [
            column
            for column in requested_related_columns
            if column not in dataframe.columns
        ]

        if invalid_related_columns:
            raise HTTPException(
                status_code=400,
                detail=(
                    "The following related columns do not exist "
                    f"in the dataset: {invalid_related_columns}"
                ),
            )

        # ============================================================
        # VALIDATE OPTIONAL GROUPING / CONTEXT COLUMN
        # ============================================================

        grouping_column = request.grouping_column

        if grouping_column is not None:
            # Normalize whitespace-only values to no selection.
            grouping_column = grouping_column.strip()

            if not grouping_column:
                grouping_column = None

        if grouping_column is not None:
            if grouping_column not in dataframe.columns:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Selected grouping column '{grouping_column}' "
                        "does not exist in the dataset."
                    ),
                )

            if grouping_column == selected_column:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "The grouping column cannot be the same as "
                        "the selected primary column."
                    ),
                )

            if grouping_column == request.unit_column:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "The grouping column cannot be the same as "
                        "the selected unit column."
                    ),
                )

        # ============================================================
        # VALIDATE UNIT CONFIGURATION
        # ============================================================

        if request.unit_column is not None:

            if request.unit_column not in dataframe.columns:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Selected unit column "
                        f"'{request.unit_column}' does not exist "
                        "in the dataset."
                    ),
                )

            if request.unit_column == selected_column:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "The unit column cannot be the same as "
                        "the selected primary column."
                    ),
                )

        uses_iqr = request.selected_taxonomy in {
            "Statistical Anomalies",
            "Implausible Values",
        }

        if request.iqr_multiplier is not None and not uses_iqr:
            raise HTTPException(
                status_code=400,
                detail=(
                    "IQR sensitivity can only be configured for "
                    "Statistical Anomalies or Implausible Values."
                ),
            )

        iqr_multiplier = (
            float(request.iqr_multiplier)
            if request.iqr_multiplier is not None
            else 1.5
        )

        if (
            request.selected_taxonomy
            == "Unit Inconsistencies"
        ):
            if (
                request.unit_column is None
                and not request.combined_value_unit
            ):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Unit Inconsistencies requires either "
                        "a separate unit column or combined "
                        "value-and-unit mode."
                    ),
                )

        # ============================================================
        # INVALIDATE THE PREVIOUS REVIEW CONTEXT
        # ============================================================
        # A newly submitted assessment starts a new proposal context.
        # Clear only uncommitted proposals and the active result; completed
        # repairs and repair history remain untouched.

        app_state.clear_pending_proposals()
        app_state.assessment = None
        app_state.repair_result = None
        app_state.selected_taxonomy = request.selected_taxonomy
        app_state.related_columns = requested_related_columns
        app_state.unit_column = request.unit_column
        app_state.combined_value_unit = request.combined_value_unit
        # Context only: grouping does not imply equal values within a group.
        app_state.grouping_column = grouping_column

        # ============================================================
        # RUN LAYER 2
        # ============================================================

        dataset = QualityAssessor.assess(
            dataset=app_state.dataset,
            column=selected_column,
            selected_taxonomy=request.selected_taxonomy,
            related_columns=requested_related_columns,
            unit_column=request.unit_column,
            combined_value_unit=request.combined_value_unit,
            grouping_column=grouping_column,
            iqr_multiplier=iqr_multiplier,
        )

        app_state.dataset = dataset

        # ============================================================
        # GET QUALITY ASSESSMENT
        # ============================================================

        quality_assessment = dataset.profile.get(
            "quality_assessment",
            {},
        )

        issues_by_column = quality_assessment.get(
            "issues",
            {},
        )

        detected_issues = issues_by_column.get(
            selected_column,
            [],
        )

        if detected_issues is None:
            detected_issues = []

        # ============================================================
        # FILTER TO USER-SELECTED TAXONOMY
        # ============================================================

        selected_taxonomy = request.selected_taxonomy

        filtered_issues = []

        for issue in detected_issues:

            if not isinstance(issue, dict):
                continue

            taxonomy = AssessmentService._taxonomy_value(
                issue
            )

            if taxonomy == selected_taxonomy:
                filtered_issues.append(issue)

        detected_issues = filtered_issues

        # ============================================================
        # DATASET INFORMATION
        # ============================================================

        try:
            total_rows = int(
                len(dataframe)
            )
        except Exception:
            total_rows = 0

        # ============================================================
        # BUILD DETAILED ISSUE RESULTS
        # ============================================================

        detailed_issues: List[Dict[str, Any]] = []

        for issue in detected_issues:

            result = (
                AssessmentService._build_issue_result(
                    dataset,
                    issue,
                    total_rows,
                )
            )

            detailed_issues.append(result)

        # ============================================================
        # COMBINE AFFECTED ROWS ACROSS ISSUE RESULTS
        # ============================================================

        all_affected_row_indices = []

        for issue in detailed_issues:
            all_affected_row_indices.extend(
                issue.get(
                    "affected_row_indices",
                    [],
                )
            )

        all_affected_row_indices = list(
            dict.fromkeys(
                all_affected_row_indices
            )
        )

        try:
            all_affected_row_indices = sorted(
                all_affected_row_indices,
                key=lambda value: int(value),
            )
        except (TypeError, ValueError):
            try:
                all_affected_row_indices = sorted(
                    all_affected_row_indices,
                    key=lambda value: str(value),
                )
            except Exception:
                pass

        total_affected_rows = len(
            all_affected_row_indices
        )

        if total_rows > 0:
            total_affected_rate = round(
                (
                    total_affected_rows
                    / total_rows
                )
                * 100,
                2,
            )
        else:
            total_affected_rate = 0.0

        # ============================================================
        # BUILD COMPLETE AFFECTED RECORD TABLE
        # ============================================================

        affected_records = (
            AssessmentService._build_affected_records(
                dataset,
                all_affected_row_indices,
            )
        )

        # ============================================================
        # BUILD TAXONOMY SUMMARY
        # ============================================================

        taxonomy_options = []

        for issue in detailed_issues:

            taxonomy_options.append(
                {
                    "taxonomy": issue[
                        "taxonomy"
                    ],

                    "count": issue[
                        "count"
                    ],

                    "affected_rows": issue[
                        "affected_rows"
                    ],

                    "affected_row_indices": issue[
                        "affected_row_indices"
                    ],

                    "affected_rate": issue[
                        "affected_rate"
                    ],

                    "affected_records": issue[
                        "affected_records"
                    ],

                    "details": issue.get(
                        "details",
                        {},
                    ),
                }
            )

        # ============================================================
        # BUILD MAIN ASSESSMENT SUMMARY
        # ============================================================

        assessment_summary = {
            "has_issues": (
                total_affected_rows > 0
            ),

            "total_rows": total_rows,

            "affected_rows": (
                total_affected_rows
            ),

            "affected_rate": (
                total_affected_rate
            ),

            "selected_column": (
                selected_column
            ),

            "selected_taxonomy": (
                selected_taxonomy
            ),

            "iqr_multiplier": (
                iqr_multiplier if uses_iqr else None
            ),
        }

        # ============================================================
        # RETURN COMPLETE ASSESSMENT RESPONSE
        # ============================================================

        return {
            # --------------------------------------------------------
            # Selection information
            # --------------------------------------------------------

            "selected_column": (
                selected_column
            ),

            "selected_taxonomy": (
                selected_taxonomy
            ),

            "related_columns": (
                app_state.related_columns
            ),

            "unit_column": (
                request.unit_column
            ),

            "combined_value_unit": (
                request.combined_value_unit
            ),
            "grouping_column": grouping_column,
            "grouping_is_context_only": True,
            "iqr_multiplier": (
                iqr_multiplier if uses_iqr else None
            ),

            # --------------------------------------------------------
            # Dataset information
            # --------------------------------------------------------

            "total_rows": (
                total_rows
            ),

            # --------------------------------------------------------
            # Overall assessment
            # --------------------------------------------------------

            "has_issues": (
                total_affected_rows > 0
            ),

            "affected_rows": (
                total_affected_rows
            ),

            "affected_rate": (
                total_affected_rate
            ),

            "affected_row_indices": (
                all_affected_row_indices
            ),

            # --------------------------------------------------------
            # Complete dataframe-ready records
            # --------------------------------------------------------

            "affected_records": (
                affected_records
            ),

            # --------------------------------------------------------
            # Detailed taxonomy results
            # --------------------------------------------------------

            "detected_taxonomies": (
                taxonomy_options
            ),

            "issues": (
                taxonomy_options
            ),

            "summary": (
                assessment_summary
            ),

            # --------------------------------------------------------
            # User-facing status
            # --------------------------------------------------------

            "message": (
                "Issues detected for the selected "
                f"taxonomy: {selected_taxonomy}."
                if total_affected_rows > 0
                else
                "No issues detected for the selected "
                f"taxonomy: {selected_taxonomy}."
            ),
        }