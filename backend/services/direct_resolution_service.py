"""
Direct Automated Resolution Service

Handles low-impact repair operations that can be resolved through
a simple user-selected action without the Hybrid Repair review,
explainability, audit, or reporting workflow.

Supported taxonomies:
    - Placeholder Values
    - Duplicate Records

Direct Automated Resolution updates the shared EHRDataset and stores
only a lightweight repair operation so that the existing download
endpoint can authorize the repaired dataset download.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
from fastapi import HTTPException

from backend.core.state import app_state
from modules.layer2_quality_assessment.issue_detector import (
    _is_placeholder_value as layer2_is_placeholder_value,
)


class DirectResolutionService:
    """
    Service for Direct Automated Resolution (DAR).

    DAR intentionally bypasses the normal HybridRepair workflow.

    Supported operations:

        Duplicate Records
            -> Clear duplicate records while keeping the first
               occurrence.

        Placeholder Values
            Numerical column
                -> Mean
                -> Median
                -> Custom value

            Categorical/text column
                -> Mode
                -> Custom value
    """

    DIRECT_MODE = "Direct Automated Resolution"

    DUPLICATE_TAXONOMY = "Duplicate Records"
    PLACEHOLDER_TAXONOMY = "Placeholder Values"

    PLACEHOLDER_NUMERICAL_OPTIONS = {
        "mean",
        "median",
        "custom",
        "nan",
    }

    PLACEHOLDER_CATEGORICAL_OPTIONS = {
        "mode",
        "custom",
        "nan",
    }

    # =====================================================
    # VALIDATION
    # =====================================================

    @staticmethod
    def _validate_context() -> pd.DataFrame:
        """
        Validate the current workflow context and return the
        current working dataframe.
        """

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

        if app_state.selected_taxonomy is None:
            raise HTTPException(
                status_code=400,
                detail="Please select an error taxonomy first.",
            )

        execution_mode = app_state.execution_mode

        if hasattr(execution_mode, "value"):
            execution_mode = execution_mode.value

        if (
            str(execution_mode).strip()
            != DirectResolutionService.DIRECT_MODE
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Direct Automated Resolution is not the "
                    "selected execution mode."
                ),
            )

        taxonomy = app_state.selected_taxonomy

        if hasattr(taxonomy, "value"):
            taxonomy = taxonomy.value

        taxonomy = str(taxonomy).strip()

        if taxonomy not in {
            DirectResolutionService.DUPLICATE_TAXONOMY,
            DirectResolutionService.PLACEHOLDER_TAXONOMY,
        }:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Direct Automated Resolution is available "
                    "only for Placeholder Values and "
                    "Duplicate Records."
                ),
            )

        dataframe = app_state.dataset.current_data

        if dataframe is None:
            raise HTTPException(
                status_code=400,
                detail="No working dataset is available.",
            )

        if not isinstance(dataframe, pd.DataFrame):
            raise HTTPException(
                status_code=500,
                detail="The current dataset is not a valid dataframe.",
            )

        if app_state.selected_column not in dataframe.columns:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Selected column "
                    f"'{app_state.selected_column}' "
                    "does not exist in the dataset."
                ),
            )

        return dataframe

    @staticmethod
    def _taxonomy() -> str:
        """
        Return the normalized selected taxonomy.
        """

        taxonomy = app_state.selected_taxonomy

        if hasattr(taxonomy, "value"):
            taxonomy = taxonomy.value

        return str(taxonomy).strip()

    # =====================================================
    # PLACEHOLDER DETECTION
    # =====================================================

    @classmethod
    def _placeholder_mask(
        cls,
        series: pd.Series,
    ) -> pd.Series:
        """Use exactly the same placeholder rule as Layer 2 assessment."""
        return series.map(
            layer2_is_placeholder_value
        ).fillna(False).astype(bool)

    @staticmethod
    def _numeric_conversion(
        series: pd.Series,
        placeholder_mask: pd.Series,
    ) -> pd.Series:
        """
        Convert non-placeholder values to numeric values.

        Placeholder values are excluded before conversion.

        This allows DAR to recognize numerical columns that are
        stored as object/string dtype because placeholder strings
        such as 'NA' or '?' are present.
        """

        valid_values = series.loc[~placeholder_mask]

        return pd.to_numeric(
            valid_values,
            errors="coerce",
        ).dropna()

    @staticmethod
    def _round_replacement_to_column_precision(
        source_series: pd.Series,
        numeric_values: pd.Series,
        value: Any,
    ) -> Any:
        """
        Match a calculated numeric replacement to the selected column's
        precision before it is written to the dataset.

        Native float columns retain one decimal place. Native integer
        columns receive a whole-number replacement. Placeholder columns
        often have object dtype because they contain strings such as '?';
        for those columns infer integer/float intent from the valid numeric
        observations rather than from the object dtype itself.
        """
        numeric_value = float(value)

        if pd.api.types.is_integer_dtype(source_series.dtype):
            return int(round(numeric_value))

        if pd.api.types.is_float_dtype(source_series.dtype):
            return float(round(numeric_value, 1))

        # Placeholder-containing columns are commonly object/string dtype.
        # Infer their intended precision from the non-placeholder values.
        has_fractional_observation = False
        if numeric_values is not None and not numeric_values.empty:
            numeric_array = numeric_values.astype(float)
            has_fractional_observation = bool(
                ((numeric_array % 1).abs() > 1e-9).any()
            )

        if has_fractional_observation:
            return float(round(numeric_value, 1))

        return int(round(numeric_value))

    @classmethod
    def _is_numerical_column(
        cls,
        series: pd.Series,
    ) -> bool:
        """
        Determine whether the selected column should be treated
        as numerical for DAR.

        Native numeric dtypes are numerical immediately.

        Object/string columns are considered numerical when the
        non-placeholder values can be converted to numbers.

        A minimum 90% successful numeric conversion is required
        for mixed object/string columns.
        """

        if pd.api.types.is_numeric_dtype(series):
            return True

        placeholder_mask = cls._placeholder_mask(series)

        valid_values = series.loc[~placeholder_mask]

        if valid_values.empty:
            return False

        numeric_values = pd.to_numeric(
            valid_values,
            errors="coerce",
        )

        numeric_count = int(
            numeric_values.notna().sum()
        )

        total_count = len(valid_values)

        if total_count == 0:
            return False

        numeric_ratio = (
            numeric_count / total_count
        )

        return numeric_ratio >= 0.90

    # =====================================================
    # PLACEHOLDER INFORMATION
    # =====================================================

    @classmethod
    def get_placeholder_options(cls) -> Dict[str, Any]:
        """
        Return the available DAR options for Placeholder Values.

        Numerical:
            Mean
            Median
            Custom

        Categorical/text:
            Mode
            Custom
        """

        dataframe = cls._validate_context()

        taxonomy = cls._taxonomy()

        if taxonomy != cls.PLACEHOLDER_TAXONOMY:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Placeholder resolution options are available "
                    "only for Placeholder Values."
                ),
            )

        column = app_state.selected_column

        series = dataframe[column]

        placeholder_mask = cls._placeholder_mask(series)

        affected_rows = (
            dataframe.index[
                placeholder_mask
            ].tolist()
        )

        numerical = cls._is_numerical_column(
            series
        )

        if numerical:
            options = [
                {
                    "value": "mean",
                    "label": "Mean",
                },
                {
                    "value": "median",
                    "label": "Median",
                },
                {
                    "value": "custom",
                    "label": "Custom Value",
                },
                {
                    "value": "nan",
                    "label": "NaN",
                },
            ]

            column_type = "numerical"

            numeric_values = cls._numeric_conversion(
                series,
                placeholder_mask,
            )

            mean_value: Optional[float] = None
            median_value: Optional[float] = None

            if not numeric_values.empty:
                mean_value = cls._round_replacement_to_column_precision(
                    series,
                    numeric_values,
                    numeric_values.mean(),
                )
                median_value = float(
                    numeric_values.median()
                )

            defaults = {
                "mean": mean_value,
                "median": median_value,
            }

        else:
            options = [
                {
                    "value": "mode",
                    "label": "Mode",
                },
                {
                    "value": "custom",
                    "label": "Custom Value",
                },
                {
                    "value": "nan",
                    "label": "NaN",
                },
            ]

            column_type = "categorical"

            non_placeholder = series.loc[
                ~placeholder_mask
            ]

            # Do not allow missing values to participate in mode
            # calculation when a column contains both valid and
            # missing/placeholder values.
            non_placeholder = non_placeholder.dropna()

            mode = non_placeholder.mode()

            mode_value = (
                mode.iloc[0]
                if not mode.empty
                else None
            )

            defaults = {
                "mode": mode_value,
            }

        return {
            "success": True,
            "taxonomy": taxonomy,
            "selected_column": column,
            "column_type": column_type,
            "affected_rows": len(affected_rows),
            "affected_row_indices": affected_rows,
            "options": options,
            "defaults": defaults,
        }

    # =====================================================
    # DUPLICATE INFORMATION
    # =====================================================

    @classmethod
    def get_duplicate_information(
        cls,
    ) -> Dict[str, Any]:
        """
        Return information required by the DAR Duplicate Records
        page.

        Duplicate resolution uses the same deterministic behavior
        as the existing DuplicateRecordRepair rule:

            keep="first"

        Therefore the first occurrence is retained and subsequent
        identical rows are removed.
        """

        dataframe = cls._validate_context()

        taxonomy = cls._taxonomy()

        if taxonomy != cls.DUPLICATE_TAXONOMY:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Duplicate resolution is available only "
                    "for Duplicate Records."
                ),
            )

        duplicate_mask = dataframe.duplicated(
            keep="first"
        )

        duplicate_rows = (
            dataframe.index[
                duplicate_mask
            ].tolist()
        )

        duplicate_groups = []

        if duplicate_rows:
            group_ids: Dict[Any, int] = {}
            next_group_id = 1

            for row_index in dataframe.index:
                if not duplicate_mask.loc[row_index]:
                    continue

                row_values = tuple(
                    dataframe.loc[row_index].tolist()
                )

                # pandas/numpy values can occasionally be unhashable.
                # Use a stable string representation only for group-ID
                # bookkeeping; duplicate detection itself is still
                # performed by pandas above.
                try:
                    group_key = row_values
                    hash(group_key)
                except TypeError:
                    group_key = tuple(
                        repr(value)
                        for value in row_values
                    )

                if group_key not in group_ids:
                    group_ids[group_key] = next_group_id
                    next_group_id += 1

                duplicate_groups.append(
                    {
                        "group": group_ids[group_key],
                        "row_index": row_index,
                    }
                )

        return {
            "success": True,
            "taxonomy": taxonomy,
            "selected_column": app_state.selected_column,
            "affected_rows": len(duplicate_rows),
            "duplicate_row_indices": duplicate_rows,
            "duplicate_groups": duplicate_groups,
            "action": "clear_duplicates",
            "description": (
                "Clear duplicate records while keeping "
                "the first occurrence of each duplicate row."
            ),
        }

    # =====================================================
    # PLACEHOLDER RESOLUTION
    # =====================================================

    @classmethod
    def resolve_placeholders(
        cls,
        strategy: str,
        custom_value: Any = None,
    ) -> Dict[str, Any]:
        """Replace detected placeholders in the selected column only."""
        dataframe = cls._validate_context()
        taxonomy = cls._taxonomy()

        if taxonomy != cls.PLACEHOLDER_TAXONOMY:
            raise HTTPException(
                status_code=400,
                detail="Placeholder resolution can only be performed for Placeholder Values.",
            )

        strategy = str(strategy).strip().lower()
        column = app_state.selected_column
        source_series = dataframe[column]
        placeholder_mask = cls._placeholder_mask(source_series)
        affected_rows = dataframe.index[placeholder_mask].tolist()

        if not affected_rows:
            return {
                "success": True,
                "status": "no_changes",
                "taxonomy": taxonomy,
                "selected_column": column,
                "strategy": strategy,
                "affected_rows": 0,
                "affected_row_indices": [],
                "remaining_placeholders": 0,
                "next_step": "download",
                "message": "No placeholder values were found in the selected column.",
            }

        numerical = cls._is_numerical_column(source_series)
        allowed = (
            cls.PLACEHOLDER_NUMERICAL_OPTIONS
            if numerical
            else cls.PLACEHOLDER_CATEGORICAL_OPTIONS
        )
        if strategy not in allowed:
            column_kind = "numerical" if numerical else "categorical"
            raise HTTPException(
                status_code=400,
                detail=f"Invalid strategy for {column_kind} column. Choose one of: {', '.join(sorted(allowed))}.",
            )

        # Determine a replacement only for strategies that calculate or
        # provide a non-missing value. NaN is represented as the literal
        # string 'NaN' so the CSV visibly contains NaN, not an empty field.
        if strategy == "nan":
            replacement = "NaN"
        elif strategy == "custom":
            if custom_value is None or (isinstance(custom_value, str) and not custom_value.strip()):
                raise HTTPException(status_code=400, detail="A non-empty custom replacement value is required.")
            replacement = custom_value
            if numerical:
                try:
                    replacement = float(replacement)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail="The custom replacement value must be numeric for a numerical column.") from exc
        elif strategy in {"mean", "median"}:
            numeric_values = cls._numeric_conversion(source_series, placeholder_mask)
            if numeric_values.empty:
                raise HTTPException(status_code=400, detail=f"{strategy.title()} cannot be calculated because the selected column has no valid numeric values.")
            calculated_value = (
                numeric_values.mean()
                if strategy == "mean"
                else numeric_values.median()
            )
            replacement = cls._round_replacement_to_column_precision(
                source_series,
                numeric_values,
                calculated_value,
            )
        elif strategy == "mode":
            valid_values = source_series.loc[~placeholder_mask].dropna()
            modes = valid_values.mode()
            if modes.empty:
                raise HTTPException(status_code=400, detail="Mode cannot be calculated because the selected column has no valid values.")
            replacement = modes.iloc[0]
        else:
            raise HTTPException(status_code=400, detail="Invalid placeholder resolution strategy.")

        # Start from a full copy, but edit ONLY the selected column and ONLY
        # the rows detected by the same Layer 2 mask. Never call fillna on
        # the dataframe and never convert unrelated columns.
        repaired_dataframe = dataframe.copy(deep=True)
        repaired_column = repaired_dataframe[column].astype(object).copy()
        repaired_column.loc[affected_rows] = replacement
        repaired_dataframe[column] = repaired_column

        # Verify every selected affected row now contains the requested
        # replacement. For the NaN strategy, verify the literal text.
        if strategy == "nan":
            verified = repaired_dataframe.loc[affected_rows, column].map(
                lambda value: isinstance(value, str) and value == "NaN"
            )
            remaining_count = int((~verified).sum())
        else:
            remaining_mask = cls._placeholder_mask(repaired_dataframe[column])
            remaining_count = int(remaining_mask.loc[affected_rows].sum())

        actual_repaired_count = len(affected_rows) - remaining_count
        if actual_repaired_count != len(affected_rows):
            raise HTTPException(
                status_code=500,
                detail=f"Only {actual_repaired_count} of {len(affected_rows)} detected rows were replaced in column '{column}'.",
            )

        cls._update_dataset(repaired_dataframe)
        cls._store_operation(
            operation_type="placeholder_resolution",
            affected_rows=actual_repaired_count,
            metadata={
                "column": column,
                "strategy": strategy,
                "replacement_value": replacement,
                "column_type": "numerical" if numerical else "categorical",
                "affected_row_indices": affected_rows,
                "remaining_placeholders": remaining_count,
            },
        )

        return {
            "success": True,
            "status": "resolved",
            "taxonomy": taxonomy,
            "selected_column": column,
            "strategy": strategy,
            "replacement_value": replacement,
            "column_type": "numerical" if numerical else "categorical",
            "affected_rows": actual_repaired_count,
            "affected_row_indices": affected_rows,
            "remaining_placeholders": remaining_count,
            "next_step": "download",
            "message": f"{actual_repaired_count} placeholder value(s) were replaced in column '{column}' with {replacement}.",
        }

    # =====================================================
    # DUPLICATE RESOLUTION
    # =====================================================

    @classmethod
    def clear_duplicates(
        cls,
    ) -> Dict[str, Any]:
        """
        Clear duplicate records.

        The first occurrence is retained and subsequent exact
        duplicate rows are removed, matching the existing
        DuplicateRecordRepair implementation.
        """

        dataframe = cls._validate_context()

        taxonomy = cls._taxonomy()

        if taxonomy != cls.DUPLICATE_TAXONOMY:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Duplicate resolution can only be "
                    "performed for Duplicate Records."
                ),
            )

        duplicate_mask = dataframe.duplicated(
            keep="first"
        )

        duplicate_rows = (
            dataframe.index[
                duplicate_mask
            ].tolist()
        )

        duplicate_count = len(
            duplicate_rows
        )

        # -------------------------------------------------
        # Nothing to remove
        # -------------------------------------------------

        if duplicate_count == 0:
            # Still store a minimal operation so that the
            # download layer can continue to the repaired
            # dataset without creating audit/report entries.

            cls._update_dataset(
                dataframe.copy(
                    deep=True
                )
            )

            cls._store_operation(
                operation_type="duplicate_resolution",
                affected_rows=0,
                metadata={
                    "duplicates_removed": 0,
                    "removed_row_indices": [],
                    "method": (
                        "Exact duplicate row removal"
                    ),
                },
            )

            return {
                "success": True,
                "status": "no_changes",
                "taxonomy": taxonomy,
                "selected_column": app_state.selected_column,
                "duplicates_removed": 0,
                "affected_rows": 0,
                "removed_row_indices": [],
                "next_step": "download",
                "message": (
                    "No duplicate records were found."
                ),
            }

        # -------------------------------------------------
        # Remove duplicates
        # -------------------------------------------------

        repaired_dataframe = (
            dataframe
            .drop(
                index=duplicate_rows
            )
            .reset_index(
                drop=True
            )
        )

        # -------------------------------------------------
        # Update shared dataset
        # -------------------------------------------------

        cls._update_dataset(
            repaired_dataframe
        )

        # -------------------------------------------------
        # Store lightweight download authorization
        # -------------------------------------------------

        cls._store_operation(
            operation_type="duplicate_resolution",
            affected_rows=duplicate_count,
            metadata={
                "duplicates_removed": duplicate_count,
                "removed_row_indices": duplicate_rows,
                "method": (
                    "Exact duplicate row removal"
                ),
                "original_row_count": len(dataframe),
                "final_row_count": len(
                    repaired_dataframe
                ),
            },
        )

        return {
            "success": True,
            "status": "resolved",
            "taxonomy": taxonomy,
            "selected_column": app_state.selected_column,
            "duplicates_removed": duplicate_count,
            "affected_rows": duplicate_count,
            "removed_row_indices": duplicate_rows,
            "original_row_count": len(dataframe),
            "final_row_count": len(
                repaired_dataframe
            ),
            "next_step": "download",
            "message": (
                f"{duplicate_count} duplicate "
                "record(s) were removed successfully. "
                "The first occurrence of each duplicate "
                "record was retained."
            ),
        }

    # =====================================================
    # DATASET UPDATE
    # =====================================================

    @staticmethod
    def _update_dataset(
        dataframe: pd.DataFrame,
    ) -> None:
        """
        Update the shared EHRDataset.

        DAR intentionally does not create explainability,
        decision-trace, audit, or report entries.
        """

        if app_state.dataset is None:
            raise HTTPException(
                status_code=500,
                detail="Dataset state is unavailable.",
            )

        app_state.dataset.update(
            dataframe
        )

        app_state.dataset.repaired_data = (
            dataframe.copy(
                deep=True
            )
        )

    # =====================================================
    # LIGHTWEIGHT DOWNLOAD OPERATION
    # =====================================================

    @staticmethod
    def _store_operation(
        operation_type: str,
        affected_rows: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Store the minimum operation information required by
        the existing download layer.

        This is deliberately NOT an audit entry and does not
        generate a report or explainability trace.
        """

        taxonomy = app_state.selected_taxonomy

        if hasattr(taxonomy, "value"):
            taxonomy = taxonomy.value

        operation = {
            "execution_mode": (
                DirectResolutionService.DIRECT_MODE
            ),
            "operation_type": operation_type,
            "taxonomy": str(taxonomy),
            "column": app_state.selected_column,
            "affected_rows": int(
                affected_rows
            ),
            "metadata": metadata or {},
        }

        if getattr(
            app_state,
            "repair_operations",
            None,
        ) is None:
            app_state.repair_operations = []

        app_state.repair_operations.append(
            operation
        )

        # Keep the existing backward-compatible history
        # synchronized, without creating audit/report data.
        if getattr(
            app_state,
            "repair_history",
            None,
        ) is None:
            app_state.repair_history = []

        app_state.repair_history.append(
            operation.copy()
        )
