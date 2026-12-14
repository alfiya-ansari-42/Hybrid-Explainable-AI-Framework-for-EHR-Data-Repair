import datetime as dt
import hashlib
from time import perf_counter
from copy import deepcopy
from pathlib import Path
import math
from decimal import Decimal, ROUND_HALF_UP
import re

import numpy as np
import pandas as pd

from fastapi import HTTPException

from backend.api.schemas.review_request import ReviewRequest
from backend.core.state import app_state
from backend.services.audit_service import AuditService
from modules.common.assessment_result import AssessmentResult
from modules.common.clinical_entity import ClinicalEntity
from modules.common.repair_method import RepairMethod
from modules.common.taxonomy import Taxonomy
from modules.layer5_hybrid_repair.repair_dispatcher import RepairDispatcher


class RepairService:
    """
    Service responsible for executing the selected repair strategy.

    Supports sequential column repair within one repair session.

    Medical / Clinical columns routed to LLM-Based Repair receive
    an additional evidence-review workflow:

        assessment
            ->
        medical LLM review
            ->
        approve / retry / reject
            ->
        repair

    The enhanced workflow is activated when the selected taxonomy routes the
    operation to the medical LLM repair workflow.

    Non-medical and non-LLM operations continue through the existing
    repair flow.
    """

    HUMAN_MODE = "Human-in-the-Loop"
    AUTOMATIC_MODE = "Fully Automatic"

    # Medical LLM review is intentionally limited to three attempts.
    MAX_MEDICAL_LLM_ATTEMPTS = 3

    # Canonical method names retained for LLM repair compatibility.
    LLM_METHOD_NAMES = {
        "LLM-Based Repair",
        "LLM Based Repair",
        "LLM-Based",
        "LLM Based",
    }

    # =====================================================
    # JSON-SAFE VALUE CONVERSION
    # =====================================================

    @staticmethod
    def _json_safe(value):
        """
        Convert pandas / NumPy / Enum values into JSON-safe values.
        """

        if value is None:
            return None

        if value is pd.NA or value is pd.NaT:
            return None

        if hasattr(value, "value"):
            return RepairService._json_safe(value.value)

        if isinstance(value, np.generic):
            value = value.item()

            if isinstance(value, float):
                if not math.isfinite(value):
                    return None

            return value

        if isinstance(value, float):
            if not math.isfinite(value):
                return None

            return value

        if isinstance(value, pd.Timestamp):
            if pd.isna(value):
                return None

            return value.isoformat()

        if isinstance(value, dt.datetime):
            return value.isoformat()

        if isinstance(value, dict):
            return {
                str(key): RepairService._json_safe(val)
                for key, val in value.items()
            }

        if isinstance(value, list):
            return [
                RepairService._json_safe(item)
                for item in value
            ]

        if isinstance(value, tuple):
            return [
                RepairService._json_safe(item)
                for item in value
            ]

        return value

    # =====================================================
    # PERSIST FINAL REPAIRED DATASET
    # =====================================================

    @staticmethod
    def _persist_repaired_dataset():
        """
        Persist the latest cumulative repaired dataframe to disk.

        The application state is intentionally in-memory, but the Reports
        download endpoint may be called after a backend reload/restart. A
        durable CSV export gives that endpoint an authoritative fallback
        without changing the repair workflow itself.
        """

        dataset = getattr(app_state, "dataset", None)
        dataframe = (
            getattr(dataset, "current_data", None)
            if dataset is not None
            else None
        )

        if dataframe is None:
            return None

        # Final safety boundary for Unit Inconsistency + Human-in-the-Loop:
        # any value explicitly entered by the reviewer is authoritative and
        # must survive persistence even if another downstream step recreated
        # a dataframe from the original LLM proposal. This is intentionally
        # scoped to stored HITL unit overrides and therefore does not alter
        # other taxonomies or automatic repairs.
        dataframe = RepairService._apply_unit_human_overrides(
            dataframe.copy(deep=True)
        )

        if dataset is not None:
            dataset.current_data = dataframe.copy(deep=True)
            dataset.repaired_data = dataframe.copy(deep=True)

        export_directory = (
            Path(__file__).resolve().parents[2]
            / "outputs"
            / "repaired_datasets"
        )
        export_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        export_path = (
            export_directory
            / "repaired_dataset.csv"
        )
        temporary_path = (
            export_directory
            / "repaired_dataset.csv.tmp"
        )

        try:
            dataframe.to_csv(
                temporary_path,
                index=False,
            )
            temporary_path.replace(export_path)
        except Exception as exc:
            try:
                if temporary_path.exists():
                    temporary_path.unlink()
            except OSError:
                pass

            # The repair itself remains authoritative in memory. Persisting
            # the export is a download-support operation and must not undo a
            # successful repair when the filesystem is temporarily unavailable.
            return {
                "path": None,
                "error": str(exc),
            }

        app_state.repaired_dataset_path = str(
            export_path
        )
        app_state.repaired_dataset_filename = (
            "repaired_dataset.csv"
        )

        return {
            "path": str(export_path),
            "error": None,
        }

    # =====================================================
    # ENUM VALUE CONVERSION
    # =====================================================

    @staticmethod
    def _enum_value(value):
        """
        Safely extract the string value from an Enum-like object.
        """

        if value is None:
            return None

        if hasattr(value, "value"):
            return value.value

        return str(value)

    @staticmethod
    def _selected_grouping_column():
        """
        Resolve the explicitly selected grouping identifier for Unit
        Inconsistency repair.

        Only explicit selection fields are accepted. General related/context
        columns are deliberately not guessed as grouping keys.
        """
        metadata = RepairService._assessment_metadata()
        candidates = (
            getattr(app_state, "grouping_column", None),
            getattr(app_state, "selected_grouping_column", None),
            getattr(app_state, "group_column", None),
            getattr(app_state, "grouping_identifier", None),
            metadata.get("grouping_column"),
            metadata.get("selected_grouping_column"),
            metadata.get("group_column"),
            metadata.get("grouping_identifier"),
        )
        dataframe = getattr(getattr(app_state, "dataset", None), "current_data", None)
        for candidate in candidates:
            if isinstance(candidate, str):
                candidate = candidate.strip()
                if candidate and (dataframe is None or candidate in dataframe.columns):
                    return candidate
        return None

    # =====================================================
    # BUILD ASSESSMENT CONTEXT WITHOUT METHOD SELECTION
    # =====================================================

    @staticmethod
    def _dataframe_signature(dataframe):
        """Return a stable signature so assessments are never reused across uploads."""
        if not isinstance(dataframe, pd.DataFrame):
            return None
        try:
            digest = hashlib.sha256()
            digest.update(repr(tuple(dataframe.columns)).encode("utf-8", errors="replace"))
            digest.update(repr(tuple(dataframe.shape)).encode("utf-8", errors="replace"))
            # Hash index and cell values; this catches same-size uploads with different data.
            hashed = pd.util.hash_pandas_object(dataframe, index=True, categorize=True)
            digest.update(hashed.to_numpy(dtype="uint64", copy=False).tobytes())
            return digest.hexdigest()
        except Exception:
            # A conservative fallback still distinguishes most dataframe changes.
            try:
                payload = dataframe.astype(str).to_csv(index=True, lineterminator="\n")
                return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()
            except Exception:
                return None

    @staticmethod
    def _ensure_assessment():
        """
        Build the repair assessment directly from the Layer-2 quality
        assessment context when the legacy Method Selection layer is not
        used.

        Layer 2 already stores the selected taxonomy, selected column,
        related/unit configuration, and detected affected rows.

        The repair layer still needs an AssessmentResult object because the
        existing dispatcher and repair engines consume that common contract.
        This helper creates that object from the user's selected taxonomy
        instead of waiting for the removed Method Selection layer.
        """

        assessment = getattr(
            app_state,
            "assessment",
            None,
        )

        if assessment is not None:
            current_column = getattr(
                app_state,
                "selected_column",
                None,
            )

            current_taxonomy = RepairService._enum_value(
                getattr(
                    app_state,
                    "selected_taxonomy",
                    None,
                )
            )

            assessment_column = getattr(
                assessment,
                "column_name",
                None,
            )

            assessment_taxonomy = RepairService._enum_value(
                getattr(
                    assessment,
                    "detected_taxonomy",
                    None,
                )
            )

            # Reuse an assessment only when its selected context AND the exact
            # active dataframe match. Column/taxonomy alone are insufficient:
            # uploading a new CSV with the same selected column previously let
            # stale row indices and scanned-row counts leak into repair.
            current_dataframe = getattr(
                getattr(app_state, "dataset", None),
                "current_data",
                None,
            )
            current_signature = RepairService._dataframe_signature(current_dataframe)
            existing_metadata = getattr(assessment, "metadata", None)
            existing_signature = (
                existing_metadata.get("_dataset_signature")
                if isinstance(existing_metadata, dict)
                else None
            )
            if (
                assessment_column == current_column
                and assessment_taxonomy == current_taxonomy
                and current_signature is not None
                and existing_signature == current_signature
            ):
                # Keep the current selected unit/group configuration in sync
                # even when the assessment itself can be reused.
                if not isinstance(getattr(assessment, "metadata", None), dict):
                    assessment.metadata = {}
                if current_taxonomy == "Unit Inconsistencies":
                    current_metadata = assessment.metadata
                    selected_unit = getattr(app_state, "unit_column", None)
                    selected_group = RepairService._selected_grouping_column()
                    if selected_unit:
                        current_metadata["unit_column"] = selected_unit
                    if selected_group:
                        current_metadata["grouping_column"] = selected_group
                        current_metadata["selected_grouping_column"] = selected_group
                        current_metadata["grouping_is_context_only"] = True
                    current_dataframe = getattr(
                        getattr(app_state, "dataset", None),
                        "current_data",
                        None,
                    )
                    configured_context_column = current_metadata.get(
                        "measurement_context_column"
                    )
                    available_columns = getattr(current_dataframe, "columns", [])
                    if (
                        not isinstance(configured_context_column, str)
                        or configured_context_column not in available_columns
                    ):
                        if "label" in available_columns:
                            current_metadata["measurement_context_column"] = "label"
                        else:
                            current_metadata.pop("measurement_context_column", None)
                    combined = getattr(app_state, "combined_value_unit", None)
                    if combined is not None:
                        current_metadata["combined_value_unit"] = combined
                return assessment

            # The user selected a new repair context. Clear the previous
            # assessment and all uncommitted proposals so an old suggestion
            # cannot be reviewed against a different column/taxonomy. This
            # deliberately preserves the committed dataframe and repair history.
            app_state.clear_pending_proposals()
            app_state.assessment = None
            app_state.repair_result = None
            assessment = None

        dataset = getattr(
            app_state,
            "dataset",
            None,
        )

        if dataset is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload a dataset first.",
            )

        selected_column = getattr(
            app_state,
            "selected_column",
            None,
        )

        if selected_column is None:
            raise HTTPException(
                status_code=400,
                detail="Please select a column first.",
            )

        selected_taxonomy = getattr(
            app_state,
            "selected_taxonomy",
            None,
        )

        if selected_taxonomy is None:
            raise HTTPException(
                status_code=400,
                detail="Please select an error taxonomy first.",
            )

        taxonomy_text = RepairService._enum_value(
            selected_taxonomy
        )

        taxonomy = None

        for candidate in Taxonomy:
            if candidate.value == taxonomy_text:
                taxonomy = candidate
                break

        if taxonomy is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "The selected error taxonomy is not supported: "
                    f"{taxonomy_text}"
                ),
            )

        # Direct seven-taxonomy repair routing replaces only the removed
        # Method Selection layer. The existing repair engines remain intact.
        llm_taxonomies = {
            Taxonomy.IMPLAUSIBLE_VALUES,
            Taxonomy.TEMPORAL_INCONSISTENCIES,
            Taxonomy.UNIT_INCONSISTENCIES,
            Taxonomy.SEMANTIC_CONTEXTUAL_INCONSISTENCIES,
        }

        if taxonomy in llm_taxonomies:
            repair_method = RepairMethod.LLM_BASED
        elif taxonomy == Taxonomy.STATISTICAL_ANOMALIES:
            repair_method = RepairMethod.STATISTICAL
        else:
            repair_method = RepairMethod.RULE_BASED

        profile = getattr(
            dataset,
            "profile",
            {},
        )

        quality_assessment = (
            profile.get(
                "quality_assessment",
                {},
            )
            if isinstance(profile, dict)
            else {}
        )

        detected_issues = (
            quality_assessment.get(
                "issues",
                {},
            ).get(
                selected_column,
                [],
            )
            if isinstance(quality_assessment, dict)
            else []
        )

        matching_issue = None

        for issue in detected_issues:
            if not isinstance(issue, dict):
                continue

            issue_taxonomy = RepairService._enum_value(
                issue.get("taxonomy")
            )

            if issue_taxonomy == taxonomy.value:
                matching_issue = issue
                break

        matching_issue = matching_issue or {}

        affected_rows = matching_issue.get(
            "row_indices",
            matching_issue.get(
                "affected_row_indices",
                matching_issue.get(
                    "rows",
                    matching_issue.get(
                        "error_rows",
                        matching_issue.get(
                            "affected_rows",
                            [],
                        ),
                    ),
                ),
            ),
        )

        if affected_rows is None:
            affected_rows = []

        affected_rows = list(
            dict.fromkeys(
                affected_rows
            )
        )

        related_columns = getattr(
            app_state,
            "related_columns",
            None,
        )

        unit_column = getattr(
            app_state,
            "unit_column",
            None,
        )

        combined_value_unit = getattr(
            app_state,
            "combined_value_unit",
            None,
        )
        grouping_column = RepairService._selected_grouping_column()

        is_medical_llm_repair = (
            taxonomy in llm_taxonomies
        )

        metadata = {
            "_dataset_signature": RepairService._dataframe_signature(
                getattr(dataset, "current_data", None)
            ),
            "selected_taxonomy": taxonomy.value,
            "error_rows": affected_rows,
            "affected_rows": affected_rows,
            "affected_row_indices": affected_rows,
            "related_columns": related_columns or [],
            "unit_column": unit_column,
            "grouping_column": grouping_column,
            "selected_grouping_column": grouping_column,
            "grouping_is_context_only": True,
            "measurement_context_column": (
                "label"
                if "label" in getattr(getattr(dataset, "current_data", None), "columns", [])
                else None
            ),
            "combined_value_unit": combined_value_unit,
            "repair_method_selected_from_taxonomy": True,
            "method_selection_layer_removed": True,
            "medical_llm_repair": is_medical_llm_repair,
            "enhanced_medical_workflow": is_medical_llm_repair,
            "data_domain": (
                "Clinical / Medical"
                if is_medical_llm_repair
                else "Personal / Administrative"
            ),
        }

        if matching_issue:
            for key in (
                "observation_type",
                "observation_types",
                "missing_rows",
                "blank_rows",
                "llm_detection_scope",
                "requires_llm_detection",
                "groups",
                "repair_failed_rows",
                "scanned_rows",
                "unit_column",
                "attribute_column",
                "unit_context",
                "grouping_column",
                "selected_grouping_column",
                "comparison_groups",
                "expression_rows",
                "expression_values",
                "unit_conversion_rows",
            ):
                if key in matching_issue:
                    metadata[key] = RepairService._json_safe(
                        matching_issue[key]
                    )

        # A grouping identifier is optional. Use it only when explicitly
        # configured and present in the active dataframe; never infer it from
        # patient, item, or related columns.
        if taxonomy == Taxonomy.UNIT_INCONSISTENCIES:
            candidate_group = (
                metadata.get("grouping_column")
                or metadata.get("selected_grouping_column")
                or grouping_column
            )
            current_dataframe = getattr(dataset, "current_data", None)
            if (
                isinstance(candidate_group, str)
                and candidate_group in getattr(current_dataframe, "columns", [])
            ):
                metadata["grouping_column"] = candidate_group
                metadata["selected_grouping_column"] = candidate_group
                metadata["grouping_is_context_only"] = True
            else:
                metadata.pop("grouping_column", None)
                metadata.pop("selected_grouping_column", None)
                metadata["grouping_is_context_only"] = True

        assessment = AssessmentResult(
            column_name=selected_column,
            clinical_entity=ClinicalEntity.OTHER,
            detected_taxonomy=taxonomy,
            recommended_method=repair_method,
            confidence=1.0,
            reasoning=(
                "Repair strategy selected directly from the user-selected "
                "error taxonomy after removal of the separate Method "
                "Selection layer."
            ),
            metadata=metadata,
        )

        app_state.assessment = assessment

        assessments = getattr(
            dataset,
            "assessments",
            None,
        )

        if isinstance(assessments, list):
            if assessment not in assessments:
                assessments.append(assessment)

        return assessment

    # =====================================================
    # MEDICAL LLM WORKFLOW DETECTION
    # =====================================================

    @staticmethod
    def _assessment_metadata():
        """
        Return assessment metadata safely.
        """

        assessment = getattr(
            app_state,
            "assessment",
            None,
        )

        if assessment is None:
            return {}

        metadata = getattr(
            assessment,
            "metadata",
            None,
        )

        return metadata if isinstance(metadata, dict) else {}

    @staticmethod
    def _is_unit_inconsistency_repair():
        """Return True only for the active Unit Inconsistency taxonomy."""
        assessment = getattr(app_state, "assessment", None)
        assessment_taxonomy = (
            RepairService._enum_value(
                getattr(assessment, "detected_taxonomy", None)
            )
            if assessment is not None
            else None
        )
        selected_taxonomy = RepairService._enum_value(
            getattr(app_state, "selected_taxonomy", None)
        )
        candidates = {
            str(value or "").strip().casefold()
            for value in (assessment_taxonomy, selected_taxonomy)
            if value is not None
        }
        return "unit inconsistencies" in candidates

    @staticmethod
    def _resolve_review_dataframe_index(dataframe, requested, prefer_row_id=False):
        """Resolve a review row identifier to the actual pandas dataframe index.

        Unit-Inconsistency proposals may expose a dataset-visible ``row_id``
        while pandas internally uses a zero-based index. Human review must
        resolve the visible identifier first when that column is present.
        Other taxonomies keep the original direct dataframe-index behavior.
        """
        if dataframe is None:
            return None

        if prefer_row_id and "row_id" in dataframe.columns:
            requested_text = str(requested).strip()
            try:
                matches = dataframe.index[
                    dataframe["row_id"].astype(str).str.strip() == requested_text
                ]
                if len(matches) > 0:
                    return matches[0]
            except Exception:
                pass

        try:
            if requested in dataframe.index:
                return requested
        except Exception:
            pass

        requested_text = str(requested)
        for candidate in dataframe.index:
            if str(candidate) == requested_text:
                return candidate

        return None

    @staticmethod
    def _coerce_unit_human_value(value, dataframe, row_index, selected_column):
        """
        Preserve the existing numeric dtype for Unit Inconsistency HITL.

        The frontend intentionally sends the human input as text because the
        same Modify control is shared across taxonomies. Unit Inconsistency's
        primary value column is numerical, so convert numeric text back to a
        numeric value before it reaches pandas. Non-numeric input is preserved
        unchanged for backward compatibility.
        """
        if value is None or dataframe is None or selected_column not in dataframe.columns:
            return value

        try:
            current_value = dataframe.loc[row_index, selected_column]
        except (KeyError, IndexError, TypeError):
            current_value = None

        is_numeric_context = False
        if pd.api.types.is_numeric_dtype(dataframe[selected_column].dtype):
            is_numeric_context = True
        elif current_value is not None and not pd.isna(current_value):
            is_numeric_context = isinstance(
                current_value, (int, float, np.integer, np.floating)
            ) and not isinstance(current_value, bool)

        if not is_numeric_context or not isinstance(value, str):
            return value

        text = value.strip()
        if not text:
            return value

        try:
            numeric = pd.to_numeric(text)
        except (TypeError, ValueError):
            return value

        if isinstance(numeric, np.generic):
            numeric = numeric.item()

        if isinstance(numeric, float) and not math.isfinite(numeric):
            return value

        return numeric

    @staticmethod
    def _coerce_human_value_to_column_dtype(
        value,
        dataframe,
        row_index,
        selected_column,
    ):
        """
        Convert a Human-in-the-Loop replacement value to the dtype expected
        by the selected dataframe column.

        The review UI uses a text input for Modify, so numeric values arrive
        from the frontend as strings (for example, ``"81"``). Pandas integer
        columns cannot accept that string directly. This helper only adapts
        the value's Python/pandas type to the existing column dtype; it does
        not change the repair decision, proposed value, selected rows, or any
        other repair workflow.
        """
        if value is None or dataframe is None or selected_column not in dataframe.columns:
            return value

        dtype = dataframe[selected_column].dtype

        # Text/categorical columns keep the existing value unchanged.
        if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
            return value

        # Boolean columns: accept the common textual representations used by
        # the shared Modify input.
        if pd.api.types.is_bool_dtype(dtype):
            if isinstance(value, str):
                normalized = value.strip().lower()
                if normalized in {"true", "1", "yes"}:
                    return True
                if normalized in {"false", "0", "no"}:
                    return False
            return value

        # Integer columns are the case shown in the current error: the UI
        # sends "81" while the dataframe column is int64.
        if pd.api.types.is_integer_dtype(dtype):
            try:
                numeric = pd.to_numeric(value)
                if isinstance(numeric, np.generic):
                    numeric = numeric.item()
                if isinstance(numeric, float) and not math.isfinite(numeric):
                    return value
                if float(numeric).is_integer():
                    return int(numeric)
            except (TypeError, ValueError, OverflowError):
                return value
            return value

        # Floating-point columns should receive a Python float rather than
        # the string supplied by the HTML input.
        if pd.api.types.is_float_dtype(dtype):
            try:
                numeric = float(value)
                if math.isfinite(numeric):
                    return numeric
            except (TypeError, ValueError, OverflowError):
                return value
            return value

        # Datetime columns are handled without changing the existing value
        # semantics for other dtypes.
        if pd.api.types.is_datetime64_any_dtype(dtype):
            try:
                converted = pd.to_datetime(value)
                if not pd.isna(converted):
                    return converted
            except (TypeError, ValueError):
                return value

        return value

    @staticmethod
    def _record_unit_human_override(
        row_indices,
        replacement_value,
        dataframe,
        selected_column,
        unit_column=None,
    ):
        """
        Persist reviewer-entered Unit Inconsistency values in assessment
        metadata so later layers and exports cannot revert them to the LLM
        proposal.
        """
        if not RepairService._is_unit_inconsistency_repair():
            return

        assessment = getattr(app_state, "assessment", None)
        if assessment is None:
            return

        if not isinstance(getattr(assessment, "metadata", None), dict):
            assessment.metadata = {}

        overrides = assessment.metadata.setdefault(
            "unit_human_overrides", {}
        )
        if not isinstance(overrides, dict):
            overrides = {}
            assessment.metadata["unit_human_overrides"] = overrides

        for row_index in row_indices or []:
            try:
                # row_indices passed here are already resolved internal
                # dataframe indices by _apply_medical_proposal. Do not resolve
                # them through row_id again, because a visible row_id can
                # numerically collide with a different pandas index.
                actual_index = RepairService._resolve_review_dataframe_index(
                    dataframe,
                    row_index,
                    prefer_row_id=False,
                )
                if actual_index is None:
                    continue

                value = RepairService._coerce_unit_human_value(
                    replacement_value,
                    dataframe,
                    actual_index,
                    selected_column,
                )
                unit_value = (
                    dataframe.loc[actual_index, unit_column]
                    if unit_column and unit_column in dataframe.columns
                    else None
                )
                overrides[str(row_index)] = {
                    # Keep the identifier used by the review UI so it can be
                    # resolved against row_id on later layers. Also retain the
                    # actual pandas index as a fallback.
                    "row_index": RepairService._json_safe(row_index),
                    "dataframe_index": RepairService._json_safe(actual_index),
                    "value": RepairService._json_safe(value),
                    "unit": RepairService._json_safe(unit_value),
                    "column": selected_column,
                    "unit_column": unit_column,
                }
            except (KeyError, IndexError, TypeError):
                continue

        assessment.metadata["unit_human_overrides"] = RepairService._json_safe(overrides)
        assessment.metadata["human_decision"] = "Modified"
        assessment.metadata["repair_source"] = "Human Reviewer"

    @staticmethod
    def _apply_unit_human_overrides(dataframe):
        """
        Reapply authoritative Unit Inconsistency HITL values to a dataframe.

        This is a no-op for every other taxonomy and when no human overrides
        exist. It is used before persistence and before downstream repair
        summaries so the final dataset, audit trail, explainability layer,
        and download all observe the same final values.
        """
        if dataframe is None or not RepairService._is_unit_inconsistency_repair():
            return dataframe

        metadata = RepairService._assessment_metadata()
        overrides = metadata.get("unit_human_overrides", {})
        if not isinstance(overrides, dict) or not overrides:
            return dataframe

        selected_column = getattr(
            getattr(app_state, "assessment", None),
            "column_name",
            None,
        ) or getattr(app_state, "selected_column", None)
        if selected_column not in dataframe.columns:
            return dataframe

        for key, override in overrides.items():
            if not isinstance(override, dict):
                continue

            requested = override.get("row_index", key)
            # The stored row_index is the internal dataframe index recorded
            # by _record_unit_human_override, not the UI's visible row_id.
            # Resolve it as an index first to avoid row_id/index collisions.
            actual_index = RepairService._resolve_review_dataframe_index(
                dataframe,
                requested,
                prefer_row_id=False,
            )
            if actual_index is None:
                fallback_index = override.get("dataframe_index")
                actual_index = RepairService._resolve_review_dataframe_index(
                    dataframe,
                    fallback_index,
                    prefer_row_id=False,
                )
            if actual_index is None:
                continue

            value = RepairService._coerce_unit_human_value(
                override.get("value"),
                dataframe,
                actual_index,
                selected_column,
            )
            dataframe.loc[actual_index, selected_column] = value

            unit_column = override.get("unit_column")
            if unit_column and unit_column in dataframe.columns and "unit" in override:
                dataframe.loc[actual_index, unit_column] = override.get("unit")

        return dataframe

    @staticmethod
    def _is_medical_llm_repair():
        """
        Return True ONLY for a medical/clinical column that has
        explicitly been routed to LLM-Based Repair by Layer 3.

        This is deliberately metadata-driven so the existing
        architecture remains intact.
        """

        assessment = getattr(
            app_state,
            "assessment",
            None,
        )

        if assessment is None:
            return False

        metadata = RepairService._assessment_metadata()

        explicit_flag = metadata.get(
            "medical_llm_repair",
            metadata.get(
                "enhanced_medical_workflow",
                False,
            ),
        )

        if bool(explicit_flag):
            return True

        domain = str(
            metadata.get(
                "data_domain",
                "",
            )
            or ""
        ).strip().lower()

        method = RepairService._enum_value(
            getattr(
                assessment,
                "recommended_method",
                None,
            )
        )

        method_lower = str(
            method or ""
        ).strip().lower()

        is_medical_domain = (
            domain in {
                "clinical / medical",
                "clinical/medical",
                "medical",
                "clinical",
            }
        )

        is_llm_method = (
            method in RepairService.LLM_METHOD_NAMES
            or "llm" in method_lower
        )

        taxonomy = RepairService._enum_value(
            getattr(assessment, "detected_taxonomy", None)
        )
        is_unit_taxonomy = taxonomy == "Unit Inconsistencies"

        return (
            is_llm_method
            and (is_medical_domain or is_unit_taxonomy)
        )

    @staticmethod
    def _medical_attempt():
        """
        Return the current medical LLM review attempt.
        """

        metadata = RepairService._assessment_metadata()

        try:
            attempt = int(
                metadata.get(
                    "medical_llm_attempt",
                    0,
                )
                or 0
            )
        except (TypeError, ValueError):
            attempt = 0

        return max(0, attempt)

    @staticmethod
    def _set_medical_attempt(attempt):
        """
        Persist the medical LLM review attempt in assessment metadata.
        """

        assessment = getattr(
            app_state,
            "assessment",
            None,
        )

        if assessment is None:
            return

        if not hasattr(
            assessment,
            "metadata",
        ) or not isinstance(
            assessment.metadata,
            dict,
        ):
            assessment.metadata = {}

        assessment.metadata[
            "medical_llm_attempt"
        ] = int(attempt)

        assessment.metadata[
            "medical_llm_max_attempts"
        ] = RepairService.MAX_MEDICAL_LLM_ATTEMPTS

    @staticmethod
    def _medical_pending_proposal():
        """
        Return the currently pending medical LLM proposal, if any.

        The proposal is deliberately kept outside dataset.current_data until
        the user explicitly approves it.
        """
        return getattr(
            app_state,
            "medical_llm_pending_proposal",
            None,
        )

    @staticmethod
    def _set_medical_pending_proposal(proposal):
        """Store or clear the pending medical LLM proposal."""
        setattr(
            app_state,
            "medical_llm_pending_proposal",
            proposal,
        )

    @staticmethod
    def _clear_medical_pending_proposal():
        """Clear the pending medical LLM proposal."""
        if hasattr(app_state, "medical_llm_pending_proposal"):
            setattr(
                app_state,
                "medical_llm_pending_proposal",
                None,
            )

    @staticmethod
    def _is_statistical_anomaly_repair():
        """
        Return True only when the active repair assessment is Statistical Anomalies.

        The taxonomy may arrive as an Enum, a differently-cased string, or from
        the current selected taxonomy while an assessment is being rebuilt.
        Normalising both sources prevents a statistical operation from falling
        through into the medical LLM workflow.
        """
        assessment = getattr(app_state, "assessment", None)

        assessment_taxonomy = RepairService._enum_value(
            getattr(assessment, "detected_taxonomy", None)
        ) if assessment is not None else None

        selected_taxonomy = RepairService._enum_value(
            getattr(app_state, "selected_taxonomy", None)
        )

        candidates = {
            str(value or "").strip().casefold()
            for value in (assessment_taxonomy, selected_taxonomy)
            if value is not None
        }

        return "statistical anomalies" in candidates

    @staticmethod
    def _statistical_pending_proposal():
        """Return the pending Statistical Anomaly proposal, if present."""
        return getattr(
            app_state,
            "statistical_pending_proposal",
            None,
        )

    @staticmethod
    def _set_statistical_pending_proposal(proposal):
        setattr(
            app_state,
            "statistical_pending_proposal",
            proposal,
        )

    @staticmethod
    def _clear_statistical_pending_proposal():
        if hasattr(app_state, "statistical_pending_proposal"):
            setattr(
                app_state,
                "statistical_pending_proposal",
                None,
            )

    @staticmethod
    def _statistical_row_preview(
        before_dataframe,
        proposed_dataframe,
        selected_column,
        affected_rows,
        replacement_value,
        row_value_overrides=None,
    ):
        """Build row-level proposal previews without modifying live data."""
        preview = []

        for requested in affected_rows or []:
            before_index = requested
            after_index = requested

            if before_index not in before_dataframe.index:
                before_index = next(
                    (candidate for candidate in before_dataframe.index if str(candidate) == str(requested)),
                    None,
                )
            if after_index not in proposed_dataframe.index:
                after_index = next(
                    (candidate for candidate in proposed_dataframe.index if str(candidate) == str(requested)),
                    None,
                )

            if before_index is None or after_index is None:
                continue

            original = before_dataframe.loc[before_index, selected_column]
            proposed = (row_value_overrides or {}).get(str(before_index), proposed_dataframe.loc[after_index, selected_column])

            preview.append({
                "row_index": RepairService._json_safe(before_index),
                "original_value": RepairService._json_safe(original),
                "proposed_value": RepairService._json_safe(proposed),
                "repaired_value": RepairService._json_safe(proposed),
                "replacement_value": RepairService._json_safe(replacement_value),
                "status": "pending",
                "proposal_status": "pending",
                "explanation": (
                    "This numerical value was identified using IQR-based detection. "
                    "A KNN estimate is calculated from the nearest valid non-anomalous "
                    "rows using automatically selected supporting features and K."
                ),
                "evidence": [],
                "confidence": 90.0,
            })

        return RepairService._json_safe(preview)

    @staticmethod
    def _round_knn_value_for_column(dataframe, selected_column, value):
        """
        Round a KNN estimate according to the selected column's existing
        numeric representation.

        Integer / integer-like columns are rounded to the nearest whole
        number. Floating-point columns retain the maximum decimal precision
        present in their non-missing source values. ROUND_HALF_UP avoids
        Python's banker's-rounding behaviour at exact .5 boundaries.
        """
        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError):
            return value

        if not math.isfinite(numeric_value):
            return value

        if (
            not isinstance(dataframe, pd.DataFrame)
            or selected_column not in dataframe.columns
        ):
            return numeric_value

        original_series = dataframe[selected_column]
        numeric_source = pd.to_numeric(
            original_series, errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        if numeric_source.empty:
            return numeric_value

        integer_dtype = pd.api.types.is_integer_dtype(
            original_series.dtype
        )
        integer_like = bool(
            np.isclose(
                numeric_source.to_numpy(dtype=float),
                np.round(numeric_source.to_numpy(dtype=float)),
                rtol=0.0,
                atol=1e-9,
            ).all()
        )

        if integer_dtype or integer_like:
            decimal_places = 0
        else:
            decimal_places = 0
            for source_value in numeric_source.tolist():
                try:
                    decimal_value = Decimal(str(source_value)).normalize()
                    decimal_places = max(
                        decimal_places,
                        max(0, -decimal_value.as_tuple().exponent),
                    )
                except Exception:
                    continue

        quantizer = Decimal("1").scaleb(-decimal_places)
        rounded = Decimal(str(numeric_value)).quantize(
            quantizer,
            rounding=ROUND_HALF_UP,
        )
        return int(rounded) if decimal_places == 0 else float(rounded)

    @staticmethod
    def _statistical_knn_candidates(dataframe, selected_column, affected_rows):
        """Build row-specific KNN estimates and select K by held-out MAE.

        Numerical and low-cardinality categorical supporting columns are
        discovered automatically. Identifier-like, constant, highly sparse,
        datetime, and target columns are excluded. Every detected anomaly is
        masked from training targets to prevent leakage. K is selected
        automatically using deterministic holdout validation; inverse-distance
        weighting produces each final estimate.
        """
        unavailable = {
            "available": False, "selected_k": None, "validation_mae": None,
            "feature_columns": [], "row_values": {}, "unavailable_rows": [],
            "message": "KNN requires enough valid non-anomalous rows and at least one usable numeric supporting column.",
        }
        if not isinstance(dataframe, pd.DataFrame) or selected_column not in dataframe.columns or not affected_rows:
            return unavailable

        values = pd.to_numeric(dataframe[selected_column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        index_lookup = {str(index): index for index in dataframe.index}
        row_id_column = "row_id" if "row_id" in dataframe.columns else None
        resolved = {}
        for requested in affected_rows:
            key = str(requested)
            actual = index_lookup.get(key)
            if actual is None and row_id_column:
                matches = dataframe.index[dataframe[row_id_column].astype(str).str.strip() == key.strip()]
                if len(matches):
                    actual = matches[0]
            if actual is None:
                try:
                    position = int(requested)
                    if 0 <= position < len(dataframe):
                        actual = dataframe.index[position]
                except (TypeError, ValueError, OverflowError):
                    pass
            if actual is not None:
                resolved[key] = actual
        if len(resolved) != len({str(value) for value in affected_rows}):
            unavailable["message"] = "Some detected anomaly rows could not be resolved to the active dataset."
            unavailable["unavailable_rows"] = [str(v) for v in affected_rows if str(v) not in resolved]
            return unavailable

        affected_indices = list(dict.fromkeys(resolved.values()))
        clean_mask = values.notna()
        clean_mask.loc[affected_indices] = False
        clean_indices = list(dataframe.index[clean_mask])
        if len(clean_indices) < 8:
            unavailable["message"] = "At least eight valid non-anomalous rows are required to validate and generate KNN estimates."
            unavailable["unavailable_rows"] = [str(v) for v in affected_rows]
            return unavailable

        # Discover supporting features automatically. The selected target and
        # identifier-like columns are never used as predictors. Both numerical
        # and low-cardinality categorical clinical features are supported.
        id_pattern = re.compile(
            r"(^id$|(^|_)(id|index|row|record|code|number|key)(_|$)|^(patient|subject|person|encounter|admission|visit)(id|key|number|no)?$)",
            re.I,
        )
        numeric_features = {}
        categorical_features = {}
        minimum_feature_values = max(8, int(0.5 * len(dataframe)))

        for column in dataframe.columns:
            if column == selected_column or column == row_id_column:
                continue

            name = str(column).strip().lower()
            if name in {"id", "index", "unnamed: 0"} or id_pattern.search(name):
                continue
            if pd.api.types.is_datetime64_any_dtype(dataframe[column].dtype):
                continue

            series = dataframe[column]
            if pd.api.types.is_bool_dtype(series.dtype):
                candidate = series.astype("string")
            else:
                numeric = pd.to_numeric(series, errors="coerce").replace(
                    [np.inf, -np.inf], np.nan
                )
                # A column is numerical when it has meaningful numeric coverage.
                if numeric.notna().sum() >= minimum_feature_values:
                    if numeric.nunique(dropna=True) >= 2:
                        numeric_features[str(column)] = numeric
                    continue
                candidate = series.astype("string").str.strip()

            candidate = candidate.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
            non_missing = candidate.dropna()
            unique_count = non_missing.nunique()
            # High-cardinality text is usually an identifier/free-text field.
            max_categories = min(50, max(10, int(0.2 * len(dataframe))))
            if (
                len(non_missing) >= minimum_feature_values
                and 2 <= unique_count <= max_categories
                and unique_count / max(len(non_missing), 1) <= 0.5
            ):
                categorical_features[str(column)] = candidate

        feature_columns = list(numeric_features) + list(categorical_features)
        if not feature_columns:
            unavailable["message"] = (
                "No suitable supporting features were found. KNN needs other "
                "patient attributes (for example age, blood pressure, temperature, "
                "or a low-cardinality clinical category). The selected target "
                "column and patient identifiers cannot safely act as predictors."
            )
            unavailable["unavailable_rows"] = [str(v) for v in affected_rows]
            return unavailable

        feature_parts = []
        if numeric_features:
            numeric_frame = pd.DataFrame(numeric_features, index=dataframe.index)
            numeric_medians = numeric_frame.loc[clean_indices].median().fillna(0.0)
            numeric_frame = numeric_frame.fillna(numeric_medians).fillna(0.0)
            feature_parts.append(numeric_frame.astype(float))

        if categorical_features:
            categorical_frame = pd.DataFrame(categorical_features, index=dataframe.index)
            for column in categorical_frame.columns:
                mode = categorical_frame.loc[clean_indices, column].mode(dropna=True)
                fill_value = mode.iloc[0] if not mode.empty else "__missing__"
                categorical_frame[column] = categorical_frame[column].fillna(fill_value)
            encoded = pd.get_dummies(
                categorical_frame, columns=list(categorical_frame.columns),
                dummy_na=False, dtype=float,
            )
            feature_parts.append(encoded)

        features = pd.concat(feature_parts, axis=1)
        # Robust scaling prevents large-unit clinical measurements dominating
        # Euclidean distance. Binary one-hot columns are scaled consistently.
        centers = features.loc[clean_indices].median()
        scales = (
            features.loc[clean_indices].quantile(0.75)
            - features.loc[clean_indices].quantile(0.25)
        ).replace(0, np.nan)
        fallback_scales = features.loc[clean_indices].std().replace(0, np.nan)
        scales = scales.fillna(fallback_scales).fillna(1.0)
        scaled = ((features - centers) / scales).replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0.0)

        train_values = values.loc[clean_indices].astype(float)
        candidate_ks = [k for k in (3, 5, 7, 9, 11) if k < len(clean_indices)]
        if not candidate_ks:
            unavailable["message"] = "Not enough valid rows to select a reliable neighbour count."
            unavailable["unavailable_rows"] = [str(v) for v in affected_rows]
            return unavailable

        # Deterministic held-out validation: mask up to 60 clean observations.
        validation_indices = clean_indices
        if len(validation_indices) > 60:
            positions = np.linspace(0, len(validation_indices) - 1, 60, dtype=int)
            validation_indices = [validation_indices[i] for i in positions]
        scores = {}
        for k in candidate_ks:
            errors = []
            for held_index in validation_indices:
                pool = [idx for idx in clean_indices if idx != held_index]
                if len(pool) < k:
                    continue
                distances = np.linalg.norm(
                    scaled.loc[pool].to_numpy(dtype=float) - scaled.loc[held_index].to_numpy(dtype=float), axis=1
                )
                order = np.argsort(distances, kind="stable")[:k]
                neighbour_indices = [pool[int(i)] for i in order]
                neighbour_distances = distances[order]
                neighbour_values = train_values.loc[neighbour_indices].to_numpy(dtype=float)
                zero = neighbour_distances <= 1e-12
                if zero.any():
                    estimate = float(np.mean(neighbour_values[zero]))
                else:
                    weights = 1.0 / np.maximum(neighbour_distances, 1e-12)
                    estimate = float(np.average(neighbour_values, weights=weights))
                errors.append(abs(estimate - float(train_values.loc[held_index])))
            if errors:
                scores[k] = float(np.mean(errors))
        if not scores:
            unavailable["message"] = "KNN validation could not produce a reliable score for the available data."
            unavailable["unavailable_rows"] = [str(v) for v in affected_rows]
            return unavailable
        selected_k = min(scores, key=lambda candidate: (scores[candidate], candidate))
        validation_mae = scores[selected_k]

        row_values = {}
        row_details = {}
        unavailable_rows = []
        for requested_key, actual_index in resolved.items():
            pool = clean_indices
            distances = np.linalg.norm(
                scaled.loc[pool].to_numpy(dtype=float) - scaled.loc[actual_index].to_numpy(dtype=float), axis=1
            )
            order = np.argsort(distances, kind="stable")[:selected_k]
            neighbour_indices = [pool[int(i)] for i in order]
            neighbour_distances = distances[order]
            neighbour_values = train_values.loc[neighbour_indices].to_numpy(dtype=float)
            if len(neighbour_values) < selected_k or not np.isfinite(neighbour_values).all():
                unavailable_rows.append(requested_key)
                continue
            zero = neighbour_distances <= 1e-12
            if zero.any():
                estimate = float(np.mean(neighbour_values[zero]))
            else:
                weights = 1.0 / np.maximum(neighbour_distances, 1e-12)
                estimate = float(np.average(neighbour_values, weights=weights))
            if not math.isfinite(estimate):
                unavailable_rows.append(requested_key)
                continue
            row_values[requested_key] = (
                RepairService._round_knn_value_for_column(
                    dataframe, selected_column, estimate
                )
            )
            row_details[requested_key] = {
                "neighbour_rows": [RepairService._json_safe(v) for v in neighbour_indices],
                "neighbour_values": [float(v) for v in neighbour_values],
                "distances": [float(v) for v in neighbour_distances],
            }

        all_rows_available = not unavailable_rows and set(row_values) == set(resolved)
        return RepairService._json_safe({
            "available": all_rows_available,
            "selected_k": int(selected_k),
            "validation_mae": float(validation_mae),
            "validation_scores": {str(k): float(v) for k, v in scores.items()},
            "feature_columns": feature_columns,
            "row_values": row_values,
            "row_details": row_details,
            "unavailable_rows": unavailable_rows,
            "message": (None if all_rows_available else "KNN could not estimate every affected row; no partial repair will be applied."),
            "weighting": "inverse_distance",
            "validation_method": "deterministic_holdout_mae",
        })

    @staticmethod
    def _generate_statistical_proposal():
        """Generate an isolated IQR proposal for Human-in-the-Loop review."""
        if app_state.dataset is None:
            raise HTTPException(status_code=400, detail="Please upload a dataset first.")

        RepairService._ensure_assessment()

        original_dataset = app_state.dataset
        selected_column = getattr(
            app_state.assessment,
            "column_name",
            None,
        ) or getattr(app_state, "selected_column", None)

        if selected_column is None:
            raise HTTPException(status_code=400, detail="Please select a column first.")

        try:
            isolated_dataset = deepcopy(original_dataset)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Unable to create an isolated statistical repair proposal: {exc}",
            ) from exc

        before_dataframe = isolated_dataset.current_data.copy(deep=True)

        try:
            app_state.dataset = isolated_dataset
            result = RepairDispatcher.repair(
                dataset=isolated_dataset,
                assessment=app_state.assessment,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Statistical anomaly analysis failed: {exc}",
            ) from exc
        finally:
            app_state.dataset = original_dataset

        proposed_dataframe = getattr(result, "repaired_dataframe", None)
        if proposed_dataframe is None:
            proposed_dataframe = isolated_dataset.current_data

        metadata = dict(getattr(result, "metadata", {}) or {})
        affected_rows = list(metadata.get("affected_rows") or metadata.get("error_rows") or [])

        if not affected_rows:
            return {
                "success": True,
                "status": "no_anomalies",
                "selected_column": selected_column,
                "column_name": selected_column,
                "detected_taxonomy": "Statistical Anomalies",
                "repair_method": "Statistical Repair",
                "execution_mode": RepairService._execution_mode(),
                "repaired_count": 0,
                "total_affected_rows": 0,
                "proposal_pending": False,
                "approval_required": False,
                "metadata": RepairService._json_safe(metadata),
                "message": "No statistical anomalies were found for the selected column.",
            }

        mean_value = metadata.get("mean_replacement_value")
        median_value = metadata.get("median_replacement_value")

        # Older IQR engines may not expose both candidates. Calculate them here
        # from the proposed metadata when necessary, without changing the live data.
        if mean_value is None or median_value is None:
            numeric = pd.to_numeric(before_dataframe[selected_column], errors="coerce")
            finite = numeric.replace([np.inf, -np.inf], np.nan).dropna()
            if len(finite) >= 5:
                q1 = finite.quantile(0.25)
                q3 = finite.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                non_anomalous = finite[(finite >= lower) & (finite <= upper)]
                if len(non_anomalous) == 0:
                    non_anomalous = finite
                mean_value = round(float(non_anomalous.mean()))
                median_value = float(non_anomalous.median())

        knn_candidates = RepairService._statistical_knn_candidates(
            before_dataframe, selected_column, affected_rows
        )

        preview = RepairService._statistical_row_preview(
            before_dataframe,
            proposed_dataframe,
            selected_column,
            affected_rows,
            median_value,
            row_value_overrides=(knn_candidates.get("row_values", {}) if knn_candidates.get("available") else None),
        )

        proposal_id = dt.datetime.now(dt.timezone.utc).strftime(
            "statistical_proposal_%Y%m%d%H%M%S%f"
        )

        metadata.update({
            "selected_taxonomy": "Statistical Anomalies",
            "taxonomy": "Statistical Anomalies",
            "repair_method": "Statistical Repair",
            "repair_strategy": None,
            "mean_replacement_value": RepairService._json_safe(mean_value),
            "median_replacement_value": RepairService._json_safe(median_value),
            "replacement_candidates": {
                "mean": RepairService._json_safe(mean_value),
                "median": RepairService._json_safe(median_value),
            },
            "affected_rows": RepairService._json_safe(affected_rows),
            "affected_rows_preview": preview,
            "knn_candidates": RepairService._json_safe(knn_candidates),
            "proposal_pending": True,
            "approval_required": True,
        })

        proposal = {
            "proposal_id": proposal_id,
            "selected_column": selected_column,
            "affected_rows": RepairService._json_safe(affected_rows),
            "mean_replacement_value": RepairService._json_safe(mean_value),
            "median_replacement_value": RepairService._json_safe(median_value),
            "knn_candidates": RepairService._json_safe(knn_candidates),
            "metadata": RepairService._json_safe(metadata),
        }
        RepairService._set_statistical_pending_proposal(proposal)

        group = {
            "group_id": "statistical_anomaly_group",
            "llm_value": RepairService._json_safe(median_value),
            "row_indices": RepairService._json_safe(affected_rows),
            "rows": preview,
            "confidence": 90.0,
            "proposal_status": "pending",
        }

        return {
            "success": True,
            "status": "pending_statistical_review",
            "selected_column": selected_column,
            "column_name": selected_column,
            "detected_taxonomy": "Statistical Anomalies",
            "taxonomy": "Statistical Anomalies",
            "repair_method": "Statistical Repair",
            "recommended_method": "Statistical Repair",
            "execution_mode": RepairService._execution_mode(),
            "confidence": 90.0,
            "before_value": preview[0].get("original_value") if preview else None,
            "after_value": None,
            "proposed_value": RepairService._json_safe(median_value),
            "repaired_count": 0,
            "repaired_rows": 0,
            "total_affected_rows": len(affected_rows),
            "affected_rows_preview": preview,
            "repair_groups": [group],
            "repair_strategy": None,
            "knn_candidates": RepairService._json_safe(knn_candidates),
            "proposal_id": proposal_id,
            "proposal_pending": True,
            "approval_required": True,
            "human_in_loop": True,
            "metadata": RepairService._json_safe(metadata),
            "message": (
                "Statistical anomaly proposal generated. Select Mean, Median, Custom, "
                "or KNN-based replacement. K is selected automatically using validation."
            ),
        }

    @staticmethod
    def _medical_proposal_attempts():
        """
        Return the number of LLM proposal attempts already generated.

        medical_llm_attempt remains the canonical counter for the UI/audit
        trail and is therefore updated together with this value.
        """
        metadata = RepairService._assessment_metadata()

        try:
            attempts = int(
                metadata.get(
                    "medical_llm_attempts_used",
                    RepairService._medical_attempt(),
                )
                or 0
            )
        except (TypeError, ValueError):
            attempts = RepairService._medical_attempt()

        return max(0, min(
            attempts,
            RepairService.MAX_MEDICAL_LLM_ATTEMPTS,
        ))

    @staticmethod
    def _set_medical_proposal_attempts(attempts):
        """Persist the number of generated medical LLM proposals."""
        attempts = max(
            0,
            min(
                int(attempts),
                RepairService.MAX_MEDICAL_LLM_ATTEMPTS,
            ),
        )

        RepairService._set_medical_attempt(attempts)

        assessment = getattr(
            app_state,
            "assessment",
            None,
        )

        if assessment is None:
            return

        if not hasattr(
            assessment,
            "metadata",
        ) or not isinstance(
            assessment.metadata,
            dict,
        ):
            assessment.metadata = {}

        assessment.metadata[
            "medical_llm_attempts_used"
        ] = attempts

    @staticmethod
    def _medical_retry_history():
        """Return the medical LLM attempt history."""
        metadata = RepairService._assessment_metadata()
        history = metadata.get(
            "medical_llm_attempt_history",
            [],
        )

        if not isinstance(history, list):
            history = []

        return history

    @staticmethod
    def _store_medical_retry_history_entry(entry):
        """Append one JSON-safe medical LLM attempt record."""
        assessment = getattr(
            app_state,
            "assessment",
            None,
        )

        if assessment is None:
            return

        if not hasattr(
            assessment,
            "metadata",
        ) or not isinstance(
            assessment.metadata,
            dict,
        ):
            assessment.metadata = {}

        history = RepairService._medical_retry_history()
        history.append(
            RepairService._json_safe(entry)
        )

        assessment.metadata[
            "medical_llm_attempt_history"
        ] = history

    @staticmethod
    def _prepare_medical_llm_context(
        additional_information=None,
        retry_reason=None,
    ):
        """
        Store reviewer feedback for the next LLM attempt.

        The actual context construction remains the responsibility of the
        Layer-5 LLM repair engine. This service only preserves the user's
        feedback so that the engine can consume it through assessment metadata.
        """
        assessment = getattr(
            app_state,
            "assessment",
            None,
        )

        if assessment is None:
            return

        if not hasattr(
            assessment,
            "metadata",
        ) or not isinstance(
            assessment.metadata,
            dict,
        ):
            assessment.metadata = {}

        if additional_information is not None:
            assessment.metadata[
                "additional_information"
            ] = RepairService._json_safe(
                str(additional_information).strip()
            )

        if retry_reason is not None:
            assessment.metadata[
                "medical_llm_retry_reason"
            ] = RepairService._json_safe(
                str(retry_reason).strip()
            )

    @staticmethod
    def _generate_medical_llm_proposal():
        """
        Execute the Layer-5 LLM repair engine against an isolated dataset copy.

        This is the critical safety boundary:
        - the LLM engine runs normally;
        - its proposed dataframe/result are captured;
        - app_state.dataset.current_data is NOT changed;
        - the proposal is stored until the user approves it.

        This also means the same LLM engine is used by the Hybrid layer as by
        the other repair strategies instead of returning only the assessment.
        """
        if app_state.dataset is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload a dataset first.",
            )

        RepairService._ensure_assessment()

        original_dataset = app_state.dataset

        try:
            isolated_dataset = deepcopy(
                original_dataset
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Unable to create an isolated dataset copy "
                    f"for medical LLM review: {exc}"
                ),
            )

        before_dataframe = None

        if getattr(
            isolated_dataset,
            "current_data",
            None,
        ) is not None:
            before_dataframe = (
                isolated_dataset.current_data.copy(
                    deep=True
                )
            )

        try:
            # Temporarily route the dispatcher through the isolated dataset.
            # The original live dataset remains untouched.
            app_state.dataset = isolated_dataset

            # Implausible Values in Human-in-the-Loop mode must produce a
            # concrete proposal for every detected target row. The existing
            # LLM repair workflow is retained; this instruction only tightens
            # the proposal-generation requirement so a subset of detected rows
            # is not silently returned as "no safe replacement".
            active_taxonomy = RepairService._enum_value(
                getattr(app_state.assessment, "detected_taxonomy", None)
            )
            active_execution_mode = RepairService._execution_mode()
            if (
                active_taxonomy == "Implausible Values"
                and active_execution_mode == RepairService.HUMAN_MODE
            ):
                RepairService._prepare_medical_llm_context(
                    additional_information=(
                        "For Human-in-the-Loop Implausible Values repair, provide a"
                        " concrete replacement value for EVERY detected affected row."
                        " Do not omit a detected row, return null, leave the value"
                        " unchanged, or report that no safe replacement is available."
                        " Use the available clinical context and evidence to make"
                        " the most plausible replacement for each affected row."
                    )
                )

            start_time = perf_counter()

            result = RepairDispatcher.repair(
                dataset=isolated_dataset,
                assessment=app_state.assessment,
            )

            execution_time = (
                perf_counter() - start_time
            )

        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Medical LLM repair failed while generating "
                    f"a suggestion: {exc}"
                ),
            )
        finally:
            app_state.dataset = original_dataset

        repaired_dataframe = getattr(
            result,
            "repaired_dataframe",
            None,
        )

        if repaired_dataframe is None:
            repaired_dataframe = getattr(
                isolated_dataset,
                "repaired_data",
                None,
            )

        if repaired_dataframe is None:
            repaired_dataframe = getattr(
                isolated_dataset,
                "current_data",
                None,
            )

        if repaired_dataframe is None:
            raise HTTPException(
                status_code=500,
                detail=(
                    "The medical LLM repair engine did not return "
                    "a proposed dataframe."
                ),
            )

        repaired_dataframe = repaired_dataframe.copy(
            deep=True
        )

        # Preserve any Unit Inconsistency values that were already modified
        # by a human earlier in the same review session. A refreshed proposal
        # must never resurrect the old LLM value for those rows.
        repaired_dataframe = RepairService._apply_unit_human_overrides(
            repaired_dataframe
        )

        selected_column = getattr(
            app_state.assessment,
            "column_name",
            None,
        )

        if selected_column is None:
            selected_column = getattr(
                app_state,
                "selected_column",
                None,
            )

        result_metadata_for_summary = getattr(result, "metadata", {}) or {}

        # Unit Inconsistency is a two-column repair. Resolve the selected
        # unit column from the result first, then fall back to the active
        # assessment/session so unit-only changes (for example
        # insp/min -> breaths/min) are counted correctly.
        summary_unit_column = result_metadata_for_summary.get("unit_column")
        taxonomy_for_summary = RepairService._enum_value(
            getattr(
                getattr(app_state, "assessment", None),
                "detected_taxonomy",
                None,
            )
        )
        if taxonomy_for_summary == "Unit Inconsistencies" and not summary_unit_column:
            assessment_metadata_for_unit = RepairService._assessment_metadata()
            summary_unit_column = (
                assessment_metadata_for_unit.get("unit_column")
                or getattr(app_state, "unit_column", None)
            )

        change_summary = RepairService._derive_change_summary(
            before_dataframe=before_dataframe,
            after_dataframe=repaired_dataframe,
            selected_column=selected_column,
            result=result,
            unit_column=summary_unit_column,
        )

        repair_details = (
            getattr(result, "metadata", {}) or {}
        ).get("repair_details", [])

        affected_rows_preview = RepairService._affected_rows_preview(
            before_dataframe=before_dataframe,
            after_dataframe=repaired_dataframe,
            selected_column=selected_column,
            limit=None,
            repair_details=repair_details,
            unit_column=summary_unit_column,
        )

        repair_failed_rows_preview = RepairService._medical_repair_failed_rows_preview(
            before_dataframe=before_dataframe,
            after_dataframe=repaired_dataframe,
            selected_column=selected_column,
            repair_details=repair_details,
            unit_column=summary_unit_column,
        )

        metadata = dict(
            getattr(
                result,
                "metadata",
                None,
            )
            or {}
        )

        if taxonomy_for_summary == "Unit Inconsistencies" and summary_unit_column:
            metadata["unit_column"] = summary_unit_column
            metadata["unit_conversion_rounding"] = {
                "ordinary_values_decimal_places": 2,
                "small_nonzero_values_significant_figures": 3,
                "conversion_engine": "deterministic_python",
                "llm_calculates_conversion": False,
            }

        # Preserve all LLM/assessment evidence and explanations.
        assessment_metadata = (
            RepairService._assessment_metadata()
        )

        for key in (
            "evidence",
            "supporting_evidence",
            "warnings",
            "warning",
            "repair_explanation",
            "llm_explanation",
            "updated_prompt",
            "additional_information",
            "medical_llm_retry_reason",
            "error_rows",
            "affected_rows",
            "affected_row_indices",
            "grouping_column",
            "selected_grouping_column",
            "grouping_is_context_only",
            "comparison_groups",
            "expression_rows",
            "expression_values",
            "unit_conversion_rows",
        ):
            if key in assessment_metadata:
                metadata[key] = RepairService._json_safe(
                    assessment_metadata[key]
                )

        metadata = RepairService._json_safe(
            metadata
        )

        metadata["affected_rows_preview"] = affected_rows_preview
        metadata["repair_failed_rows_preview"] = repair_failed_rows_preview
        metadata["repair_failed_rows"] = [
            row.get("row_index")
            for row in repair_failed_rows_preview
            if isinstance(row, dict) and row.get("row_index") is not None
        ]
        metadata["repair_failed_rows_count"] = len(
            metadata["repair_failed_rows"]
        )

        # Unit normalization scans the complete attribute group but only
        # proposes changes for safely convertible non-canonical rows. Keep
        # these counts separate so the UI does not confuse scanned rows or
        # repair_failed rows with actual repair proposals.
        assessment = getattr(
            app_state,
            "assessment",
            None,
        )

        if (
            getattr(assessment, "detected_taxonomy", None) is not None
            and RepairService._enum_value(
                getattr(assessment, "detected_taxonomy", None)
            ) == "Unit Inconsistencies"
        ):
            metadata["scanned_rows"] = int(metadata.get("scanned_rows", 0) or 0)
            metadata["unit_inconsistent_rows"] = int(metadata.get("unit_inconsistent_rows", 0) or 0)
            metadata["convertible_rows"] = int(metadata.get("convertible_rows", change_summary["repaired_count"]) or 0)
            metadata["repair_failed_rows_count"] = len(metadata.get("repair_failed_rows", []) or [])

        metadata["total_affected_rows"] = (
            change_summary["repaired_count"]
            + len(repair_failed_rows_preview)
        )

        confidence = float(
            getattr(
                result,
                "confidence",
                0.0,
            )
            or 0.0
        )

        if confidence <= 1:
            confidence_percentage = confidence * 100
        else:
            confidence_percentage = confidence

        confidence_percentage = round(
            confidence_percentage,
            2,
        )

        proposal = {
            "proposal_id": dt.datetime.now(dt.timezone.utc).strftime("proposal_%Y%m%d%H%M%S%f"),
            "result": result,
            "repaired_dataframe": repaired_dataframe,
            "before_dataframe": before_dataframe,
            "selected_column": selected_column,
            "before_value": change_summary[
                "before_value"
            ],
            "after_value": change_summary[
                "after_value"
            ],
            "repaired_count": change_summary[
                "repaired_count"
            ],
            "affected_rows_preview": affected_rows_preview,
            "total_affected_rows": (
                change_summary["repaired_count"]
                + len(repair_failed_rows_preview)
            ),
            "repair_failed_rows_preview": repair_failed_rows_preview,
            "repair_failed_rows": [
                row.get("row_index")
                for row in repair_failed_rows_preview
                if isinstance(row, dict) and row.get("row_index") is not None
            ],
            "confidence": confidence_percentage,
            "reasoning": RepairService._json_safe(
                getattr(
                    result,
                    "reasoning",
                    None,
                )
            ),
            "recommendation": RepairService._json_safe(
                getattr(
                    result,
                    "recommendation",
                    None,
                )
            ),
            "metadata": metadata,
            "execution_time_seconds": round(
                execution_time,
                4,
            ),
            "generated_at": dt.datetime.now(
                dt.timezone.utc
            ).isoformat(
                timespec="seconds"
            ),
        }

        return proposal

    @staticmethod
    def _build_medical_repair_groups(affected_rows_preview):
        """Group row-level LLM proposals by their proposed value."""
        groups = {}

        for row in affected_rows_preview or []:
            if not isinstance(row, dict):
                continue

            value = row.get("repaired_value")
            try:
                key = "json:" + __import__("json").dumps(
                    RepairService._json_safe(value),
                    sort_keys=True,
                    default=str,
                )
            except Exception:
                key = "str:" + str(value)

            if key not in groups:
                groups[key] = {
                    "group_id": f"repair_group_{len(groups) + 1}",
                    "llm_value": RepairService._json_safe(value),
                    "row_indices": [],
                    "rows": [],
                    "confidence": None,
                }

            group = groups[key]
            group["row_indices"].append(
                RepairService._json_safe(row.get("row_index"))
            )
            group["rows"].append(row)

            group.setdefault("supporting_rows", [])
            for supporting_row in row.get("supporting_rows") or []:
                if supporting_row not in group["supporting_rows"]:
                    group["supporting_rows"].append(supporting_row)

            if group["confidence"] is None and row.get("confidence") is not None:
                group["confidence"] = RepairService._json_safe(row.get("confidence"))

        return RepairService._json_safe(list(groups.values()))

    @staticmethod
    def _medical_proposal_payload(
        proposal,
        status="pending_medical_llm_review",
        message=None,
    ):
        """Build the frontend payload for an LLM proposal."""
        assessment = getattr(
            app_state,
            "assessment",
            None,
        )

        metadata = dict(
            proposal.get(
                "metadata",
                {},
            )
            or {}
        )

        attempts = RepairService._medical_proposal_attempts()

        confidence = proposal.get(
            "confidence",
            0.0,
        )

        if confidence <= 1:
            confidence *= 100

        # Expose the exact proposal and supporting evidence without exposing
        # Python objects/dataframes to the API response.
        payload = {
            "success": True,
            "status": status,
            "selected_column": proposal.get(
                "selected_column"
            ),
            "column_name": proposal.get(
                "selected_column"
            ),
            "detected_taxonomy": RepairService._enum_value(
                getattr(
                    assessment,
                    "detected_taxonomy",
                    None,
                )
            ),
            "repair_method": "LLM-Based Repair",
            "recommended_method": RepairService._enum_value(
                getattr(
                    assessment,
                    "recommended_method",
                    None,
                )
            ),
            "execution_mode": RepairService._execution_mode(),
            "confidence": round(
                float(confidence or 0.0),
                2,
            ),
            "before_value": RepairService._json_safe(
                proposal.get(
                    "before_value"
                )
            ),
            "after_value": RepairService._json_safe(
                proposal.get(
                    "after_value"
                )
            ),
            "proposed_value": RepairService._json_safe(
                proposal.get(
                    "after_value"
                )
            ),
            "repaired_count": int(
                proposal.get(
                    "repaired_count",
                    0,
                )
                or 0
            ),
            "total_affected_rows": int(
                proposal.get(
                    "total_affected_rows",
                    proposal.get("repaired_count", 0),
                )
                or 0
            ),
            "repaired_rows": 0,
            "repair_failed_rows": int(
                len(
                    proposal.get(
                        "repair_failed_rows_preview",
                        metadata.get("repair_failed_rows", []) or [],
                    )
                    or []
                )
            ),
            "repair_failed_rows_preview": RepairService._json_safe(
                proposal.get("repair_failed_rows_preview", [])
            ),
            "scanned_rows": int(metadata.get("scanned_rows", 0) or 0),
            "unit_inconsistent_rows": int(metadata.get("unit_inconsistent_rows", 0) or 0),
            "convertible_rows": int(metadata.get("convertible_rows", proposal.get("repaired_count", 0)) or 0),
            "repair_failed_rows_count": int(metadata.get("repair_failed_rows_count", len(metadata.get("repair_failed_rows", []) or [])) or 0),
            "unit_normalization": RepairService._json_safe(metadata.get("llm_unit_decision", metadata.get("unit_normalization", {}))),
            "repair_strategy": metadata.get("repair_strategy"),
            "affected_rows_preview": RepairService._json_safe(
                proposal.get(
                    "affected_rows_preview",
                    metadata.get("affected_rows_preview", []),
                )
            ),
            "proposal_id": proposal.get("proposal_id"),
            "repair_groups": RepairService._build_medical_repair_groups(
                proposal.get(
                    "affected_rows_preview",
                    metadata.get("affected_rows_preview", []),
                )
            ),
            "reasoning": proposal.get(
                "reasoning"
            ),
            "recommendation": proposal.get(
                "recommendation"
            ),
            "evidence": RepairService._json_safe(
                metadata.get(
                    "evidence",
                    metadata.get(
                        "supporting_evidence",
                        [],
                    ),
                )
            ),
            "why_this_value": RepairService._json_safe(
                (proposal.get("affected_rows_preview", []) or [{}])[0].get("why_this_value", [])
                if proposal.get("affected_rows_preview") else []
            ),
            "warnings": RepairService._json_safe(
                metadata.get(
                    "warnings",
                    metadata.get(
                        "warning",
                        [],
                    ),
                )
            ),
            "repair_explanation": RepairService._json_safe(
                metadata.get(
                    "repair_explanation",
                    metadata.get(
                        "llm_explanation",
                        proposal.get(
                            "reasoning"
                        ),
                    ),
                )
            ),
            "metadata": metadata,
            "attempt": attempts,
            "max_attempts": RepairService.MAX_MEDICAL_LLM_ATTEMPTS,
            "remaining_attempts": max(
                0,
                RepairService.MAX_MEDICAL_LLM_ATTEMPTS
                - attempts,
            ),
            "approval_required": True,
            "retry_available": (
                attempts
                < RepairService.MAX_MEDICAL_LLM_ATTEMPTS
            ),
            "human_in_loop_available": (
                attempts
                >= RepairService.MAX_MEDICAL_LLM_ATTEMPTS
            ),
            "proposal_pending": True,
            "message": message
            or (
                "LLM suggestion generated. Review the "
                "proposed value and supporting evidence."
            ),
        }

        return RepairService._json_safe(
            payload
        )

    @staticmethod
    def _apply_medical_proposal(
        selected_row_indices=None,
        replacement_value=None,
        approved_by="User",
        retain_pending=False,
        literal_replacement=False,
    ):
        """
        Apply the cached LLM proposal after explicit user approval.

        No second LLM call is made. The exact dataframe that was shown to the
        user is committed to the live dataset.
        """
        proposal = RepairService._medical_pending_proposal()

        if proposal is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No pending medical LLM suggestion is "
                    "available. Generate a suggestion first."
                ),
            )

        if app_state.dataset is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload a dataset first.",
            )

        repaired_dataframe = proposal.get(
            "repaired_dataframe"
        )

        if repaired_dataframe is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "The pending medical LLM suggestion "
                    "does not contain a repaired dataframe."
                ),
            )

        selected_column = proposal.get(
            "selected_column"
        )

        if selected_column is None:
            selected_column = getattr(
                app_state,
                "selected_column",
                None,
            )

        current_dataframe = getattr(
            app_state.dataset,
            "current_data",
            None,
        )

        if current_dataframe is None:
            raise HTTPException(
                status_code=400,
                detail="The current dataset is empty.",
            )

        # Work from the live dataset and apply only the rows selected by the
        # reviewer.  If row indices are omitted, preserve the legacy behavior
        # and apply the complete pending proposal.
        committed_dataframe = current_dataframe.copy(deep=True)

        if selected_row_indices is None:
            selected_row_indices = list(repaired_dataframe.index)

        selected_row_indices = list(selected_row_indices)

        # Unit-Inconsistency proposals may expose a visible row_id while
        # pandas internally uses a zero-based dataframe index. Resolve that
        # visible identifier first for Unit Inconsistency only. All other
        # taxonomies retain the existing dataframe-index semantics.
        prefer_row_id = RepairService._is_unit_inconsistency_repair()

        matched_indices = []
        for requested in selected_row_indices:
            matched = RepairService._resolve_review_dataframe_index(
                repaired_dataframe,
                requested,
                prefer_row_id=prefer_row_id,
            )
            if matched is None:
                matched = RepairService._resolve_review_dataframe_index(
                    committed_dataframe,
                    requested,
                    prefer_row_id=prefer_row_id,
                )
            if matched is not None and matched not in matched_indices:
                matched_indices.append(matched)

        if not matched_indices:
            raise HTTPException(
                status_code=400,
                detail="No valid affected rows were selected for this repair action.",
            )

        if selected_column not in committed_dataframe.columns:
            raise HTTPException(
                status_code=400,
                detail=(
                    "The proposed repair no longer matches "
                    f"the selected column '{selected_column}'."
                ),
            )

        taxonomy_value = RepairService._enum_value(
            getattr(app_state.assessment, "detected_taxonomy", None)
        )

        unit_metadata = proposal.get("metadata", {}) or {}
        unit_column = unit_metadata.get("unit_column")
        is_unit_normalization = (
            taxonomy_value == "Unit Inconsistencies"
            and isinstance(unit_column, str)
            and unit_column in repaired_dataframe.columns
            and unit_column in committed_dataframe.columns
        )

        # Unit normalization can turn a string-loaded measurement column
        # (pandas StringDtype) into numeric values such as 70000. Convert only
        # the two columns involved in this unit repair to object storage before
        # assigning the deterministic proposal. This avoids pandas rejecting
        # a valid numeric conversion because the original CSV column was read
        # as strings, while leaving the original live dataset untouched until
        # this explicit approval step.
        if is_unit_normalization or literal_replacement:
            committed_dataframe[selected_column] = committed_dataframe[
                selected_column
            ].astype(object)
        if is_unit_normalization:
            committed_dataframe[unit_column] = committed_dataframe[
                unit_column
            ].astype(object)

        for row_index in matched_indices:
            if replacement_value is not None:
                value_to_apply = replacement_value
                if literal_replacement:
                    # Keep NaN is a deliberate user decision to store the
                    # visible literal "NaN" in the selected column, not a
                    # pandas missing value. Do not coerce it to float NaN.
                    value_to_apply = str(replacement_value)
                elif is_unit_normalization:
                    value_to_apply = RepairService._coerce_unit_human_value(
                        value_to_apply,
                        committed_dataframe,
                        row_index,
                        selected_column,
                    )
                else:
                    # The shared Modify input is text-based, so numeric
                    # columns (e.g. heart_rate int64) receive a string such
                    # as "81" from the frontend. Convert only the value's
                    # dtype before pandas assignment. No repair logic or
                    # decision semantics are changed.
                    value_to_apply = RepairService._coerce_human_value_to_column_dtype(
                        value_to_apply,
                        committed_dataframe,
                        row_index,
                        selected_column,
                    )
            else:
                value_to_apply = repaired_dataframe.loc[row_index, selected_column]

            committed_dataframe.loc[row_index, selected_column] = value_to_apply

            # Unit normalization is a two-column repair: the numerical value
            # and its unit label must be committed together. Only the reviewed
            # row is changed; canonical rows remain untouched.
            if is_unit_normalization:
                committed_dataframe.loc[row_index, unit_column] = repaired_dataframe.loc[row_index, unit_column]

        # Record manual Unit Inconsistency decisions immediately after the
        # dataframe has been committed. This makes the human value
        # authoritative for all later workflow layers and exports.
        if is_unit_normalization and replacement_value is not None:
            RepairService._record_unit_human_override(
                matched_indices,
                replacement_value,
                committed_dataframe,
                selected_column,
                unit_column,
            )

        start_time = perf_counter()
        execution_timestamp = dt.datetime.now(
            dt.timezone.utc
        )

        result = proposal.get(
            "result"
        )

        before_dataframe = current_dataframe.copy(
            deep=True
        )

        change_summary = RepairService._derive_change_summary(
            before_dataframe=before_dataframe,
            after_dataframe=committed_dataframe,
            selected_column=selected_column,
            result=result,
            unit_column=unit_column if is_unit_normalization else None,
        )

        # A proposal that produces no actual value change is repair_failed.
        # Do not commit a no-op dataframe, do not count it as repaired, and
        # do not report a successful repair.
        if change_summary["repaired_count"] <= 0:
            repair_failed_preview = proposal.get(
                "repair_failed_rows_preview",
                [],
            ) or []

            if result is not None:
                result.success = False
                result.repaired_count = 0
                result.message = (
                    "The selected LLM suggestion did not provide a safe "
                    "replacement value. The dataset was not modified."
                )
                result.metadata = RepairService._json_safe(
                    {
                        **dict(proposal.get("metadata", {}) or {}),
                        "approval_status": "repair_failed",
                        "repair_status": "repair_failed",
                        "rows_repaired": 0,
                        "affected_rows_count": 0,
                        "repair_failed_rows_count": len(repair_failed_preview),
                        "repair_failed_rows_preview": repair_failed_preview,
                        "execution_mode": RepairService._execution_mode(),
                    }
                )
                app_state.repair_result = result

                operation = RepairService._store_repair_operation(
                    result=result,
                    execution_timestamp=execution_timestamp,
                    execution_time=0.0,
                )
                AuditService.log_repair(result)
            else:
                operation = None

            return {
                "success": False,
                "status": "repair_failed",
                "message": (
                    "The selected LLM suggestion did not provide a safe "
                    "replacement value. The dataset was not modified."
                ),
                "selected_column": selected_column,
                "column_name": selected_column,
                "execution_mode": RepairService._execution_mode(),
                "confidence": proposal.get("confidence", 0.0),
                "before_value": proposal.get("before_value"),
                "after_value": proposal.get("after_value"),
                "proposed_value": proposal.get("after_value"),
                "repaired_count": 0,
                "repaired_rows": 0,
                "total_affected_rows": int(
                    proposal.get("total_affected_rows", 0) or 0
                ),
                "repair_failed_rows": len(repair_failed_preview),
                "repair_failed_rows_preview": RepairService._json_safe(
                    repair_failed_preview
                ),
                "affected_rows_preview": [],
                "repair_groups": [],
                "reasoning": proposal.get("reasoning"),
                "recommendation": proposal.get("recommendation"),
                "metadata": RepairService._json_safe(
                    getattr(result, "metadata", {}) if result is not None else {}
                ),
                "operation": operation,
                "medical_llm_review": True,
                "proposal_pending": False,
                "next_layer_ready": False,
            }

        # Commit only after all proposal checks have succeeded.
        app_state.dataset.repaired_data = (
            committed_dataframe
        )

        app_state.dataset.current_data = (
            committed_dataframe.copy(
                deep=True
            )
        )

        persistence = RepairService._persist_repaired_dataset()

        execution_time = (
            perf_counter() - start_time
        )

        metadata = dict(
            proposal.get(
                "metadata",
                {},
            )
            or {}
        )

        final_rows_preview = RepairService._affected_rows_preview(
            before_dataframe=before_dataframe,
            after_dataframe=committed_dataframe,
            selected_column=selected_column,
            unit_column=unit_column if is_unit_normalization else None,
            repair_details=(
                proposal.get("metadata", {}) or {}
            ).get("repair_details", [])
        )

        # -------------------------------------------------
        # HUMAN-IN-THE-LOOP FINAL-VALUE TRACEABILITY
        # -------------------------------------------------
        #
        # The live dataframe above is the authoritative source for the final
        # value. For HITL decisions, however, downstream layers also need to
        # know what the LLM proposed and whether the human accepted or
        # modified it. Store that information alongside the actual final
        # row-level before/after values.
        #
        # This block is deliberately limited to HITL/manual decisions.
        # Fully Automatic execution keeps its existing metadata unchanged.
        is_human_review = (
            RepairService._execution_mode()
            == RepairService.HUMAN_MODE
            and approved_by != "Automatic Execution"
        )

        if is_human_review:
            pending_rows = (
                proposal.get("affected_rows_preview", [])
                or []
            )

            # The explainability preview must describe this HITL approval,
            # not every difference between a dataset baseline and the current
            # repaired dataframe. In some workflows that dataframe already
            # contains a repair from an earlier operation; keeping the broad
            # diff here can leak an unrelated row into this operation's trace
            # (for example, showing 5 evidence rows when this approval changed 4).
            # Restrict the initial preview to the rows selected/committed by
            # this approval. The loop below then reconstructs any missing rows
            # from actual before/after values and skips no-op rows.
            selected_display_keys = set()
            for selected_index in matched_indices:
                if selected_index not in committed_dataframe.index:
                    continue
                display_index = selected_index
                if is_unit_normalization and "row_id" in committed_dataframe.columns:
                    try:
                        display_index = committed_dataframe.loc[selected_index, "row_id"]
                    except (KeyError, IndexError, TypeError):
                        display_index = selected_index
                selected_display_keys.add(str(display_index))

            final_rows_preview = [
                row
                for row in final_rows_preview
                if isinstance(row, dict)
                and row.get("row_index") is not None
                and str(row.get("row_index")) in selected_display_keys
            ]

            # Keep evidence aligned with rows actually committed by the
            # reviewer. Rebuild missing preview entries from real before/after
            # dataframe values; never synthesize a repaired value or count a
            # no-op as repaired.
            pending_by_row = {}
            for pending_row in pending_rows:
                if not isinstance(pending_row, dict):
                    continue
                pending_index = pending_row.get("row_index")
                if pending_index is not None:
                    pending_by_row[str(pending_index)] = pending_row

            previewed_row_keys = {
                str(row.get("row_index"))
                for row in final_rows_preview
                if isinstance(row, dict) and row.get("row_index") is not None
            }
            for committed_index in matched_indices:
                if (
                    committed_index not in before_dataframe.index
                    or committed_index not in committed_dataframe.index
                ):
                    continue

                before_value = before_dataframe.loc[committed_index, selected_column]
                after_value = committed_dataframe.loc[committed_index, selected_column]
                try:
                    values_equal = bool(
                        (pd.isna(before_value) and pd.isna(after_value))
                        or before_value == after_value
                    )
                except (TypeError, ValueError):
                    values_equal = False

                unit_changed = False
                if (
                    is_unit_normalization
                    and unit_column in before_dataframe.columns
                    and unit_column in committed_dataframe.columns
                ):
                    before_unit = before_dataframe.loc[committed_index, unit_column]
                    after_unit = committed_dataframe.loc[committed_index, unit_column]
                    try:
                        unit_changed = not bool(
                            (pd.isna(before_unit) and pd.isna(after_unit))
                            or before_unit == after_unit
                        )
                    except (TypeError, ValueError):
                        unit_changed = True

                if values_equal and not unit_changed:
                    continue

                display_index = committed_index
                if is_unit_normalization and "row_id" in committed_dataframe.columns:
                    try:
                        display_index = committed_dataframe.loc[committed_index, "row_id"]
                    except (KeyError, IndexError, TypeError):
                        display_index = committed_index

                row_key = str(display_index)
                if row_key in previewed_row_keys:
                    continue

                pending_row = pending_by_row.get(str(committed_index), {})
                final_rows_preview.append({
                    "row_index": RepairService._json_safe(display_index),
                    "original_value": RepairService._json_safe(before_value),
                    "repaired_value": RepairService._json_safe(after_value),
                    "original_unit_value": (
                        RepairService._json_safe(before_dataframe.loc[committed_index, unit_column])
                        if is_unit_normalization else None
                    ),
                    "repaired_unit_value": (
                        RepairService._json_safe(committed_dataframe.loc[committed_index, unit_column])
                        if is_unit_normalization else None
                    ),
                    "explanation": RepairService._json_safe(
                        pending_row.get("explanation") or pending_row.get("reasoning") or ""
                    ),
                    "why_this_value": RepairService._json_safe(pending_row.get("why_this_value", [])),
                    "evidence": RepairService._json_safe(pending_row.get("evidence", [])),
                    "supporting_rows": RepairService._json_safe(pending_row.get("supporting_rows", [])),
                    "confidence": RepairService._json_safe(pending_row.get("confidence")),
                })
                previewed_row_keys.add(row_key)

            pending_by_row = {}
            for pending_row in pending_rows:
                if not isinstance(pending_row, dict):
                    continue

                pending_index = pending_row.get("row_index")
                if pending_index is not None:
                    pending_by_row[str(pending_index)] = pending_row

            decision = (
                "Modified"
                if replacement_value is not None
                else "Accepted"
            )

            final_values_by_row = {}
            before_values_by_row = {}
            llm_values_by_row = {}

            for row in final_rows_preview:
                if not isinstance(row, dict):
                    continue

                row_index = row.get("row_index")
                if row_index is None:
                    continue

                row_key = str(row_index)
                pending_row = pending_by_row.get(row_key, {})

                llm_proposed_value = (
                    pending_row.get("repaired_value")
                    if isinstance(pending_row, dict)
                    else None
                )

                final_value = row.get("repaired_value")
                original_value = row.get("original_value")

                row["llm_proposed_value"] = (
                    RepairService._json_safe(
                        llm_proposed_value
                    )
                )
                row["human_decision"] = decision
                row["repair_source"] = "Human Reviewer"

                if replacement_value is not None:
                    row["user_modified_value"] = (
                        RepairService._json_safe(
                            replacement_value
                        )
                    )
                else:
                    row["user_modified_value"] = None

                row["final_value"] = RepairService._json_safe(
                    final_value
                )

                final_values_by_row[row_key] = (
                    RepairService._json_safe(final_value)
                )
                before_values_by_row[row_key] = (
                    RepairService._json_safe(original_value)
                )
                llm_values_by_row[row_key] = (
                    RepairService._json_safe(
                        llm_proposed_value
                    )
                )

            metadata.update(
                {
                    "human_in_loop": True,
                    "human_decision": decision,
                    "repair_source": "Human Reviewer",
                    "approved_by": approved_by,
                    "selected_row_indices": RepairService._json_safe(
                        matched_indices
                    ),
                    "user_modified_value": (
                        RepairService._json_safe(
                            replacement_value
                        )
                        if replacement_value is not None
                        else None
                    ),
                    "llm_proposed_values": llm_values_by_row,
                    "before_values_by_row": before_values_by_row,
                    "final_values_by_row": final_values_by_row,
                    "final_repair_values": [
                        {
                            "row_index": row.get("row_index"),
                            "before_value": row.get("original_value"),
                            "llm_proposed_value": row.get(
                                "llm_proposed_value"
                            ),
                            "human_decision": row.get(
                                "human_decision"
                            ),
                            "user_modified_value": row.get(
                                "user_modified_value"
                            ),
                            "final_value": row.get(
                                "final_value"
                            ),
                        }
                        for row in final_rows_preview
                        if isinstance(row, dict)
                    ],
                }
            )

        metadata.update(
            {
                "medical_llm_repair": True,
                "medical_llm_attempt": (
                    RepairService._medical_proposal_attempts()
                ),
                "medical_llm_max_attempts": (
                    RepairService.MAX_MEDICAL_LLM_ATTEMPTS
                ),
                "approval_status": (
                    "kept_nan" if literal_replacement else "approved"
                ),
                "user_decision": (
                    "keep_nan" if literal_replacement else "include_llm_suggestions"
                ),
                "literal_nan_replacement": bool(literal_replacement),
                "before_value": change_summary[
                    "before_value"
                ],
                "after_value": change_summary[
                    "after_value"
                ],
                "rows_repaired": change_summary[
                    "repaired_count"
                ],
                "affected_rows_count": change_summary[
                    "repaired_count"
                ],
                "total_affected_rows": change_summary["repaired_count"],
                "affected_rows_preview": final_rows_preview,
                "execution_time_seconds": round(
                    execution_time,
                    4,
                ),
                "timestamp": execution_timestamp.isoformat(
                    timespec="seconds"
                ),
            }
        )

        metadata = RepairService._json_safe(
            metadata
        )

        # Update the original result object so the existing audit/history
        # services continue to receive the same result structure.
        if result is not None:
            result.before_value = (
                RepairService._json_safe(
                    change_summary["before_value"]
                )
            )
            result.after_value = (
                RepairService._json_safe(
                    change_summary["after_value"]
                )
            )
            result.metadata = metadata
            result.repaired_dataframe = (
                committed_dataframe
            )
            result.repaired_count = int(
                change_summary["repaired_count"]
            )

            app_state.repair_result = result

            operation = RepairService._store_repair_operation(
                result=result,
                execution_timestamp=execution_timestamp,
                execution_time=execution_time,
            )

            AuditService.log_repair(
                result
            )
        else:
            operation = None

        # Retain unprocessed proposal groups so Accept/Modify can be used
        # independently for each LLM-value group.
        pending_preview = proposal.get("affected_rows_preview", []) or []
        # Use the proposal/frontend identifiers for pending-group removal.
        # The resolved pandas index can differ for Unit Inconsistency when a
        # visible row_id is one-based.
        selected_proposal_keys = {str(item) for item in selected_row_indices}
        remaining_preview = [
            row for row in pending_preview
            if str(row.get("row_index")) not in selected_proposal_keys
        ]

        if remaining_preview or retain_pending:
            updated_pending = dict(proposal)
            updated_pending["affected_rows_preview"] = remaining_preview

            # IMPORTANT: keep the pending dataframe cumulative. The previous
            # implementation retained the original LLM proposal dataframe,
            # which allowed a later layer/export path to resurrect values that
            # the human had already modified. Start from the live committed
            # dataframe, then add only the still-pending LLM proposals.
            cumulative_pending_dataframe = committed_dataframe.copy(deep=True)
            for pending_row in remaining_preview:
                if not isinstance(pending_row, dict):
                    continue
                requested_index = pending_row.get("row_index")
                pending_index = RepairService._resolve_review_dataframe_index(
                    cumulative_pending_dataframe,
                    requested_index,
                    prefer_row_id=prefer_row_id,
                )
                if pending_index is None:
                    continue
                if selected_column in cumulative_pending_dataframe.columns:
                    cumulative_pending_dataframe.loc[pending_index, selected_column] = (
                        repaired_dataframe.loc[pending_index, selected_column]
                    )
                if (
                    is_unit_normalization
                    and unit_column in cumulative_pending_dataframe.columns
                    and unit_column in repaired_dataframe.columns
                ):
                    cumulative_pending_dataframe.loc[pending_index, unit_column] = (
                        repaired_dataframe.loc[pending_index, unit_column]
                    )

            cumulative_pending_dataframe = RepairService._apply_unit_human_overrides(
                cumulative_pending_dataframe
            )
            updated_pending["repaired_dataframe"] = cumulative_pending_dataframe

            updated_metadata = dict(updated_pending.get("metadata", {}) or {})
            updated_metadata["affected_rows_preview"] = remaining_preview
            updated_metadata["unit_human_overrides"] = RepairService._json_safe(
                RepairService._assessment_metadata().get("unit_human_overrides", {})
            )
            updated_pending["metadata"] = updated_metadata
            updated_pending["total_affected_rows"] = len(remaining_preview)
            updated_pending["repaired_count"] = len(remaining_preview)
            RepairService._set_medical_pending_proposal(updated_pending)
        else:
            RepairService._clear_medical_pending_proposal()

        # Keep the attempt counter for the audit trail, but reset retry-specific
        # state so a later selected column starts a clean review cycle.
        assessment = getattr(
            app_state,
            "assessment",
            None,
        )

        if assessment is not None:
            if not hasattr(
                assessment,
                "metadata",
            ) or not isinstance(
                assessment.metadata,
                dict,
            ):
                assessment.metadata = {}

            assessment.metadata[
                "medical_llm_approved"
            ] = not literal_replacement

            assessment.metadata[
                "medical_llm_review_status"
            ] = "kept_nan" if literal_replacement else "approved"

            assessment.metadata[
                "medical_llm_kept_nan"
            ] = bool(literal_replacement)

        remaining = bool(remaining_preview)

        return {
            "success": True,
            "message": (
                "The selected repair group was applied successfully. "
                "Review the remaining LLM suggestions."
                if remaining
                else "The approved medical LLM suggestions were validated and applied successfully. The repaired dataset is ready for the next layer."
            ),
            "status": "partial_repair_applied" if remaining else "repair_applied",
            "selected_column": selected_column,
            "column_name": selected_column,
            "detected_taxonomy": RepairService._enum_value(
                getattr(
                    app_state.assessment,
                    "detected_taxonomy",
                    None,
                )
            ),
            "repair_method": RepairService._enum_value(
                getattr(
                    result,
                    "repair_method",
                    None,
                )
            )
            if result is not None
            else "LLM-Based Repair",
            "execution_mode": RepairService._execution_mode(),
            "confidence": proposal.get(
                "confidence",
                0.0,
            ),
            "before_value": change_summary[
                "before_value"
            ],
            "after_value": change_summary[
                "after_value"
            ],
            "proposed_value": change_summary[
                "after_value"
            ],
            "repaired_count": change_summary[
                "repaired_count"
            ],
            "total_affected_rows": change_summary["repaired_count"],
            "repaired_rows": change_summary["repaired_count"],
            "repair_failed_rows": len(remaining_preview),
            "repair_failed_rows_preview": RepairService._json_safe(remaining_preview),
            "affected_rows_preview": RepairService._affected_rows_preview(
                before_dataframe=before_dataframe,
                after_dataframe=committed_dataframe,
                selected_column=selected_column,
                unit_column=unit_column if is_unit_normalization else None,
                repair_details=(
                    proposal.get("metadata", {}) or {}
                ).get("repair_details", [])
            ),
            "reasoning": proposal.get(
                "reasoning"
            ),
            "recommendation": proposal.get(
                "recommendation"
            ),
            "evidence": RepairService._json_safe(
                metadata.get(
                    "evidence",
                    metadata.get(
                        "supporting_evidence",
                        [],
                    ),
                )
            ),
            "metadata": metadata,
            "operation": operation,
            "medical_llm_review": True,
            "human_decision": (
                "kept_nan" if literal_replacement else "approved"
            ),
            "literal_nan_replacement": bool(literal_replacement),
            "medical_llm_attempt": (
                RepairService._medical_proposal_attempts()
            ),
            "next_layer_ready": not remaining,
            "remaining_groups": (
                RepairService._build_medical_repair_groups(remaining_preview)
                if remaining else []
            ),
            "proposal_pending": remaining,
            "proposal_id": proposal.get("proposal_id"),
        }

    @staticmethod
    def _medical_review_payload():
        """
        Build the response consumed by the Hybrid Repair page.

        If a proposal already exists, return the actual LLM suggestion.
        Otherwise return the assessment state so the frontend can distinguish
        "not generated yet" from "suggestion available".
        """
        pending = RepairService._medical_pending_proposal()

        if pending is not None:
            return RepairService._medical_proposal_payload(
                pending
            )

        assessment = getattr(
            app_state,
            "assessment",
            None,
        )

        metadata = RepairService._assessment_metadata()
        attempts = RepairService._medical_proposal_attempts()

        confidence = float(
            getattr(
                assessment,
                "confidence",
                0.0,
            )
            or 0.0
        )

        if confidence <= 1:
            confidence *= 100

        return {
            "success": True,
            "status": "ready_for_medical_llm_suggestion",
            "selected_column": getattr(
                assessment,
                "column_name",
                getattr(
                    app_state,
                    "selected_column",
                    None,
                ),
            ),
            "column_name": getattr(
                assessment,
                "column_name",
                getattr(
                    app_state,
                    "selected_column",
                    None,
                ),
            ),
            "detected_taxonomy": (
                RepairService._enum_value(
                    getattr(
                        assessment,
                        "detected_taxonomy",
                        None,
                    )
                )
            ),
            "recommended_method": (
                RepairService._enum_value(
                    getattr(
                        assessment,
                        "recommended_method",
                        None,
                    )
                )
            ),
            "execution_mode": (
                RepairService._execution_mode()
            ),
            "confidence": round(
                confidence,
                2,
            ),
            "reasoning": RepairService._json_safe(
                getattr(
                    assessment,
                    "reasoning",
                    None,
                )
            ),
            "recommendation": RepairService._json_safe(
                getattr(
                    assessment,
                    "recommendation",
                    None,
                )
            ),
            "evidence": RepairService._json_safe(
                metadata.get(
                    "evidence",
                    metadata.get(
                        "supporting_evidence",
                        [],
                    ),
                )
            ),
            "warnings": RepairService._json_safe(
                metadata.get(
                    "warnings",
                    metadata.get(
                        "warning",
                        [],
                    ),
                )
            ),
            "repair_explanation": RepairService._json_safe(
                metadata.get(
                    "repair_explanation",
                    metadata.get(
                        "llm_explanation",
                        getattr(
                            assessment,
                            "reasoning",
                            None,
                        ),
                    ),
                )
            ),
            "attempt": attempts,
            "max_attempts": (
                RepairService.MAX_MEDICAL_LLM_ATTEMPTS
            ),
            "remaining_attempts": max(
                0,
                RepairService.MAX_MEDICAL_LLM_ATTEMPTS
                - attempts,
            ),
            "approval_required": False,
            "retry_available": (
                attempts
                < RepairService.MAX_MEDICAL_LLM_ATTEMPTS
            ),
            "human_in_loop_available": (
                attempts
                >= RepairService.MAX_MEDICAL_LLM_ATTEMPTS
            ),
            "proposal_pending": False,
            "message": (
                "Ready to generate an evidence-based "
                "medical LLM repair suggestion."
            ),
        }

    # =====================================================
    # EXECUTION MODE NORMALIZATION
    # =====================================================

    @staticmethod
    def _execution_mode():
        """
        Return the canonical execution mode.
        """

        mode = getattr(
            app_state,
            "execution_mode",
            None,
        )

        if mode is None:
            return None

        mode = str(mode).strip()
        normalized = mode.casefold()

        if normalized in {
            "human",
            "human-in-the-loop",
        }:
            return RepairService.HUMAN_MODE

        if normalized in {
            "automatic",
            "fully automatic",
            "fully automated",
            "fully-automatic",
        }:
            return RepairService.AUTOMATIC_MODE

        return mode

    # =====================================================
    # REPAIR OPERATION HISTORY
    # =====================================================

    @staticmethod
    def _get_repair_operations():
        """
        Return the repair-operation history for the current
        repair session.
        """

        operations = getattr(
            app_state,
            "repair_operations",
            None,
        )

        if operations is None:
            operations = []

            setattr(
                app_state,
                "repair_operations",
                operations,
            )

        return operations

    # =====================================================
    # DERIVE ACTUAL REPAIR CHANGE
    # =====================================================

    @staticmethod
    def _derive_change_summary(
        before_dataframe,
        after_dataframe,
        selected_column,
        result,
        unit_column=None,
    ):
        """
        Derive the actual before/after value and number of
        changed rows from the dataframe itself.
        """

        original_before = RepairService._json_safe(
            getattr(result, "before_value", None)
        )
        original_after = RepairService._json_safe(
            getattr(result, "after_value", None)
        )

        if (
            before_dataframe is None
            or after_dataframe is None
            or selected_column is None
            or selected_column not in before_dataframe.columns
            or selected_column not in after_dataframe.columns
        ):
            return {
                "before_value": original_before,
                "after_value": original_after,
                "repaired_count": int(
                    getattr(result, "repaired_count", 0) or 0
                ),
            }

        common_index = before_dataframe.index.intersection(
            after_dataframe.index
        )

        if len(common_index) == 0:
            return {
                "before_value": original_before,
                "after_value": original_after,
                "repaired_count": int(
                    getattr(result, "repaired_count", 0) or 0
                ),
            }

        before_series = before_dataframe.loc[
            common_index, selected_column
        ]

        after_series = after_dataframe.loc[
            common_index, selected_column
        ]

        same_values = before_series.eq(
            after_series
        )

        both_missing = (
            before_series.isna()
            & after_series.isna()
        )

        value_changed_mask = ~(
            same_values
            | both_missing
        )

        changed_mask = value_changed_mask.copy()

        # Unit Inconsistency is a genuine two-column repair. Some valid
        # normalizations change only the unit label while leaving the
        # numerical value unchanged (for example 18 insp/min -> 18
        # breaths/min). Those rows must still count as repaired.
        if unit_column and unit_column in before_dataframe.columns and unit_column in after_dataframe.columns:
            before_units = before_dataframe.loc[common_index, unit_column]
            after_units = after_dataframe.loc[common_index, unit_column]
            same_units = before_units.eq(after_units)
            both_units_missing = before_units.isna() & after_units.isna()
            unit_changed_mask = ~(same_units | both_units_missing)
            changed_mask = value_changed_mask | unit_changed_mask

        changed_index = common_index[
            changed_mask.to_numpy()
        ]

        actual_changed_count = len(
            changed_index
        )

        before_value = original_before
        after_value = original_after

        if actual_changed_count > 0:
            first_index = changed_index[0]

            before_value = RepairService._json_safe(
                before_dataframe.loc[
                    first_index,
                    selected_column,
                ]
            )

            after_value = RepairService._json_safe(
                after_dataframe.loc[
                    first_index,
                    selected_column,
                ]
            )

        engine_count = int(
            getattr(
                result,
                "repaired_count",
                0,
            )
            or 0
        )

        repaired_count = (
            actual_changed_count
            if actual_changed_count > 0
            else engine_count
        )

        return {
            "before_value": before_value,
            "after_value": after_value,
            "repaired_count": repaired_count,
        }

    # =====================================================
    # AFFECTED ROW PREVIEW
    # =====================================================

    @staticmethod
    def _affected_rows_preview(
        before_dataframe,
        after_dataframe,
        selected_column,
        limit=None,
        repair_details=None,
        unit_column=None,
    ):
        """
        Return a compact, JSON-safe preview of changed rows, including the
        row-specific LLM explanation and evidence used for the replacement.
        """

        if (
            before_dataframe is None
            or after_dataframe is None
            or selected_column is None
            or selected_column not in before_dataframe.columns
            or selected_column not in after_dataframe.columns
        ):
            return []

        common_index = before_dataframe.index.intersection(
            after_dataframe.index
        )

        if len(common_index) == 0:
            return []

        before_series = before_dataframe.loc[
            common_index, selected_column
        ]
        after_series = after_dataframe.loc[
            common_index, selected_column
        ]

        same_values = before_series.eq(after_series)
        both_missing = before_series.isna() & after_series.isna()
        value_changed_mask = ~(same_values | both_missing)
        changed_mask = value_changed_mask.copy()

        # Unit-only changes are still real repairs. This is required for
        # aliases such as insp/min -> breaths/min where the numeric value
        # remains unchanged but the selected unit column is normalized.
        if unit_column and unit_column in before_dataframe.columns and unit_column in after_dataframe.columns:
            before_units = before_dataframe.loc[common_index, unit_column]
            after_units = after_dataframe.loc[common_index, unit_column]
            same_units = before_units.eq(after_units)
            both_units_missing = before_units.isna() & after_units.isna()
            unit_changed_mask = ~(same_units | both_units_missing)
            changed_mask = value_changed_mask | unit_changed_mask

        changed_index = common_index[changed_mask.to_numpy()]

        # Match the detailed LLM result produced for each target row.
        # The LLMRepair engine already processes each affected row separately
        # and stores its reason/evidence in repair_details.
        detail_by_row = {}
        for detail in repair_details or []:
            if not isinstance(detail, dict):
                continue
            detail_by_row[str(detail.get("row_index"))] = detail

        preview = []

        indices_to_preview = changed_index if limit is None else changed_index[:limit]

        for row_index in indices_to_preview:
            detail = detail_by_row.get(str(row_index), {})
            reason = detail.get("reason") or ""
            why_this_value = detail.get("why_this_value") or []
            if not isinstance(why_this_value, list):
                why_this_value = [str(why_this_value)] if why_this_value else []
            why_this_value = [str(item).strip() for item in why_this_value if str(item).strip()][:3]
            evidence = detail.get("evidence") or []
            supporting_rows = detail.get("supporting_rows") or []

            # If the LLM did not explicitly return supporting rows,
            # derive them only from actual row_index values contained in
            # structured evidence. Never invent row numbers.
            if not supporting_rows:
                derived_rows = []
                evidence_items = (
                    evidence.values()
                    if isinstance(evidence, dict)
                    else evidence
                )
                if not isinstance(evidence_items, (list, tuple)):
                    evidence_items = [evidence_items]

                for item in evidence_items:
                    if isinstance(item, dict):
                        candidate = item.get(
                            "row_index",
                            item.get("source_row"),
                        )
                        if candidate is not None:
                            derived_rows.append(candidate)

                supporting_rows = derived_rows

            if isinstance(evidence, dict):
                evidence = [
                    f"{key}: {value}"
                    for key, value in evidence.items()
                ]
            elif not isinstance(evidence, list):
                evidence = [str(evidence)] if evidence else []

            # Unit-Inconsistency review uses the dataset-visible row_id when
            # one is available. This keeps the identifier shown in the UI
            # aligned with the identifier the reviewer selects, while the
            # actual pandas index remains internal to the backend.
            display_row_index = row_index
            if (
                RepairService._is_unit_inconsistency_repair()
                and "row_id" in after_dataframe.columns
            ):
                try:
                    display_row_index = after_dataframe.loc[row_index, "row_id"]
                except (KeyError, IndexError, TypeError):
                    display_row_index = row_index

            preview.append(
                {
                    "row_index": RepairService._json_safe(display_row_index),
                    "original_value": RepairService._json_safe(
                        before_dataframe.loc[row_index, selected_column]
                    ),
                    "repaired_value": RepairService._json_safe(
                        after_dataframe.loc[row_index, selected_column]
                    ),
                    "original_unit_value": (
                        RepairService._json_safe(before_dataframe.loc[row_index, unit_column])
                        if unit_column and unit_column in before_dataframe.columns
                        else None
                    ),
                    "repaired_unit_value": (
                        RepairService._json_safe(after_dataframe.loc[row_index, unit_column])
                        if unit_column and unit_column in after_dataframe.columns
                        else None
                    ),
                    # Explicit aliases make the before/after unit pair
                    # unambiguous for frontend explainability and audit views.
                    "before_unit": (
                        RepairService._json_safe(before_dataframe.loc[row_index, unit_column])
                        if unit_column and unit_column in before_dataframe.columns
                        else RepairService._json_safe(detail.get("original_unit") or detail.get("source_unit"))
                    ),
                    "final_unit": (
                        RepairService._json_safe(after_dataframe.loc[row_index, unit_column])
                        if unit_column and unit_column in after_dataframe.columns
                        else RepairService._json_safe(detail.get("canonical_unit"))
                    ),
                    "explanation": RepairService._json_safe(reason),
                    "why_this_value": RepairService._json_safe(why_this_value),
                    "evidence": RepairService._json_safe(evidence),
                    "supporting_rows": RepairService._json_safe(
                        supporting_rows
                    ),
                    "confidence": RepairService._json_safe(
                        detail.get("confidence")
                    ),
                    "attribute": RepairService._json_safe(detail.get("attribute")),
                    "original_unit": RepairService._json_safe(detail.get("original_unit")),
                    "source_unit": RepairService._json_safe(detail.get("source_unit")),
                    "canonical_unit": RepairService._json_safe(detail.get("canonical_unit")),
                    "conversion": RepairService._json_safe(detail.get("conversion")),
                    "repair_strategy": RepairService._json_safe(detail.get("repair_strategy")),
                }
            )

        return RepairService._json_safe(preview)

    @staticmethod
    def _medical_repair_failed_rows_preview(
        before_dataframe,
        after_dataframe,
        selected_column,
        repair_details=None,
        unit_column=None,
    ):
        """
        Return rows that were identified as repair targets but for which the
        LLM did not produce an actual value change.

        These rows are intentionally kept separate from affected_rows_preview.
        An affected/repaired preview must represent an actual dataframe change;
        an repair_failed row represents a detected problem for which no safe
        replacement was available.
        """
        if (
            before_dataframe is None
            or after_dataframe is None
            or selected_column is None
            or selected_column not in before_dataframe.columns
            or selected_column not in after_dataframe.columns
        ):
            return []

        metadata = RepairService._assessment_metadata()
        target_rows = (
            metadata.get("affected_row_indices")
            or metadata.get("affected_rows")
            or metadata.get("error_rows")
            or metadata.get("missing_rows")
            or []
        )

        if not isinstance(target_rows, (list, tuple, set)):
            target_rows = [target_rows]

        detail_by_row = {}
        for detail in repair_details or []:
            if not isinstance(detail, dict):
                continue
            row_index = detail.get("row_index")
            if row_index is not None:
                detail_by_row[str(row_index)] = detail

        def _find_index(dataframe, requested):
            if requested in dataframe.index:
                return requested
            text = str(requested)
            for candidate in dataframe.index:
                if str(candidate) == text:
                    return candidate
            return None

        preview = []

        for requested in target_rows:
            before_index = _find_index(before_dataframe, requested)
            after_index = _find_index(after_dataframe, requested)

            if before_index is None or after_index is None:
                continue

            before_value = before_dataframe.loc[
                before_index, selected_column
            ]
            after_value = after_dataframe.loc[
                after_index, selected_column
            ]

            same_value = False
            try:
                same_value = bool(
                    pd.isna(before_value)
                    and pd.isna(after_value)
                )
            except (TypeError, ValueError):
                same_value = False

            if not same_value:
                try:
                    same_value = bool(before_value == after_value)
                except (TypeError, ValueError):
                    same_value = False

            # A Unit Inconsistency repair can be unit-only: the numerical
            # value may remain identical while the selected unit changes.
            # Such rows are repaired, not failed.
            if same_value and unit_column and unit_column in before_dataframe.columns and unit_column in after_dataframe.columns:
                before_unit = before_dataframe.loc[before_index, unit_column]
                after_unit = after_dataframe.loc[after_index, unit_column]
                try:
                    same_unit = bool(pd.isna(before_unit) and pd.isna(after_unit))
                except (TypeError, ValueError):
                    same_unit = False
                if not same_unit:
                    try:
                        same_unit = bool(before_unit == after_unit)
                    except (TypeError, ValueError):
                        same_unit = False
                if not same_unit:
                    continue

            if not same_value:
                continue

            detail = detail_by_row.get(str(requested), {})
            evidence = detail.get("evidence") or []

            if isinstance(evidence, dict):
                evidence = [
                    f"{key}: {value}"
                    for key, value in evidence.items()
                ]
            elif not isinstance(evidence, list):
                evidence = [str(evidence)] if evidence else []

            preview.append(
                {
                    "row_index": RepairService._json_safe(before_index),
                    "original_value": RepairService._json_safe(before_value),
                    "proposed_value": RepairService._json_safe(after_value),
                    "repaired_value": RepairService._json_safe(after_value),
                    "status": "repair_failed",
                    "explanation": RepairService._json_safe(
                        detail.get("reason")
                        or detail.get("explanation")
                        or "No safe replacement value was identified."
                    ),
                    "why_this_value": RepairService._json_safe(
                        detail.get("why_this_value") or []
                    ),
                    "evidence": RepairService._json_safe(evidence),
                    "supporting_rows": RepairService._json_safe(
                        detail.get("supporting_rows") or []
                    ),
                    "confidence": RepairService._json_safe(
                        detail.get("confidence")
                    ),
                    "attribute": RepairService._json_safe(
                        detail.get("attribute")
                    ),
                    "repair_strategy": RepairService._json_safe(
                        detail.get("repair_strategy")
                    ),
                }
            )

        return RepairService._json_safe(preview)

    @staticmethod
    def _medical_repair_failed_result(proposal, execution_mode=None):
        """
        Build and persist a non-mutating result when the medical LLM cannot
        safely repair one or more target rows.

        No dataset value is changed and no row is counted as repaired.
        """
        result = proposal.get("result")
        if result is None:
            return {
                "success": False,
                "status": "repair_failed",
                "execution_mode": execution_mode or RepairService._execution_mode(),
                "repaired_count": 0,
                "total_affected_rows": int(
                    proposal.get("total_affected_rows", 0) or 0
                ),
                "repair_failed_rows": int(
                    len(proposal.get("repair_failed_rows_preview", []) or [])
                ),
                "message": (
                    "The LLM could not determine a safe replacement value. "
                    "The dataset was not modified."
                ),
            }

        metadata = dict(proposal.get("metadata", {}) or {})
        repair_failed_preview = proposal.get("repair_failed_rows_preview", []) or []
        repair_failed_indices = [
            row.get("row_index")
            for row in repair_failed_preview
            if isinstance(row, dict) and row.get("row_index") is not None
        ]

        metadata.update(
            {
                "medical_llm_repair": True,
                "approval_status": "repair_failed",
                "repair_status": "repair_failed",
                "rows_repaired": 0,
                "affected_rows_count": 0,
                "total_affected_rows": int(
                    proposal.get("total_affected_rows", 0) or 0
                ),
                "repair_failed_rows": RepairService._json_safe(
                    repair_failed_indices
                ),
                "repair_failed_rows_count": len(repair_failed_indices),
                "repair_failed_rows_preview": RepairService._json_safe(
                    repair_failed_preview
                ),
                "execution_mode": execution_mode or RepairService._execution_mode(),
                "approval_required": False,
                "automatic_execution": execution_mode == RepairService.AUTOMATIC_MODE,
                "human_in_loop": execution_mode == RepairService.HUMAN_MODE,
            }
        )

        result.success = False
        result.repaired_count = 0
        result.before_value = RepairService._json_safe(
            proposal.get("before_value")
        )
        result.after_value = RepairService._json_safe(
            proposal.get("after_value")
        )
        result.message = (
            "The LLM could not determine a safe replacement value. "
            "The dataset was not modified."
        )
        result.metadata = RepairService._json_safe(metadata)

        app_state.repair_result = result

        execution_timestamp = dt.datetime.now(dt.timezone.utc)
        operation = RepairService._store_repair_operation(
            result=result,
            execution_timestamp=execution_timestamp,
            execution_time=0.0,
        )
        AuditService.log_repair(result)

        return {
            "success": False,
            "status": "repair_failed",
            "message": result.message,
            "selected_column": proposal.get("selected_column"),
            "column_name": proposal.get("selected_column"),
            "detected_taxonomy": RepairService._enum_value(
                getattr(
                    app_state.assessment,
                    "detected_taxonomy",
                    None,
                )
            ),
            "repair_method": "LLM-Based Repair",
            "execution_mode": execution_mode or RepairService._execution_mode(),
            "confidence": proposal.get("confidence", 0.0),
            "before_value": proposal.get("before_value"),
            "after_value": proposal.get("after_value"),
            "proposed_value": proposal.get("after_value"),
            "repaired_count": 0,
            "repaired_rows": 0,
            "total_affected_rows": int(
                proposal.get("total_affected_rows", 0) or 0
            ),
            "repair_failed_rows": len(repair_failed_indices),
            "repair_failed_rows_preview": RepairService._json_safe(
                repair_failed_preview
            ),
            "affected_rows_preview": [],
            "repair_groups": [],
            "reasoning": proposal.get("reasoning"),
            "recommendation": proposal.get("recommendation"),
            "evidence": RepairService._json_safe(
                metadata.get("evidence", metadata.get("supporting_evidence", []))
            ),
            "repair_explanation": RepairService._json_safe(
                metadata.get("repair_explanation", metadata.get("llm_explanation", proposal.get("reasoning")))
            ),
            "metadata": RepairService._json_safe(metadata),
            "operation": operation,
            "medical_llm_review": True,
            "medical_llm_attempt": RepairService._medical_proposal_attempts(),
            "proposal_pending": False,
            "next_layer_ready": False,
            "automatic_execution": execution_mode == RepairService.AUTOMATIC_MODE,
            "approval_required": False,
        }

    # =====================================================
    # STORE REPAIR OPERATION
    # =====================================================

    @staticmethod
    def _store_repair_operation(
        result,
        execution_timestamp,
        execution_time,
    ):

        assessment = app_state.assessment

        column_name = None

        if assessment is not None:
            column_name = getattr(
                assessment,
                "column_name",
                None,
            )

        if column_name is None:
            column_name = getattr(
                app_state,
                "selected_column",
                None,
            )

        taxonomy = None

        if assessment is not None:
            taxonomy = RepairService._enum_value(
                getattr(
                    assessment,
                    "detected_taxonomy",
                    None,
                )
            )

        if taxonomy is None:
            taxonomy = RepairService._enum_value(
                getattr(
                    result,
                    "detected_taxonomy",
                    None,
                )
            )

        repair_method = RepairService._enum_value(
            getattr(
                result,
                "repair_method",
                None,
            )
        )

        if (
            repair_method is None
            and assessment is not None
        ):
            repair_method = RepairService._enum_value(
                getattr(
                    assessment,
                    "recommended_method",
                    None,
                )
            )

        execution_mode_display = (
            RepairService._execution_mode()
        )

        confidence = float(
            getattr(
                result,
                "confidence",
                0.0,
            )
            or 0.0
        )

        if confidence <= 1:
            confidence_percentage = confidence * 100
        else:
            confidence_percentage = confidence

        confidence_percentage = round(
            confidence_percentage,
            2,
        )

        total_rows = 0

        if (
            app_state.dataset is not None
            and app_state.dataset.current_data is not None
        ):
            total_rows = len(
                app_state.dataset.current_data
            )

        repaired_count = int(
            getattr(
                result,
                "repaired_count",
                0,
            )
            or 0
        )

        metadata = dict(
            getattr(
                result,
                "metadata",
                None,
            )
            or {}
        )

        metadata = RepairService._json_safe(
            metadata
        )

        operations = (
            RepairService._get_repair_operations()
        )

        operation_id = (
            f"repair_{len(operations) + 1}"
        )

        timestamp = execution_timestamp.isoformat(
            timespec="seconds"
        )

        if total_rows > 0:
            affected_rate = round(
                (
                    repaired_count
                    / total_rows
                ) * 100,
                2,
            )
        else:
            affected_rate = 0.0

        before_value = RepairService._json_safe(
            getattr(
                result,
                "before_value",
                None,
            )
        )

        after_value = RepairService._json_safe(
            getattr(
                result,
                "after_value",
                None,
            )
        )

        operation = {
            "operation_id": operation_id,
            "column": column_name,
            "selected_column": column_name,
            "detected_taxonomy": taxonomy,
            "taxonomy": taxonomy,
            "repair_method": repair_method,
            "execution_mode": execution_mode_display,
            "confidence": confidence_percentage,
            "repaired_count": repaired_count,
            "rows_repaired": repaired_count,
            "total_rows": total_rows,
            "affected_rows_count": int(
                metadata.get("total_affected_rows", repaired_count) or 0
            ),
            "affected_rate": (
                round(
                    (int(metadata.get("total_affected_rows", repaired_count) or 0) / total_rows) * 100,
                    2,
                )
                if total_rows > 0
                else 0.0
            ),
            "before_value": before_value,
            "after_value": after_value,
            "reasoning": getattr(
                result,
                "reasoning",
                None,
            ),
            "recommendation": getattr(
                result,
                "recommendation",
                None,
            ),
            "success": bool(
                getattr(
                    result,
                    "success",
                    False,
                )
            ),
            "status": (
                "Successful"
                if getattr(
                    result,
                    "success",
                    False,
                )
                else "Failed"
            ),
            "execution_time_seconds": round(
                execution_time,
                4,
            ),
            "execution_time": (
                f"{execution_time:.2f}s"
            ),
            "timestamp": timestamp,
            "metadata": metadata,
        }

        operation["metadata"].update(
            {
                "operation_id": operation_id,
                "selected_column": column_name,
                "column": column_name,
                "detected_taxonomy": taxonomy,
                "taxonomy": taxonomy,
                "repair_method": repair_method,
                "execution_mode": execution_mode_display,
                "confidence": confidence_percentage,
                "total_rows": total_rows,
                "affected_rows_count": int(
                    metadata.get("total_affected_rows", repaired_count) or 0
                ),
                "affected_rate": (
                    round(
                        (int(metadata.get("total_affected_rows", repaired_count) or 0) / total_rows) * 100,
                        2,
                    )
                    if total_rows > 0
                    else 0.0
                ),
                "before_value": before_value,
                "after_value": after_value,
                "execution_time_seconds": round(
                    execution_time,
                    4,
                ),
                "timestamp": timestamp,
            }
        )

        if RepairService._is_medical_llm_repair():
            operation["metadata"].update(
                {
                    "medical_llm_repair": True,
                    "medical_llm_attempt": (
                        RepairService._medical_attempt()
                    ),
                    "medical_llm_max_attempts": (
                        RepairService.MAX_MEDICAL_LLM_ATTEMPTS
                    ),
                }
            )

        operation = RepairService._json_safe(
            operation
        )

        operations.append(operation)

        setattr(
            app_state,
            "repair_operations",
            operations,
        )

        setattr(
            app_state,
            "repair_history",
            operations,
        )

        return operation

    # =====================================================
    # MAIN REPAIR ENTRY POINT
    # =====================================================

    @staticmethod
    def repair():
        """
        Main repair entry point.

        Medical LLM operations generate an isolated proposal first. They do
        not modify the live dataset until the user explicitly approves the
        proposal through review().
        """
        if app_state.dataset is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload a dataset first.",
            )

        RepairService._ensure_assessment()

        if app_state.selected_column is None:
            raise HTTPException(
                status_code=400,
                detail="Please select a column first.",
            )

        execution_mode = (
            RepairService._execution_mode()
        )

        if execution_mode is None:
            raise HTTPException(
                status_code=400,
                detail="Please select an execution mode first.",
            )

        # =================================================
        # STATISTICAL ANOMALY AUTOMATIC WORKFLOW
        # =================================================

        # Statistical Anomalies are numerical IQR outliers. In Fully
        # Automatic mode there must be NO human-review/proposal screen.
        # Use the canonical automatic statistical strategy (Median),
        # execute the IQR repair immediately, and return an applied result.
        # Human-in-the-Loop keeps the Mean / Median / Custom choice below.
        if (
            RepairService._is_statistical_anomaly_repair()
            and execution_mode == RepairService.AUTOMATIC_MODE
        ):
            assessment = getattr(app_state, "assessment", None)
            if assessment is None:
                raise HTTPException(
                    status_code=400,
                    detail="No active repair assessment is available.",
                )

            metadata = getattr(assessment, "metadata", None)
            if not isinstance(metadata, dict):
                metadata = {}
                assessment.metadata = metadata

            # Fully Automatic has no user-selected statistical strategy.
            # Median is the deterministic default and is also the default
            # used by IQRRepair when no explicit strategy is supplied.
            automatic_strategy = "median"

            metadata.update({
                "repair_strategy": automatic_strategy,
                "replacement_strategy": automatic_strategy,
                "statistical_automatic_execution": True,
                "automatic_execution": True,
                "approval_required": False,
                "proposal_pending": False,
                "human_in_loop": False,
            })
            assessment.metadata = metadata

            # A previous Human-in-the-Loop attempt must never leak into an
            # automatic execution. Clear any stale pending proposal first.
            RepairService._clear_statistical_pending_proposal()

            result = RepairService.execute_repair()

            # execute_repair() returns the common repair payload. Add the
            # statistical/automatic contract explicitly so the frontend
            # cannot interpret the result as a pending human review.
            result["status"] = (
                "repair_applied"
                if result.get("success")
                else "failed"
            )
            result["execution_mode"] = RepairService.AUTOMATIC_MODE
            result["automatic_execution"] = True
            result["human_in_loop"] = False
            result["approval_required"] = False
            result["proposal_pending"] = False
            result["repair_strategy"] = automatic_strategy
            result["repair_source"] = "Median Replacement"
            result["message"] = (
                "Statistical anomalies were repaired automatically "
                "using IQR detection with median replacement."
                if result.get("success")
                else result.get("message")
            )

            result_metadata = result.get("metadata")
            if not isinstance(result_metadata, dict):
                result_metadata = {}
            mean_value = result_metadata.get("mean_replacement_value")
            median_value = result_metadata.get("median_replacement_value")
            selected_value = (
                median_value
                if median_value is not None
                else result.get("after_value")
            )

            result_metadata.update({
                "execution_mode": RepairService.AUTOMATIC_MODE,
                "repair_strategy": automatic_strategy,
                "repair_source": "Median Replacement",
                "statistical_automatic_execution": True,
                "automatic_execution": True,
                "approval_required": False,
                "proposal_pending": False,
                "human_in_loop": False,
                "mean_replacement_value": mean_value,
                "median_replacement_value": median_value,
                "replacement_candidates": {
                    "mean": mean_value,
                    "median": median_value,
                },
                "automatic_recommendation": {
                    "strategy": automatic_strategy,
                    "value": selected_value,
                    "reason": (
                        "Median is used as the automatic replacement because it is "
                        "less sensitive to extreme values when repairing IQR-detected outliers."
                    ),
                },
            })

            result["suggested_replacement_strategy"] = automatic_strategy
            result["suggested_replacement_value"] = selected_value
            result["metadata"] = RepairService._json_safe(result_metadata)

            return RepairService._json_safe(result)

        # =================================================
        # STATISTICAL ANOMALY HUMAN REVIEW WORKFLOW
        # =================================================

        if (
            RepairService._is_statistical_anomaly_repair()
            and execution_mode == RepairService.HUMAN_MODE
        ):
            pending = RepairService._statistical_pending_proposal()
            if pending is not None:
                preview = pending.get("metadata", {}).get(
                    "affected_rows_preview", []
                )
                rows = pending.get("affected_rows", [])
                return {
                    "success": True,
                    "status": "pending_statistical_review",
                    "selected_column": pending.get("selected_column"),
                    "column_name": pending.get("selected_column"),
                    "detected_taxonomy": "Statistical Anomalies",
                    "taxonomy": "Statistical Anomalies",
                    "repair_method": "Statistical Repair",
                    "recommended_method": "Statistical Repair",
                    "execution_mode": execution_mode,
                    "confidence": 90.0,
                    "repaired_count": 0,
                    "repaired_rows": 0,
                    "total_affected_rows": len(rows),
                    "affected_rows_preview": preview,
                    "repair_groups": [{
                        "group_id": "statistical_anomaly_group",
                        "llm_value": pending.get("median_replacement_value"),
                        "row_indices": rows,
                        "rows": preview,
                        "confidence": 90.0,
                        "proposal_status": "pending",
                    }],
                    "repair_strategy": None,
                    "proposal_id": pending.get("proposal_id"),
                    "proposal_pending": True,
                    "approval_required": True,
                    "metadata": pending.get("metadata", {}),
                    "message": (
                        "Statistical anomaly proposal generated. Select Mean, Median, "
                        "or enter a Custom numerical value before applying the repair."
                    ),
                }

            return RepairService._generate_statistical_proposal()

        # =================================================
        # MEDICAL LLM WORKFLOW
        # =================================================

        if RepairService._is_medical_llm_repair():
            attempts = RepairService._medical_proposal_attempts()

            # In Fully Automatic mode the same evidence-based LLM proposal
            # is generated, but it is applied automatically after generation.
            # This keeps the grouped reasoning/evidence while removing the
            # Human-in-the-Loop approval screen.
            if execution_mode == RepairService.AUTOMATIC_MODE:
                proposal = RepairService._medical_pending_proposal()

                if proposal is None:
                    proposal = RepairService._generate_medical_llm_proposal()

                    new_attempt = attempts + 1
                    RepairService._set_medical_proposal_attempts(
                        new_attempt
                    )

                    RepairService._store_medical_retry_history_entry(
                        {
                            "attempt": new_attempt,
                            "before_value": proposal.get(
                                "before_value"
                            ),
                            "proposed_value": proposal.get(
                                "after_value"
                            ),
                            "confidence": proposal.get(
                                "confidence"
                            ),
                            "reasoning": proposal.get(
                                "reasoning"
                            ),
                            "evidence": proposal.get(
                                "metadata",
                                {},
                            ).get(
                                "evidence",
                                proposal.get(
                                    "metadata",
                                    {},
                                ).get(
                                    "supporting_evidence",
                                    [],
                                ),
                            ),
                            "generated_at": proposal.get(
                                "generated_at"
                            ),
                        }
                    )

                    RepairService._set_medical_pending_proposal(
                        proposal
                    )

                automatic_row_indices = [
                    row.get("row_index")
                    for row in proposal.get(
                        "affected_rows_preview",
                        [],
                    )
                    if isinstance(row, dict) and row.get("row_index") is not None
                ]

                # Never fall back to the entire dataframe. If the LLM did
                # not produce any actual changed rows, the operation is
                # repair_failed and the live dataset must remain untouched.
                if not automatic_row_indices:
                    return RepairService._json_safe(
                        RepairService._medical_repair_failed_result(
                            proposal,
                            execution_mode=execution_mode,
                        )
                    )

                # Semantic & Contextual inconsistency is the one Fully Automatic
                # workflow that requires an explicit final user decision. Generate
                # and display the LLM proposal first, but do NOT mutate the dataset
                # until the user accepts it. Rejecting it leaves the original NaN
                # values untouched.
                taxonomy_for_confirmation = str(
                    RepairService._enum_value(
                        getattr(app_state.assessment, "detected_taxonomy", None)
                    ) or ""
                ).strip().lower()
                is_semantic_contextual = (
                    "semantic" in taxonomy_for_confirmation
                    and "contextual" in taxonomy_for_confirmation
                )

                if is_semantic_contextual:
                    confirmation_payload = RepairService._medical_proposal_payload(
                        proposal,
                        status="pending_automatic_confirmation",
                        message=(
                            "The LLM has suggested replacement value(s). Review the "
                            "suggestion and choose whether to include them in the dataset. "
                            "If you reject it, the original missing values remain NaN."
                        ),
                    )
                    confirmation_payload.update({
                        "success": True,
                        "execution_mode": RepairService.AUTOMATIC_MODE,
                        "automatic_execution": True,
                        "automatic_confirmation_required": True,
                        "approval_required": True,
                        "proposal_pending": True,
                        "human_in_loop": False,
                        "repaired_count": 0,
                        "repaired_rows": 0,
                    })
                    confirmation_metadata = dict(
                        confirmation_payload.get("metadata") or {}
                    )
                    confirmation_metadata.update({
                        "automatic_confirmation_required": True,
                        "approval_required": True,
                        "proposal_pending": True,
                    })
                    confirmation_payload["metadata"] = RepairService._json_safe(
                        confirmation_metadata
                    )
                    return RepairService._json_safe(confirmation_payload)

                result = RepairService._apply_medical_proposal(
                    selected_row_indices=automatic_row_indices,
                    replacement_value=None,
                    approved_by="Automatic Execution",
                )

                # Preserve the LLM's detailed justification/evidence in the
                # automatic response so the user can see why each value was
                # selected even though no approval step is required.
                result["automatic_execution"] = True
                result["approval_required"] = False
                result["proposal_pending"] = False
                result["repair_groups"] = RepairService._build_medical_repair_groups(
                    proposal.get("affected_rows_preview", [])
                )
                result["reasoning"] = proposal.get("reasoning")
                result["recommendation"] = proposal.get("recommendation")
                result["evidence"] = RepairService._json_safe(
                    (proposal.get("metadata", {}) or {}).get(
                        "evidence",
                        (proposal.get("metadata", {}) or {}).get(
                            "supporting_evidence",
                            [],
                        ),
                    )
                )
                result["why_this_value"] = RepairService._json_safe(
                    (proposal.get("affected_rows_preview", []) or [{}])[0].get("why_this_value", [])
                    if proposal.get("affected_rows_preview") else []
                )
                result["repair_explanation"] = RepairService._json_safe(
                    (proposal.get("metadata", {}) or {}).get(
                        "repair_explanation",
                        (proposal.get("metadata", {}) or {}).get(
                            "llm_explanation",
                            proposal.get("reasoning"),
                        ),
                    )
                )
                result["automatic_justification"] = {
                    "why_this_value": result.get("why_this_value", []),
                    "why_this_value_was_selected": proposal.get("reasoning"),
                    "supporting_evidence": result["evidence"],
                    "recommendation": proposal.get("recommendation"),
                    "confidence": proposal.get("confidence", 0.0),
                    "affected_rows": proposal.get("affected_rows_preview", []),
                }

                return RepairService._json_safe(result)

            # Human-in-the-Loop medical workflow: generate and wait for review.
            pending = RepairService._medical_pending_proposal()

            if pending is not None:
                return RepairService._medical_proposal_payload(
                    pending
                )

            proposal = RepairService._generate_medical_llm_proposal()

            new_attempt = attempts + 1
            RepairService._set_medical_proposal_attempts(
                new_attempt
            )

            RepairService._store_medical_retry_history_entry(
                {
                    "attempt": new_attempt,
                    "before_value": proposal.get(
                        "before_value"
                    ),
                    "proposed_value": proposal.get(
                        "after_value"
                    ),
                    "confidence": proposal.get(
                        "confidence"
                    ),
                    "reasoning": proposal.get(
                        "reasoning"
                    ),
                    "evidence": proposal.get(
                        "metadata",
                        {},
                    ).get(
                        "evidence",
                        proposal.get(
                            "metadata",
                            {},
                        ).get(
                            "supporting_evidence",
                            [],
                        ),
                    ),
                    "generated_at": proposal.get(
                        "generated_at"
                    ),
                }
            )

            RepairService._set_medical_pending_proposal(
                proposal
            )

            return RepairService._medical_proposal_payload(
                proposal
            )

        # =================================================
        # HUMAN MODE
        # =================================================

        if execution_mode == RepairService.HUMAN_MODE:
            recommended_method = getattr(
                app_state.assessment,
                "recommended_method",
                None,
            )

            confidence = float(
                getattr(
                    app_state.assessment,
                    "confidence",
                    0.0,
                )
                or 0.0
            )

            if confidence <= 1:
                confidence *= 100

            return {
                "status": "pending_review",
                "selected_column": getattr(
                    app_state.assessment,
                    "column_name",
                    app_state.selected_column,
                ),
                "detected_taxonomy": (
                    RepairService._enum_value(
                        getattr(
                            app_state.assessment,
                            "detected_taxonomy",
                            None,
                        )
                    )
                ),
                "recommended_method": (
                    RepairService._enum_value(
                        recommended_method
                    )
                ),
                "confidence": round(
                    confidence,
                    2,
                ),
                "execution_mode": (
                    RepairService.HUMAN_MODE
                ),
                "reasoning": getattr(
                    app_state.assessment,
                    "reasoning",
                    None,
                ),
                "message": (
                    "Waiting for human review before "
                    "executing repair."
                ),
            }

        # =================================================
        # AUTOMATIC MODE
        # =================================================

        if execution_mode == RepairService.AUTOMATIC_MODE:
            return RepairService.execute_repair()

        raise HTTPException(
            status_code=400,
            detail="Invalid execution mode.",
        )

    # =====================================================
    # HUMAN / MEDICAL LLM REVIEW
    # =====================================================

    @staticmethod
    def review(request: ReviewRequest):
        """
        Process Human-in-the-Loop and Medical LLM review decisions.

        Medical LLM flow:
            generate -> review -> retry (max 3) -> approve/apply
                                            -> human-in-the-loop

        Approval commits the exact cached proposal; it never invokes the LLM
        a second time.
        """
        execution_mode = (
            RepairService._execution_mode()
        )

        medical_llm = (
            RepairService._is_medical_llm_repair()
        )

        # Medical LLM review is allowed even when the global execution mode
        # is Fully Automatic. Normal Human-in-the-Loop review is unchanged.
        if (
            execution_mode != RepairService.HUMAN_MODE
            and not medical_llm
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Review is only available in "
                    "Human-in-the-Loop mode."
                ),
            )

        RepairService._ensure_assessment()

        decision = str(
            getattr(
                request,
                "decision",
                "",
            )
            or ""
        ).strip().lower()

        # =================================================
        # ATOMIC MEDICAL LLM HITL BATCH
        # =================================================
        # The previous frontend submitted one HTTP request per value group.
        # _apply_medical_proposal() correctly consumes rows from the pending
        # proposal; however, the proposal cache could be exhausted before a
        # later request arrived (for example, when row identifiers were
        # repeated or the frontend state was stale). Process every group in a
        # single request and retain the pending proposal until the final group.
        if decision == "batch":
            if not medical_llm:
                raise HTTPException(
                    status_code=400,
                    detail="Grouped batch review is only available for medical LLM proposals.",
                )

            pending = RepairService._medical_pending_proposal()
            if pending is None:
                raise HTTPException(
                    status_code=400,
                    detail="No pending medical LLM suggestion is available. Generate a new proposal first.",
                )

            groups = getattr(request, "review_groups", None) or []
            if not groups:
                raise HTTPException(
                    status_code=400,
                    detail="review_groups must contain at least one Accept or Modify decision.",
                )

            pending_rows = pending.get("affected_rows_preview", []) or []
            pending_keys = {str(row.get("row_index")) for row in pending_rows if isinstance(row, dict)}
            seen_keys = set()
            normalized_groups = []

            # Validate the complete batch before changing the live dataset.
            for group_number, group in enumerate(groups, start=1):
                if not isinstance(group, dict):
                    raise HTTPException(status_code=400, detail=f"Review group {group_number} is invalid.")
                group_decision = str(group.get("decision", "")).strip().lower()
                if group_decision not in {"approve", "modify"}:
                    raise HTTPException(status_code=400, detail=f"Review group {group_number} must be Accept or Modify.")
                row_indices = group.get("row_indices") or []
                if not row_indices:
                    raise HTTPException(status_code=400, detail=f"Review group {group_number} has no selected rows.")
                if group_decision == "modify" and group.get("new_value") is None:
                    raise HTTPException(status_code=400, detail=f"Review group {group_number} requires a replacement value.")

                clean_indices = []
                for row_index in row_indices:
                    key = str(row_index)
                    if key not in pending_keys:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Row {row_index} is not part of the current pending proposal. Refresh the proposal and try again.",
                        )
                    if key in seen_keys:
                        raise HTTPException(status_code=400, detail=f"Row {row_index} appears in more than one review group.")
                    seen_keys.add(key)
                    clean_indices.append(row_index)

                normalized_groups.append({
                    "decision": group_decision,
                    "row_indices": clean_indices,
                    "new_value": group.get("new_value"),
                })

            # Every pending row must receive exactly one decision. This avoids
            # silently clearing unreviewed proposals or committing partial work.
            if seen_keys != pending_keys:
                missing = sorted(pending_keys - seen_keys)
                raise HTTPException(
                    status_code=400,
                    detail=f"Every pending row must be reviewed. Missing row indices: {', '.join(missing)}",
                )

            batch_rows = []
            batch_changes = []
            repaired_total = 0
            last_result = None

            for group_index, group in enumerate(normalized_groups):
                is_last_group = group_index == len(normalized_groups) - 1
                last_result = RepairService._apply_medical_proposal(
                    selected_row_indices=group["row_indices"],
                    replacement_value=(group["new_value"] if group["decision"] == "modify" else None),
                    approved_by="User",
                    retain_pending=not is_last_group,
                )
                if not last_result.get("success", True) or last_result.get("status") in {"failed", "repair_failed"}:
                    return RepairService._json_safe(last_result)
                batch_rows.extend(last_result.get("affected_rows_preview", []) or [])
                batch_changes.extend(last_result.get("repair_changes", []) or [])
                repaired_total += int(last_result.get("repaired_count", last_result.get("repaired_rows", 0)) or 0)

            final_result = dict(last_result or {})
            final_result.update({
                "success": True,
                "status": "repair_applied",
                "message": "All Human-in-the-Loop decisions were applied successfully.",
                "human_in_loop": True,
                "medical_llm_review": True,
                "human_decision": "batch_reviewed",
                "proposal_pending": False,
                "approval_required": False,
                "repaired_count": repaired_total,
                "repaired_rows": repaired_total,
                "total_affected_rows": len(batch_rows),
                "affected_rows_preview": batch_rows,
                "repair_changes": batch_changes,
            })
            return RepairService._json_safe(final_result)

        # =================================================
        # STATISTICAL ANOMALY REVIEW / APPLY
        # =================================================

        if RepairService._is_statistical_anomaly_repair() and decision in {
            "approve",
            "accept",
            "accept_and_apply",
            "apply",
            "modify",
        }:
            pending = RepairService._statistical_pending_proposal()
            if pending is None:
                raise HTTPException(
                    status_code=400,
                    detail="No pending statistical anomaly proposal is available to review.",
                )

            metadata = getattr(app_state.assessment, "metadata", None)
            if not isinstance(metadata, dict):
                metadata = {}
                app_state.assessment.metadata = metadata

            strategy = getattr(request, "repair_strategy", None)
            strategy = str(strategy).strip().lower() if strategy is not None else None

            if strategy not in {"mean", "median", "custom", "knn"}:
                if decision in {"approve", "accept", "accept_and_apply", "apply"}:
                    strategy = "median"
                else:
                    raise HTTPException(
                        status_code=400,
                        detail="repair_strategy must be mean, median, custom, or knn for Statistical Anomalies.",
                    )

            if strategy == "knn":
                candidates = pending.get("knn_candidates") or {}
                row_values = candidates.get("row_values") or {}
                affected_keys = {str(v) for v in (pending.get("affected_rows") or [])}
                if not candidates.get("available") or not row_values or set(row_values) != affected_keys:
                    raise HTTPException(
                        status_code=400,
                        detail=(candidates.get("message") or
                                "KNN cannot safely estimate every affected row. Choose Mean, Median, or Custom instead."),
                    )

                # The IQR engine performs the existing anomaly-aware
                # statistical execution, then the row-specific KNN estimates
                # are applied as validated overrides. KNN is the selected and
                # applied strategy; do not expose the engine's internal median
                # fallback as the user's repair method.
                metadata["repair_strategy"] = "knn"
                metadata["replacement_strategy"] = "knn"
                metadata["statistical_knn_selected_k"] = candidates.get("selected_k")
                metadata["statistical_knn_validation_mae"] = candidates.get("validation_mae")
                metadata["statistical_knn_feature_columns"] = candidates.get("feature_columns", [])
                metadata["repair_source"] = "KNN-Based Statistical Replacement"
                metadata["statistical_review_status"] = "approved"
                metadata["statistical_proposal_id"] = pending.get("proposal_id")
                result = RepairService.execute_repair(row_value_overrides=row_values)
                result["human_decision"] = "approved" if decision != "modify" else "modified"
                result["repair_strategy"] = "knn"
                result["repair_source"] = "KNN-Based Statistical Replacement"
                result["knn_selected_k"] = candidates.get("selected_k")
                result["knn_validation_mae"] = candidates.get("validation_mae")
                result["proposal_pending"] = False
                result["approval_required"] = False
                result_metadata = dict(result.get("metadata") or {})
                knn_validation = result_metadata.get("knn_repair_validation") or {}
                result_metadata.update({
                    "repair_strategy": "knn",
                    "replacement_strategy": "knn",
                    "repair_source": "KNN-Based Statistical Replacement",
                    "knn_candidates": RepairService._json_safe(candidates),
                    "statistical_knn_selected_k": candidates.get("selected_k"),
                    "statistical_knn_validation_mae": candidates.get("validation_mae"),
                    "statistical_knn_feature_columns": candidates.get("feature_columns", []),
                    "knn_expected_replacements": knn_validation.get("expected_replacements", len(row_values)),
                    "knn_successfully_applied": knn_validation.get("successfully_applied", 0),
                    "knn_all_detected_rows_repaired": knn_validation.get("all_detected_rows_repaired", False),
                })
                result["metadata"] = RepairService._json_safe(result_metadata)
                result["replacement_strategy"] = "knn"
                RepairService._clear_statistical_pending_proposal()
                return RepairService._json_safe(result)

            # The reviewer-selected value is authoritative.
            #
            # The frontend sends the exact displayed/entered value in
            # `new_value`. This is especially important for Mean because
            # the UI displays a rounded value (for example, 37) while the
            # system-calculated raw mean may be 36.51073688137279.
            #
            # Keep the calculated candidate values only as a compatibility
            # fallback for older clients that did not send new_value.
            requested_value = getattr(request, "new_value", None)

            if requested_value is not None:
                final_value = requested_value
            elif strategy == "mean":
                final_value = pending.get("mean_replacement_value")
            elif strategy == "median":
                final_value = pending.get("median_replacement_value")
            else:
                final_value = None

            if final_value is None:
                raise HTTPException(
                    status_code=400,
                    detail="A numerical replacement value is required for the selected statistical strategy.",
                )

            try:
                final_value = float(final_value)
                if not math.isfinite(final_value):
                    raise ValueError
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400,
                    detail="Statistical anomaly replacement value must be a finite number.",
                )

            # The reviewer-selected value is authoritative. RepairDispatcher
            # uses `user_modified_value` as the Human-in-the-Loop override
            # before it invokes the IQR repair engine. Keep both fields
            # synchronized so Custom/Mean/Median values cannot be cleared
            # before execution.
            metadata["repair_strategy"] = strategy
            metadata["replacement_strategy"] = strategy
            metadata["final_replacement_value"] = final_value
            metadata["user_modified_value"] = final_value
            metadata["repair_source"] = (
                "Mean Replacement" if strategy == "mean"
                else "Median Replacement" if strategy == "median"
                else "Custom Value"
            )
            metadata["statistical_review_status"] = "approved"
            metadata["statistical_proposal_id"] = pending.get("proposal_id")

            result = RepairService.execute_repair()
            result["human_decision"] = "modified" if decision == "modify" else "approved"
            result["repair_strategy"] = strategy
            result["user_value"] = final_value
            result["repair_source"] = metadata["repair_source"]
            result["proposal_pending"] = False
            result["approval_required"] = False
            RepairService._clear_statistical_pending_proposal()
            return result

        # =================================================
        # MEDICAL LLM RETRY
        # =================================================

        if medical_llm and decision in {
            "retry",
            "rerun",
            "re-run",
            "another",
            "another_suggestion",
            "get_another_suggestion",
        }:
            current_attempt = (
                RepairService._medical_proposal_attempts()
            )

            # Never discard an attempt silently.
            pending = RepairService._medical_pending_proposal()

            if pending is None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "There is no pending LLM suggestion to retry. "
                        "Generate a suggestion first."
                    ),
                )

            if current_attempt >= (
                RepairService.MAX_MEDICAL_LLM_ATTEMPTS
            ):
                return {
                    **RepairService._medical_proposal_payload(
                        pending
                    ),
                    "status": "human_in_loop_required",
                    "retry_available": False,
                    "human_in_loop_available": True,
                    "message": (
                        "Three medical LLM suggestions have been "
                        "completed. Please use Human-in-the-Loop "
                        "if the suggestions are still not satisfactory."
                    ),
                }

            new_prompt = getattr(
                request,
                "updated_prompt",
                None,
            )

            new_information = getattr(
                request,
                "additional_information",
                None,
            )

            reason = getattr(
                request,
                "reason",
                None,
            )

            if new_prompt is not None:
                new_prompt = str(
                    new_prompt
                ).strip()

            if new_information is not None:
                new_information = str(
                    new_information
                ).strip()

            if reason is not None:
                reason = str(
                    reason
                ).strip()

            # Preserve reviewer guidance for the next LLM call.
            assessment_metadata = (
                getattr(
                    app_state.assessment,
                    "metadata",
                    None,
                )
                or {}
            )

            if not isinstance(
                assessment_metadata,
                dict,
            ):
                assessment_metadata = {}

            if new_prompt:
                assessment_metadata[
                    "updated_prompt"
                ] = RepairService._json_safe(
                    new_prompt
                )

            RepairService._prepare_medical_llm_context(
                additional_information=new_information,
                retry_reason=reason,
            )

            assessment_metadata[
                "medical_llm_retry_requested"
            ] = True

            app_state.assessment.metadata = (
                assessment_metadata
            )

            # The previous proposal has been explicitly rejected/retired.
            RepairService._clear_medical_pending_proposal()

            proposal = (
                RepairService._generate_medical_llm_proposal()
            )

            new_attempt = current_attempt + 1
            RepairService._set_medical_proposal_attempts(
                new_attempt
            )

            RepairService._store_medical_retry_history_entry(
                {
                    "attempt": new_attempt,
                    "before_value": proposal.get(
                        "before_value"
                    ),
                    "proposed_value": proposal.get(
                        "after_value"
                    ),
                    "confidence": proposal.get(
                        "confidence"
                    ),
                    "reason": reason,
                    "additional_information": new_information,
                    "updated_prompt": new_prompt,
                    "reasoning": proposal.get(
                        "reasoning"
                    ),
                    "evidence": proposal.get(
                        "metadata",
                        {},
                    ).get(
                        "evidence",
                        proposal.get(
                            "metadata",
                            {},
                        ).get(
                            "supporting_evidence",
                            [],
                        ),
                    ),
                    "generated_at": proposal.get(
                        "generated_at"
                    ),
                }
            )

            RepairService._set_medical_pending_proposal(
                proposal
            )

            return RepairService._medical_proposal_payload(
                proposal,
                status="retry_completed",
                message=(
                    f"LLM suggestion attempt {new_attempt} of "
                    f"{RepairService.MAX_MEDICAL_LLM_ATTEMPTS} "
                    "has been generated. Review the new evidence "
                    "and proposed value."
                ),
            )

        # =================================================
        # MEDICAL LLM APPROVE
        # =================================================

        if decision in {
            "approve",
            "accept",
            "accept_and_apply",
            "apply",
        }:
            if medical_llm:
                pending = RepairService._medical_pending_proposal()

                # Unit Inconsistencies are deterministic conversions with an
                # LLM explanation only. Their approval must not depend on a
                # previously cached *medical LLM suggestion*: some clients
                # submit Apply All Decisions after a row-level decision has
                # already consumed/cleared that cache. Rebuild the isolated
                # deterministic proposal from the current live dataframe when
                # the cache is missing, then apply only the requested rows.
                # This is safe because _generate_medical_llm_proposal keeps
                # the live dataframe unchanged and UnitRepair alone calculates
                # the replacement value/unit pair.
                taxonomy_for_approval = RepairService._enum_value(
                    getattr(app_state.assessment, "detected_taxonomy", None)
                )
                if pending is None and taxonomy_for_approval == "Unit Inconsistencies":
                    pending = RepairService._generate_medical_llm_proposal()
                    RepairService._set_medical_pending_proposal(pending)

                if pending is None:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "No pending medical LLM suggestion "
                            "is available to approve."
                        ),
                    )

                # If all deterministic unit changes were already committed,
                # regeneration can legitimately produce no changed rows.
                # Treat this as an idempotent completion rather than a repair
                # failure or a misleading missing-LLM-proposal error.
                if (
                    taxonomy_for_approval == "Unit Inconsistencies"
                    and not (pending.get("affected_rows_preview") or [])
                ):
                    RepairService._clear_medical_pending_proposal()
                    return RepairService._json_safe({
                        "success": True,
                        "status": "completed",
                        "message": "There are no remaining unit changes to apply; the selected values are already canonical.",
                        "selected_column": pending.get("selected_column"),
                        "detected_taxonomy": taxonomy_for_approval,
                        "execution_mode": execution_mode,
                        "human_decision": "approved",
                        "human_in_loop": True,
                        "medical_llm_review": False,
                        "proposal_pending": False,
                        "approval_required": False,
                        "repaired_count": 0,
                        "repaired_rows": 0,
                        "affected_rows_preview": [],
                        "metadata": pending.get("metadata", {}),
                    })

                AuditService.log_human_approval(
                    app_state.assessment
                )

                result = RepairService._apply_medical_proposal(
                    selected_row_indices=getattr(request, "row_indices", None),
                    replacement_value=None,
                )

                result["human_decision"] = "approved"
                result["medical_llm_review"] = True
                result["human_in_loop"] = True
                result["repair_source"] = "Human Reviewer"
                result["final_repair_values"] = RepairService._json_safe(
                    (result.get("metadata", {}) or {}).get(
                        "final_repair_values",
                        [],
                    )
                )
                result["affected_rows_preview"] = RepairService._json_safe(
                    (result.get("metadata", {}) or {}).get(
                        "affected_rows_preview",
                        result.get("affected_rows_preview", []),
                    )
                )

                return result

            result = RepairService.execute_repair()

            result["human_decision"] = "approved"

            return result

        # =================================================
        # MODIFY / HUMAN-IN-THE-LOOP MANUAL VALUE
        # =================================================

        if decision in {
            "modify",
            "human",
            "human_in_loop",
            "human-in-the-loop",
            "manual",
            "submit_human_value",
        }:
            new_value = getattr(
                request,
                "new_value",
                None,
            )

            if new_value is None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "new_value is required for "
                        "Human-in-the-Loop modification."
                    ),
                )

            if medical_llm:
                pending = RepairService._medical_pending_proposal()
                if pending is None:
                    raise HTTPException(
                        status_code=400,
                        detail="No pending medical LLM suggestion is available to modify.",
                    )

                if not getattr(request, "row_indices", None):
                    raise HTTPException(
                        status_code=400,
                        detail="row_indices is required for a grouped Human-in-the-Loop modification.",
                    )

                if not hasattr(app_state.assessment, "metadata") or not isinstance(app_state.assessment.metadata, dict):
                    app_state.assessment.metadata = {}

                app_state.assessment.metadata["user_modified_value"] = RepairService._json_safe(new_value)
                app_state.assessment.metadata["medical_llm_review_status"] = "human_in_loop"
                app_state.assessment.metadata["repair_source"] = "Human-in-the-Loop"

                AuditService.log_human_modification(
                    app_state.assessment,
                    new_value,
                )

                result = RepairService._apply_medical_proposal(
                    selected_row_indices=getattr(request, "row_indices", None),
                    replacement_value=new_value,
                )

                result["human_decision"] = "modified"
                result["user_value"] = RepairService._json_safe(new_value)
                result["medical_llm_review"] = True
                result["human_in_loop"] = True
                result["medical_llm_attempt"] = RepairService._medical_proposal_attempts()

                if RepairService._enum_value(
                    getattr(app_state.assessment, "detected_taxonomy", None)
                ) == "Unit Inconsistencies":
                    result["unit_human_modification"] = True
                    result["unit_column"] = (
                        (result.get("metadata", {}) or {}).get("unit_column")
                        or RepairService._assessment_metadata().get("unit_column")
                    )

                # Return the same final-value trace that was persisted in the
                # repair operation. Downstream layers can therefore use the
                # final human value rather than the original LLM proposal.
                result["human_decision"] = "modified"
                result["repair_source"] = "Human Reviewer"
                result["final_repair_values"] = RepairService._json_safe(
                    (result.get("metadata", {}) or {}).get(
                        "final_repair_values",
                        [],
                    )
                )
                result["affected_rows_preview"] = RepairService._json_safe(
                    (result.get("metadata", {}) or {}).get(
                        "affected_rows_preview",
                        result.get("affected_rows_preview", []),
                    )
                )
                return result

            if not hasattr(app_state.assessment, "metadata") or not isinstance(app_state.assessment.metadata, dict):
                app_state.assessment.metadata = {}

            app_state.assessment.metadata["user_modified_value"] = RepairService._json_safe(new_value)

            AuditService.log_human_modification(app_state.assessment, new_value)

            result = RepairService.execute_repair()
            result["human_decision"] = "modified" if decision == "modify" else "human_in_loop"
            result["user_value"] = RepairService._json_safe(new_value)
            return result

        # =================================================
        # STATISTICAL ANOMALY REJECT
        # =================================================

        if decision == "reject" and RepairService._is_statistical_anomaly_repair():
            RepairService._clear_statistical_pending_proposal()
            return {
                "success": True,
                "status": "rejected",
                "human_decision": "rejected",
                "selected_column": getattr(
                    app_state.assessment,
                    "column_name",
                    app_state.selected_column,
                ),
                "detected_taxonomy": "Statistical Anomalies",
                "repair_method": "Statistical Repair",
                "execution_mode": execution_mode,
                "proposal_pending": False,
                "approval_required": False,
                "message": "The statistical anomaly repair proposal was rejected. The dataset was not modified.",
            }

        # =================================================
        # FULLY AUTOMATIC SEMANTIC / CONTEXTUAL: KEEP NaN
        # =================================================

        if decision in {"keep_nan", "keep-nan", "preserve_nan"}:
            taxonomy_value = str(
                RepairService._enum_value(
                    getattr(app_state.assessment, "detected_taxonomy", None)
                ) or ""
            ).strip().lower()
            is_semantic_contextual = (
                "semantic" in taxonomy_value
                and "contextual" in taxonomy_value
            )

            if execution_mode != RepairService.AUTOMATIC_MODE or not is_semantic_contextual:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Keep NaN is available only for Fully Automatic "
                        "Semantic & Contextual inconsistency confirmation."
                    ),
                )

            pending = RepairService._medical_pending_proposal()
            if pending is None:
                raise HTTPException(
                    status_code=400,
                    detail="No pending LLM proposal is available. Generate the proposal again.",
                )

            pending_rows = pending.get("affected_rows_preview", []) or []
            row_indices = [
                row.get("row_index")
                for row in pending_rows
                if isinstance(row, dict) and row.get("row_index") is not None
            ]
            if not row_indices:
                raise HTTPException(
                    status_code=400,
                    detail="The pending proposal does not contain affected row indices.",
                )

            # This is not a rejection without action: the user explicitly
            # chooses to commit the literal NaN marker for the affected cells.
            # The normal repair operation/audit record is written by
            # _apply_medical_proposal().
            result = RepairService._apply_medical_proposal(
                selected_row_indices=row_indices,
                replacement_value="NaN",
                approved_by="User - Keep NaN",
                literal_replacement=True,
            )

            result["success"] = True
            result["status"] = "repair_applied"
            result["human_decision"] = "kept_nan"
            result["literal_nan_replacement"] = True
            result["proposal_pending"] = False
            result["approval_required"] = False
            result["next_layer_ready"] = True
            result["message"] = (
                f"Kept NaN for {result.get('repaired_count', 0)} affected cells "
                f"in the selected column '{result.get('selected_column')}'. "
                "The dataset is ready for the next workflow layer."
            )
            return RepairService._json_safe(result)

        # =================================================
        # MEDICAL LLM REJECT
        # =================================================

        if decision == "reject":
            if medical_llm:
                AuditService.log_human_rejection(
                    app_state.assessment
                )

                RepairService._clear_medical_pending_proposal()

                assessment_metadata = (
                    getattr(
                        app_state.assessment,
                        "metadata",
                        None,
                    )
                    or {}
                )

                if not isinstance(
                    assessment_metadata,
                    dict,
                ):
                    assessment_metadata = {}

                assessment_metadata[
                    "medical_llm_review_status"
                ] = "rejected"

                app_state.assessment.metadata = (
                    assessment_metadata
                )

                return {
                    "success": True,
                    "status": "rejected",
                    "human_decision": "rejected",
                    "selected_column": getattr(
                        app_state.assessment,
                        "column_name",
                        app_state.selected_column,
                    ),
                    "detected_taxonomy": (
                        RepairService._enum_value(
                            getattr(
                                app_state.assessment,
                                "detected_taxonomy",
                                None,
                            )
                        )
                    ),
                    "execution_mode": (
                        execution_mode
                    ),
                    "medical_llm_review": True,
                    "medical_llm_attempt": (
                        RepairService._medical_proposal_attempts()
                    ),
                    "human_in_loop_available": (
                        RepairService._medical_proposal_attempts()
                        >= RepairService.MAX_MEDICAL_LLM_ATTEMPTS
                    ),
                    "message": (
                        "The LLM suggestion was rejected. "
                        "Generate another suggestion if an attempt "
                        "remains, or use Human-in-the-Loop after "
                        "three attempts."
                    ),
                }

            AuditService.log_human_rejection(
                app_state.assessment
            )

            return {
                "success": True,
                "human_decision": "rejected",
                "selected_column": getattr(
                    app_state.assessment,
                    "column_name",
                    app_state.selected_column,
                ),
                "detected_taxonomy": (
                    RepairService._enum_value(
                        getattr(
                            app_state.assessment,
                            "detected_taxonomy",
                            None,
                        )
                    )
                ),
                "execution_mode": (
                    execution_mode
                ),
                "medical_llm_review": False,
                "message": (
                    "Repair rejected by the user."
                ),
            }

        raise HTTPException(
            status_code=400,
            detail="Invalid review decision.",
        )

    # =====================================================
    # EXECUTE REPAIR
    # =====================================================

    @staticmethod
    def execute_repair(row_value_overrides=None):

        if app_state.dataset is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload a dataset first.",
            )

        RepairService._ensure_assessment()

        if app_state.selected_column is None:
            raise HTTPException(
                status_code=400,
                detail="Please select a column first.",
            )

        start_time = perf_counter()

        execution_timestamp = dt.datetime.now(
            dt.timezone.utc
        )

        before_dataframe = None

        if (
            app_state.dataset is not None
            and app_state.dataset.current_data is not None
        ):
            before_dataframe = (
                app_state.dataset.current_data.copy(
                    deep=True
                )
            )

        # The IQR engine is responsible for the statistical repair lifecycle,
        # but it intentionally supports only scalar Mean/Median/Custom values.
        # KNN is different: it supplies one validated replacement per affected
        # row. Passing "knn" into IQR makes that engine reject the strategy
        # before the row-specific overrides can be committed. For KNN only,
        # run the IQR execution path with a temporary Median baseline, then
        # replace every affected value with its corresponding KNN estimate
        # below. The temporary strategy is never exposed as the selected method.
        assessment_metadata = getattr(app_state.assessment, "metadata", None)
        if not isinstance(assessment_metadata, dict):
            assessment_metadata = {}
            app_state.assessment.metadata = assessment_metadata

        knn_strategy_keys = (
            "repair_strategy",
            "replacement_strategy",
            "final_replacement_value",
            "user_modified_value",
        )
        saved_knn_strategy_metadata = {
            key: (key in assessment_metadata, assessment_metadata.get(key))
            for key in knn_strategy_keys
        }

        is_row_specific_knn = bool(row_value_overrides)
        if is_row_specific_knn:
            assessment_metadata["repair_strategy"] = "median"
            assessment_metadata["replacement_strategy"] = "median"
            assessment_metadata.pop("final_replacement_value", None)
            assessment_metadata.pop("user_modified_value", None)

        try:
            result = RepairDispatcher.repair(
                dataset=app_state.dataset,
                assessment=app_state.assessment,
            )
        finally:
            # Restore the user's actual selected strategy even if the IQR
            # engine raises. Other assessment metadata written by the
            # dispatcher is retained.
            if is_row_specific_knn:
                for key, (was_present, old_value) in saved_knn_strategy_metadata.items():
                    if was_present:
                        assessment_metadata[key] = old_value
                    else:
                        assessment_metadata.pop(key, None)

        execution_time = (
            perf_counter() - start_time
        )

        metadata = dict(
            getattr(
                result,
                "metadata",
                None,
            )
            or {}
        )

        total_rows = 0

        if (
            app_state.dataset is not None
            and app_state.dataset.current_data is not None
        ):
            total_rows = len(
                app_state.dataset.current_data
            )

        repaired_dataframe = getattr(
            result,
            "repaired_dataframe",
            None,
        )

        if repaired_dataframe is None:
            repaired_dataframe = getattr(
                app_state.dataset,
                "current_data",
                None,
            )

        if row_value_overrides:
            repaired_dataframe = (
                repaired_dataframe.copy(deep=True)
                if repaired_dataframe is not None
                else app_state.dataset.current_data.copy(deep=True)
            )

            target_column = (
                getattr(app_state.assessment, "column_name", None)
                or app_state.selected_column
            )

            if repaired_dataframe is None or target_column not in repaired_dataframe.columns:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "KNN repair could not be applied because the repaired "
                        "dataframe or selected target column is missing."
                    ),
                )

            # KNN candidates are keyed by the original dataframe index. Some
            # repair implementations may return a dataframe with a reset index,
            # so resolve against the original snapshot first and use the same
            # row position only when the repaired dataframe has the same length.
            original_positions = {}
            if before_dataframe is not None:
                for position, original_index in enumerate(before_dataframe.index):
                    key = str(original_index)
                    if key in original_positions:
                        raise HTTPException(
                            status_code=409,
                            detail=(
                                "KNN repair cannot safely map duplicate dataframe "
                                f"index '{key}' to a unique affected record."
                            ),
                        )
                    original_positions[key] = position

            repaired_index_lookup = {}
            for repaired_index in repaired_dataframe.index:
                key = str(repaired_index)
                if key not in repaired_index_lookup:
                    repaired_index_lookup[key] = repaired_index

            # KNN is a numerical replacement strategy. Convert the target
            # column to numeric before assignment so integer/object dtypes do
            # not truncate or coerce the row-specific estimates.
            repaired_dataframe[target_column] = pd.to_numeric(
                repaired_dataframe[target_column],
                errors="coerce",
            ).astype(float)

            applied_rows = []
            failed_rows = []

            for row_key, value in row_value_overrides.items():
                key = str(row_key)
                try:
                    replacement_value = float(value)
                except (TypeError, ValueError, OverflowError):
                    failed_rows.append(key)
                    continue

                if not math.isfinite(replacement_value):
                    failed_rows.append(key)
                    continue

                # Round the value that is actually stored, not only the UI
                # preview. The same rounded value then flows to later layers
                # and the downloaded CSV.
                replacement_value = (
                    RepairService._round_knn_value_for_column(
                        before_dataframe,
                        target_column,
                        replacement_value,
                    )
                )
                replacement_value = float(replacement_value)

                target_index = repaired_index_lookup.get(key)

                if target_index is not None:
                    repaired_dataframe.at[
                        target_index, target_column
                    ] = replacement_value
                else:
                    original_position = original_positions.get(key)
                    if (
                        original_position is None
                        or before_dataframe is None
                        or len(repaired_dataframe) != len(before_dataframe)
                    ):
                        failed_rows.append(key)
                        continue

                    repaired_dataframe.iloc[
                        original_position,
                        repaired_dataframe.columns.get_loc(target_column),
                    ] = replacement_value

                # Verify the assignment immediately. Never silently accept a
                # partial KNN application.
                if target_index is not None:
                    stored_value = repaired_dataframe.at[
                        target_index, target_column
                    ]
                else:
                    stored_value = repaired_dataframe.iloc[
                        original_position,
                        repaired_dataframe.columns.get_loc(target_column),
                    ]

                try:
                    stored_value = float(stored_value)
                except (TypeError, ValueError, OverflowError):
                    failed_rows.append(key)
                    continue

                if not math.isclose(
                    stored_value,
                    replacement_value,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                ):
                    failed_rows.append(key)
                    continue

                applied_rows.append(key)

            # Restore an integer dtype when the source target column was
            # integer / integer-like. This prevents values such as 58.0 from
            # being written back to a column that should contain 58.
            original_numeric = pd.to_numeric(
                before_dataframe[target_column],
                errors="coerce",
            ).replace([np.inf, -np.inf], np.nan).dropna()

            if (
                not original_numeric.empty
                and np.isclose(
                    original_numeric.to_numpy(dtype=float),
                    np.round(original_numeric.to_numpy(dtype=float)),
                    rtol=0.0,
                    atol=1e-9,
                ).all()
            ):
                try:
                    if repaired_dataframe[target_column].isna().any():
                        repaired_dataframe[target_column] = (
                            repaired_dataframe[target_column].astype("Int64")
                        )
                    else:
                        repaired_dataframe[target_column] = (
                            repaired_dataframe[target_column].astype("int64")
                        )
                except (TypeError, ValueError, OverflowError):
                    # Keep the numeric values if dtype restoration is not safe.
                    pass

            expected_count = len(row_value_overrides)
            applied_count = len(applied_rows)

            if failed_rows or applied_count != expected_count:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "message": (
                            "KNN repair was stopped because not every detected "
                            "anomaly could be updated. No partial KNN result "
                            "will be committed."
                        ),
                        "expected_replacements": expected_count,
                        "successfully_applied": applied_count,
                        "failed_rows": failed_rows,
                    },
                )

            result.repaired_dataframe = repaired_dataframe
            result.metadata = dict(getattr(result, "metadata", {}) or {})
            result.metadata["row_value_overrides"] = RepairService._json_safe(
                row_value_overrides
            )
            result.metadata["knn_repair_validation"] = {
                "expected_replacements": expected_count,
                "successfully_applied": applied_count,
                "failed_rows": [],
                "all_detected_rows_repaired": applied_count == expected_count,
                "stored_precision_decimal_places": 2,
            }

        # A Unit Inconsistency HITL value is a user decision, not an LLM
        # suggestion. If a downstream execution path is invoked after review,
        # reapply those authoritative overrides before any audit/persistence
        # calculation. Other taxonomies are unaffected.
        repaired_dataframe = RepairService._apply_unit_human_overrides(
            repaired_dataframe
        )

        selected_column = getattr(
            app_state.assessment,
            "column_name",
            None,
        )

        if selected_column is None:
            selected_column = getattr(
                app_state,
                "selected_column",
                None,
            )

        change_summary = RepairService._derive_change_summary(
            before_dataframe=before_dataframe,
            after_dataframe=repaired_dataframe,
            selected_column=selected_column,
            result=result,
        )

        repaired_count = int(
            change_summary["repaired_count"]
        )

        # For row-specific KNN repair, the authoritative repair count is the
        # number of successfully applied overrides. A prediction can equal its
        # original numeric value after rounding and still represents a
        # completed, validated replacement for that detected record.
        knn_validation = (
            getattr(result, "metadata", {}) or {}
        ).get("knn_repair_validation", {})
        if (
            isinstance(knn_validation, dict)
            and knn_validation.get("all_detected_rows_repaired") is True
        ):
            repaired_count = int(
                knn_validation.get("successfully_applied", 0)
            )
            result.repaired_count = repaired_count
            change_summary["repaired_count"] = repaired_count

        before_value = change_summary[
            "before_value"
        ]

        after_value = change_summary[
            "after_value"
        ]

        metadata["execution_time_seconds"] = round(
            execution_time,
            4,
        )

        metadata["execution_time"] = (
            f"{execution_time:.2f}s"
        )

        metadata["timestamp"] = (
            execution_timestamp.isoformat(
                timespec="seconds"
            )
        )

        metadata["total_rows"] = total_rows

        metadata["affected_rows_count"] = (
            repaired_count
        )

        metadata["rows_repaired"] = (
            repaired_count
        )

        if total_rows > 0:
            metadata["affected_rate"] = round(
                (
                    repaired_count
                    / total_rows
                ) * 100,
                2,
            )
        else:
            metadata["affected_rate"] = 0.0

        metadata["selected_column"] = (
            selected_column
        )

        metadata["column"] = (
            selected_column
        )

        taxonomy = RepairService._enum_value(
            getattr(
                app_state.assessment,
                "detected_taxonomy",
                None,
            )
        )

        metadata["detected_taxonomy"] = taxonomy
        metadata["taxonomy"] = taxonomy

        # Persist the actual detected IQR outliers before the operation is
        # written to audit history. The UI layers must not have to reconstruct
        # original values from row numbers or scalar summary fields.
        normalized_taxonomy = str(taxonomy or "").strip().casefold()
        if "statistical anomal" in normalized_taxonomy:
            detected_rows = (
                metadata.get("affected_rows")
                or metadata.get("error_rows")
                or []
            )

            statistical_preview = []
            if (
                before_dataframe is not None
                and repaired_dataframe is not None
                and selected_column in before_dataframe.columns
                and selected_column in repaired_dataframe.columns
            ):
                for requested_index in detected_rows:
                    before_index = requested_index
                    after_index = requested_index

                    if before_index not in before_dataframe.index:
                        before_index = next(
                            (
                                candidate
                                for candidate in before_dataframe.index
                                if str(candidate) == str(requested_index)
                            ),
                            None,
                        )
                    if after_index not in repaired_dataframe.index:
                        after_index = next(
                            (
                                candidate
                                for candidate in repaired_dataframe.index
                                if str(candidate) == str(requested_index)
                            ),
                            None,
                        )

                    if before_index is None or after_index is None:
                        continue

                    original_value = before_dataframe.loc[
                        before_index, selected_column
                    ]
                    repaired_value = repaired_dataframe.loc[
                        after_index, selected_column
                    ]

                    statistical_preview.append({
                        "row_index": RepairService._json_safe(before_index),
                        "original_value": RepairService._json_safe(original_value),
                        "before_value": RepairService._json_safe(original_value),
                        "repaired_value": RepairService._json_safe(repaired_value),
                        "after_value": RepairService._json_safe(repaired_value),
                    })

            # If the repair engine did not expose its affected-row index list,
            # derive the complete diff from the immutable before/after frames.
            if not statistical_preview:
                statistical_preview = RepairService._affected_rows_preview(
                    before_dataframe=before_dataframe,
                    after_dataframe=repaired_dataframe,
                    selected_column=selected_column,
                    limit=None,
                    repair_details=metadata.get("repair_details", []),
                )

            if statistical_preview:
                metadata["affected_rows_preview"] = RepairService._json_safe(
                    statistical_preview
                )
                metadata["repair_details"] = RepairService._json_safe(
                    statistical_preview
                )
                metadata["before_values"] = RepairService._json_safe([
                    row.get("original_value") for row in statistical_preview
                ])
                metadata["original_values"] = metadata["before_values"]
                metadata["after_values"] = RepairService._json_safe([
                    row.get("repaired_value") for row in statistical_preview
                ])
                metadata["repaired_values"] = metadata["after_values"]
                metadata["affected_rows"] = RepairService._json_safe([
                    row.get("row_index") for row in statistical_preview
                ])
                metadata["total_affected_rows"] = len(statistical_preview)

        repair_method = RepairService._enum_value(
            getattr(
                result,
                "repair_method",
                None,
            )
        )

        if repair_method is None:
            repair_method = RepairService._enum_value(
                getattr(
                    app_state.assessment,
                    "recommended_method",
                    None,
                )
            )

        metadata["repair_method"] = (
            repair_method
        )

        execution_mode_display = (
            RepairService._execution_mode()
        )

        metadata["execution_mode"] = (
            execution_mode_display
        )

        confidence = float(
            getattr(
                result,
                "confidence",
                0.0,
            )
            or 0.0
        )

        if confidence <= 1:
            confidence_percentage = (
                confidence * 100
            )
        else:
            confidence_percentage = confidence

        confidence_percentage = round(
            confidence_percentage,
            2,
        )

        metadata["confidence"] = (
            confidence_percentage
        )

        clinical_entity = RepairService._enum_value(
            getattr(
                app_state.assessment,
                "clinical_entity",
                None,
            )
        )

        if clinical_entity is not None:
            metadata["clinical_entity"] = (
                clinical_entity
            )

        # -------------------------------------------------
        # Medical LLM workflow metadata
        # -------------------------------------------------

        if RepairService._is_medical_llm_repair():

            metadata["medical_llm_repair"] = True

            metadata["medical_llm_attempt"] = (
                RepairService._medical_attempt()
            )

            metadata["medical_llm_max_attempts"] = (
                RepairService.MAX_MEDICAL_LLM_ATTEMPTS
            )

            assessment_metadata = (
                RepairService._assessment_metadata()
            )

            for key in (
                "evidence",
                "supporting_evidence",
                "warnings",
                "warning",
                "repair_explanation",
                "llm_explanation",
                "updated_prompt",
                "additional_information",
            ):
                if key in assessment_metadata:
                    metadata[key] = (
                        RepairService._json_safe(
                            assessment_metadata[key]
                        )
                    )

        metadata = RepairService._json_safe(
            metadata
        )

        result.metadata = metadata

        result.before_value = RepairService._json_safe(
            before_value
        )

        result.after_value = RepairService._json_safe(
            after_value
        )

        before_value = result.before_value
        after_value = result.after_value

        metadata["before_value"] = before_value
        metadata["after_value"] = after_value
        metadata["rows_repaired"] = repaired_count
        metadata["affected_rows_count"] = repaired_count

        assessment_metadata = getattr(
            app_state.assessment,
            "metadata",
            {},
        ) or {}

        if "user_modified_value" in assessment_metadata:
            metadata["user_modified_value"] = (
                RepairService._json_safe(
                    assessment_metadata[
                        "user_modified_value"
                    ]
                )
            )
            metadata["repair_source"] = (
                "Human Reviewer"
            )

        metadata = RepairService._json_safe(
            metadata
        )

        result.metadata = metadata

        app_state.repair_result = result

        if repaired_dataframe is not None:

            app_state.dataset.repaired_data = (
                repaired_dataframe
            )

            app_state.dataset.current_data = (
                repaired_dataframe.copy(
                    deep=True
                )
            )

            persistence = RepairService._persist_repaired_dataset()
            if isinstance(persistence, dict) and persistence.get("error"):
                metadata["repaired_dataset_persistence_error"] = (
                    persistence["error"]
                )

        operation = (
            RepairService._store_repair_operation(
                result=result,
                execution_timestamp=execution_timestamp,
                execution_time=execution_time,
            )
        )

        AuditService.log_repair(result)

        return {
            "success": bool(
                getattr(
                    result,
                    "success",
                    False,
                )
            ),

            "message": getattr(
                result,
                "message",
                None,
            ),

            "selected_column": selected_column,

            "column_name": selected_column,

            "detected_taxonomy": taxonomy,

            "taxonomy": taxonomy,

            "repair_method": repair_method,

            "recommended_method": (
                RepairService._enum_value(
                    getattr(
                        app_state.assessment,
                        "recommended_method",
                        None,
                    )
                )
            ),

            "execution_mode": (
                execution_mode_display
            ),

            "confidence": (
                confidence_percentage
            ),

            "repaired_count": (
                repaired_count
            ),

            "reasoning": getattr(
                result,
                "reasoning",
                None,
            ),

            "recommendation": getattr(
                result,
                "recommendation",
                None,
            ),

            "before_value": before_value,

            "after_value": after_value,

            "metadata": metadata,

            "operation": operation,

            "completed_operations": len(
                RepairService._get_repair_operations()
            ),

            "medical_llm_repair": (
                RepairService._is_medical_llm_repair()
            ),

            "medical_llm_attempt": (
                RepairService._medical_attempt()
                if RepairService._is_medical_llm_repair()
                else None
            ),
        }