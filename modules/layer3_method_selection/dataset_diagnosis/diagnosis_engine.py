
"""
Dataset-Wide Diagnosis Engine

Coordinates Python profiling, deterministic issue detection,
LLM-based dataset interpretation, and response validation.

This engine is separate from the existing user-selected
Quality Assessment and Repair workflow.

IMPORTANT:
    - Does not modify dataset.current_data.
    - Does not perform repairs.
    - Does not modify selected_column or selected_taxonomy.
    - Does not overwrite the original dataset profile.
    - Does not treat statistical outliers as confirmed errors.
    - Uses Python detection results as authoritative evidence.
"""

from __future__ import annotations

import copy
import math
import os

from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from openai import OpenAI

from modules.common.ehr_dataset import EHRDataset
from modules.common.taxonomy import Taxonomy
from modules.common.placeholder_values import (
    placeholder_mask,
    get_detected_placeholder_values,
)

from modules.layer1_data_acquisition.profiler import (
    DatasetProfiler,
)

from modules.layer2_quality_assessment.issue_detector import (
    IssueDetector,
)

from modules.layer3_method_selection.dataset_diagnosis.diagnosis_prompt import (
    DiagnosisPromptBuilder,
)

from modules.layer3_method_selection.dataset_diagnosis.diagnosis_parser import (
    DiagnosisResponseParser,
)


class DatasetDiagnosisEngine:
    """
    Runs dataset-wide AI diagnosis.

    The engine combines:

        Python profiling
            +
        Deterministic issue detection
            +
        LLM contextual interpretation
            +
        Response validation

    The result is a recommendation-oriented diagnosis.
    It does not execute any repair operation.
    """

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(
        self,
        model: str | None = None,
        client: OpenAI | None = None,
        max_output_tokens: int | None = None,
        max_context_characters: int = 500_000,
    ) -> None:

        self.model = (
            model
            or os.getenv(
                "LLM_MODEL",
                "gpt-6-luna",
            )
        )

        self.max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else int(
                os.getenv(
                    "LLM_MAX_TOKENS",
                    "12000",
                )
            )
        )

        if self.max_output_tokens <= 0:
            raise ValueError(
                "max_output_tokens must be greater than zero."
            )

        self.client = client or OpenAI()

        # Safe response metadata for diagnosing incomplete or
        # incorrectly structured model output. Raw EHR content
        # is deliberately never logged or stored here.
        self.last_response_status: str | None = None
        self.last_incomplete_reason: str | None = None
        self.last_response_id: str | None = None
        self.last_response_characters: int = 0
        self.llm_call_count: int = 0
        self.last_prompt_characters: int = 0
        self.total_prompt_characters: int = 0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0

        self.prompt_builder = DiagnosisPromptBuilder(
            max_context_characters=max_context_characters
        )

    # ========================================================
    # JSON-SAFE VALUE CONVERSION
    # ========================================================

    @classmethod
    def _json_safe(
        cls,
        value: Any,
    ) -> Any:
        """
        Convert Pandas, NumPy, Enum, and datetime values
        into JSON-compatible Python values.
        """

        if value is None:
            return None

        if value is pd.NA or value is pd.NaT:
            return None

        if isinstance(value, Taxonomy):
            return value.value

        if isinstance(value, Enum):
            return cls._json_safe(value.value)

        if isinstance(value, np.generic):
            return cls._json_safe(
                value.item()
            )

        if isinstance(value, float):
            if not math.isfinite(value):
                return None

            return value

        if isinstance(value, (str, int, bool)):
            return value

        if isinstance(value, pd.Timestamp):
            if pd.isna(value):
                return None

            return value.isoformat()

        if isinstance(value, dict):
            return {
                str(key): cls._json_safe(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple, set)):
            return [
                cls._json_safe(item)
                for item in value
            ]

        if isinstance(value, (pd.Series, np.ndarray)):
            return [
                cls._json_safe(item)
                for item in value.tolist()
            ]

        if hasattr(value, "isoformat"):
            try:
                return value.isoformat()
            except (ValueError, TypeError):
                pass

        return str(value)

    # ========================================================
    # VALIDATE DATASET
    # ========================================================

    @staticmethod
    def _validate_dataset(
        dataset: EHRDataset,
    ) -> pd.DataFrame:
        """
        Validate the dataset before diagnosis.
        """

        if dataset is None:
            raise ValueError(
                "Dataset cannot be None."
            )

        dataframe = getattr(
            dataset,
            "current_data",
            None,
        )

        if dataframe is None:
            raise ValueError(
                "The dataset does not contain current data."
            )

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "Dataset current_data must be a Pandas DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                "The uploaded dataset contains no rows."
            )

        if len(dataframe.columns) == 0:
            raise ValueError(
                "The uploaded dataset contains no columns."
            )

        if not dataframe.columns.is_unique:
            raise ValueError(
                "Duplicate column names are not supported "
                "by dataset-wide diagnosis."
            )

        if any(
            not isinstance(column, str)
            or not column.strip()
            for column in dataframe.columns
        ):
            raise ValueError(
                "Every dataset column must have a non-empty "
                "string column name."
            )

        return dataframe

    # ========================================================
    # GENERATE PROFILES WITHOUT MUTATING THE REAL DATASET
    # ========================================================

    @classmethod
    def _build_temporal_analysis(cls, dataframe: pd.DataFrame, target_column: str | None = None) -> dict[str, Any] | None:
        """Summarise date chronology and prepare row-level points for the temporal overview."""
        normalised = {cls._normalise_column_name(c): str(c) for c in dataframe.columns}
        role_aliases = {
            "admission": ("admissiondate", "admitdate", "admittime", "admissiontime", "admissiondatetime"),
            "discharge": ("dischargedate", "dischargetime", "dischtime", "dischargedatetime"),
            "follow_up": ("followupdate", "followupdatetime", "nextfollowupdate"),
        }
        role_columns: dict[str, str] = {}
        for role, aliases in role_aliases.items():
            for alias in aliases:
                if alias in normalised:
                    role_columns[role] = normalised[alias]
                    break
        if len(role_columns) < 2 or (target_column and target_column not in role_columns.values()):
            return None

        parsed = {role: pd.to_datetime(dataframe[column], errors="coerce") for role, column in role_columns.items()}
        rules = [
            ("admission", "discharge", "Admission date is later than discharge date."),
            ("admission", "follow_up", "Admission date is later than follow-up date."),
            ("discharge", "follow_up", "Discharge date is later than follow-up date."),
        ]
        row_violations: dict[Any, list[dict[str, str]]] = {}
        pair_summary: list[dict[str, Any]] = []
        for earlier_role, later_role, message in rules:
            if earlier_role not in parsed or later_role not in parsed:
                continue
            valid = parsed[earlier_role].notna() & parsed[later_role].notna()
            mask = valid & (parsed[earlier_role] > parsed[later_role])
            rows = dataframe.index[mask].tolist()
            pair_summary.append({
                "earlier_column": role_columns[earlier_role],
                "later_column": role_columns[later_role],
                "comparable_records": int(valid.sum()),
                "violation_count": int(mask.sum()),
                "rule": message,
            })
            for idx in rows:
                row_violations.setdefault(idx, []).append({
                    "earlier_column": role_columns[earlier_role],
                    "later_column": role_columns[later_role],
                    "message": message,
                })

        points = []
        for position, (idx, row) in enumerate(dataframe.iterrows()):
            dates = {}
            for role, column in role_columns.items():
                value = parsed[role].iloc[position]
                dates[role] = value.strftime("%Y-%m-%d") if pd.notna(value) else None
            violations = row_violations.get(idx, [])
            if target_column and not any(
                target_column in (v["earlier_column"], v["later_column"]) for v in violations
            ):
                # Keep the row in the timeline as context, but don't label it as a violation for this column.
                pass
            points.append({
                "row_number": int(position + 1),
                "dates": dates,
                "is_violation": bool(violations),
                "violation_reasons": [v["message"] for v in violations],
            })

        total_violations = len(row_violations)
        # Count rows with at least two usable dates, since a chronology rule
        # requires a pair of dates to compare.
        if len(parsed) >= 2:
            valid_date_counts = pd.concat(
                [series.notna().astype(int) for series in parsed.values()], axis=1
            ).sum(axis=1)
            comparable = int((valid_date_counts >= 2).sum())
        else:
            comparable = 0
        return {
            "date_columns": role_columns,
            "total_records": int(len(dataframe)),
            "comparable_records": int(comparable),
            "violation_count": int(total_violations),
            "valid_count": int(max(0, comparable - total_violations)),
            "violation_percentage": round(total_violations * 100 / max(comparable, 1), 2),
            "pair_summary": pair_summary,
            "points": points,
        }

    @staticmethod
    def _generate_profiles(
        dataset: EHRDataset,
    ) -> dict[str, Any]:
        """
        Run the existing DatasetProfiler on a shallow dataset
        copy with an independent profile dictionary.

        The real EHRDataset.profile is not overwritten.
        """

        profile_dataset = copy.copy(
            dataset
        )

        profile_dataset.profile = {}

        DatasetProfiler.profile(
            profile_dataset
        )

        profile = profile_dataset.profile

        if not isinstance(profile, dict):
            raise ValueError(
                "DatasetProfiler returned an invalid profile."
            )

        column_profiles = profile.get(
            "columns",
            {},
        )

        if not isinstance(column_profiles, dict):
            raise ValueError(
                "DatasetProfiler did not return valid column profiles."
            )

        # Add chronology metrics and row-level date points for temporal columns.
        dataframe = getattr(dataset, "current_data", None)
        if isinstance(dataframe, pd.DataFrame):
            temporal_analysis = DatasetDiagnosisEngine._build_temporal_analysis(dataframe)
            if temporal_analysis:
                for date_column in temporal_analysis["date_columns"].values():
                    if isinstance(column_profiles.get(date_column), dict):
                        column_profiles[date_column]["temporal_analysis"] = temporal_analysis

        # Add deterministic, row-level context for long-form measurement data.
        # measurement_type is descriptive context, not an independently
        # diagnosable quality target. The paired value/unit fields are assessed
        # using it as their semantic dimension.
        dataframe = getattr(dataset, "current_data", None)
        if isinstance(dataframe, pd.DataFrame):
            pair_analysis = DatasetDiagnosisEngine._build_measurement_pair_analysis(dataframe)
            if pair_analysis:
                normalised = {
                    DatasetDiagnosisEngine._normalise_column_name(c): str(c)
                    for c in dataframe.columns
                }
                for key in ("measurementtype", "measurementvalue", "measurementunit"):
                    column_name = normalised.get(key)
                    if column_name and isinstance(column_profiles.get(column_name), dict):
                        column_profiles[column_name]["unit_pair_analysis"] = pair_analysis

        return {
            "dataset_profile": profile.get("dataset", {}),
            "column_profiles": column_profiles,
        }

    @staticmethod
    def _build_measurement_pair_analysis(dataframe: pd.DataFrame) -> dict[str, Any] | None:
        """Build type-aware unit frequencies and value statistics without pooling measures."""
        normalised = {
            DatasetDiagnosisEngine._normalise_column_name(c): str(c)
            for c in dataframe.columns
        }
        type_col = normalised.get("measurementtype")
        value_col = normalised.get("measurementvalue")
        unit_col = normalised.get("measurementunit")
        if not (type_col and value_col and unit_col):
            return None

        units = dataframe[unit_col].fillna("<MISSING>").astype(str).str.strip()
        unit_frequency = [
            {"unit": str(unit), "record_count": int(count),
             "percentage": round(float(count) * 100 / max(len(dataframe), 1), 2)}
            for unit, count in units.value_counts(dropna=False).items()
        ]

        work = dataframe[[type_col, value_col, unit_col]].copy()
        work[type_col] = work[type_col].fillna("<MISSING>").astype(str).str.strip()
        work[unit_col] = work[unit_col].fillna("<MISSING>").astype(str).str.strip()
        work["__numeric_value"] = pd.to_numeric(work[value_col], errors="coerce")
        stats: list[dict[str, Any]] = []
        for (measurement_type, unit), group in work.groupby([type_col, unit_col], dropna=False, sort=True):
            numeric = group["__numeric_value"].dropna()
            stats.append({
                "measurement_type": str(measurement_type), "unit": str(unit),
                "record_count": int(len(group)), "numeric_count": int(numeric.size),
                "missing_or_non_numeric_count": int(len(group) - numeric.size),
                "minimum": None if numeric.empty else float(numeric.min()),
                "maximum": None if numeric.empty else float(numeric.max()),
                "mean": None if numeric.empty else float(numeric.mean()),
                "median": None if numeric.empty else float(numeric.median()),
            })
        return {"unit_frequency": unit_frequency, "value_statistics": stats}


    # ========================================================
    # TAXONOMY SAFETY FILTERS FOR DATASET DIAGNOSIS
    # ========================================================

    @staticmethod
    def _normalise_column_name(value: Any) -> str:
        """Normalise a column/measurement name for conservative matching."""
        import re
        return re.sub(r"[^a-z0-9]", "", str(value).lower())

    @classmethod
    def _is_medical_numeric_column(
        cls,
        dataframe: pd.DataFrame,
        column_name: str,
    ) -> bool:
        """
        Identify clinical numerical measurements and medication dosage.

        Age, height, and weight are intentionally treated as statistical
        fields in this project, per the dataset-diagnosis taxonomy policy.
        Generic numeric result columns use result_name/measurement labels
        as context when available.
        """
        name = cls._normalise_column_name(column_name)

        statistical_exceptions = (
            "age", "ageyears", "height", "heightcm", "heightin",
            "weight", "weightkg", "weightlbs", "weightlb",
        )
        if any(token == name or name.startswith(token) for token in statistical_exceptions):
            return False

        medical_tokens = (
            "medicationdose", "medicationdosage", "dosage", "dosemg",
            "heartrate", "pulserate", "respiratoryrate", "respirationrate",
            "systolicbp", "diastolicbp", "bloodpressure", "bloodglucose",
            "glucose", "temperature", "bodytemp", "spo2", "oxygensaturation",
            "hemoglobin", "haemoglobin", "creatinine", "bilirubin", "potassium",
            "sodium", "chloride", "platelet", "leukocyte", "whitebloodcell",
            "redbloodcell", "lab", "clinical", "vital",
        )
        if any(token in name for token in medical_tokens):
            return True

        # Generic numeric columns in long-form clinical tables need the
        # measurement label to establish their domain.
        context_candidates = (
            "result_name", "measurement", "measurement_name",
            "measurement_type", "test", "test_name", "label",
            "parameter", "item_name",
        )
        normalised_columns = {
            cls._normalise_column_name(column): column
            for column in dataframe.columns
        }
        context_column = next(
            (
                normalised_columns[cls._normalise_column_name(candidate)]
                for candidate in context_candidates
                if cls._normalise_column_name(candidate) in normalised_columns
                and normalised_columns[cls._normalise_column_name(candidate)] != column_name
            ),
            None,
        )
        if context_column is None:
            return False

        context_text = " ".join(
            cls._normalise_column_name(value)
            for value in dataframe[context_column]
            .dropna().astype(str).head(500).tolist()
        )
        return any(token in context_text for token in medical_tokens)

    @classmethod
    def _is_identifier_column(cls, column_name: str) -> bool:
        name = cls._normalise_column_name(column_name)
        tokens = (
            "id", "patientid", "subjectid", "personid", "mrn",
            "medicalrecordnumber", "encounterid", "admissionid",
            "visitid", "recordid", "specimenid",
        )
        return name in tokens or name.endswith("id") or any(
            token in name for token in tokens if token != "id"
        )


    @classmethod
    def _is_record_identifier_column(cls, column_name: str) -> bool:
        """
        Identify identifiers that normally identify an individual record/
        encounter, not the person across multiple legitimate encounters.
        """
        name = cls._normalise_column_name(column_name)
        record_tokens = (
            "encounterid", "admissionid", "visitid", "recordid",
            "specimenid", "orderid", "claimid", "eventid",
            "observationid", "transactionid", "procedureid",
        )
        patient_level_tokens = (
            "patientid", "subjectid", "personid", "individualid",
            "mrn", "medicalrecordnumber",
        )
        if any(token in name for token in patient_level_tokens):
            return False
        return any(token in name for token in record_tokens) or (
            name.endswith("id")
            and not any(token in name for token in patient_level_tokens)
            and name not in {"id", "userid", "providerid", "doctorid", "staffid"}
        )

    @classmethod
    def _is_date_column(cls, dataframe: pd.DataFrame, column_name: str) -> bool:
        name = cls._normalise_column_name(column_name)
        date_tokens = (
            "date", "time", "datetime", "admittime", "dischtime",
            "admissiondate", "dischargedate", "startdate", "enddate",
            "followupdate", "visitdate", "eventdate", "dob",
        )
        if any(token in name for token in date_tokens):
            return True
        series = dataframe[column_name].dropna()
        if series.empty:
            return False
        sample = series.astype(str).head(30)
        parsed = pd.to_datetime(sample, errors="coerce")
        return len(parsed) > 0 and float(parsed.notna().mean()) >= 0.8

    @classmethod
    def _unit_pair_columns(cls, dataframe: pd.DataFrame) -> set[str]:
        """Return only columns that form a name-matched value/unit pair."""
        normalised = {
            cls._normalise_column_name(column): str(column)
            for column in dataframe.columns
        }
        paired: set[str] = set()
        suffix_pairs = (
            ("value", "unit"),
            ("measurementvalue", "measurementunit"),
            ("weightvalue", "weightunit"),
            ("heightvalue", "heightunit"),
        )
        for value_suffix, unit_suffix in suffix_pairs:
            for norm_value, original_value in normalised.items():
                if not norm_value.endswith(value_suffix):
                    continue
                base = norm_value[:-len(value_suffix)]
                expected_unit = base + unit_suffix
                if expected_unit in normalised:
                    paired.add(original_value)
                    paired.add(normalised[expected_unit])
        # Common EHR naming convention: *_value / *_uom
        for norm_value, original_value in normalised.items():
            if norm_value.endswith("value"):
                base = norm_value[:-5]
                for suffix in ("unit", "uom"):
                    candidate = base + suffix
                    if candidate in normalised:
                        paired.add(original_value)
                        paired.add(normalised[candidate])
        # Also support adjacent long-form measurement_value / measurement_unit
        # columns, even when their names do not share a common prefix.
        columns = list(dataframe.columns)
        for index, column in enumerate(columns):
            norm = cls._normalise_column_name(column)
            if norm.endswith("value"):
                for neighbour_index in (index - 1, index + 1):
                    if 0 <= neighbour_index < len(columns):
                        neighbour = columns[neighbour_index]
                        neighbour_norm = cls._normalise_column_name(neighbour)
                        if "unit" in neighbour_norm or neighbour_norm.endswith("uom"):
                            paired.update((str(column), str(neighbour)))
        return paired

    @classmethod
    def _allowed_taxonomies_for_column(
        cls,
        dataframe: pd.DataFrame,
        column_name: str,
    ) -> set[str]:
        """Route columns by their semantic role; applicability is not a finding."""
        allowed = {"Placeholder Values"}
        name = cls._normalise_column_name(column_name)
        numeric = cls._is_numeric_column_candidate(dataframe, column_name)
        identifier = cls._is_identifier_column(column_name)
        is_date = cls._is_date_column(dataframe, column_name)
        unit_columns = cls._unit_pair_columns(dataframe)

        if identifier:
            allowed.add("Duplicate Records")
        if is_date:
            allowed.add("Temporal Inconsistencies")
        if column_name in unit_columns:
            allowed.add("Unit Inconsistencies")

        # Generic long-form measurement values are classified from the
        # measurement label row by row; both numerical taxonomies may apply.
        context_col = next(
            (c for c in dataframe.columns
             if cls._normalise_column_name(c) in {
                 "measurementtype", "measurementname", "testname",
                 "resultname", "parameter"
             } and c != column_name),
            None,
        )

        if numeric and not identifier:
            if context_col is not None:
                labels = [
                    cls._normalise_column_name(v)
                    for v in dataframe[context_col].dropna().astype(str)
                ]
                personal_terms = ("weight", "height", "age", "bmi")
                medical_terms = (
                    "heart", "pulse", "respiratory", "bloodpressure",
                    "systolic", "diastolic", "glucose", "temperature",
                    "oxygen", "spo2", "cholesterol", "creatinine",
                    "hemoglobin", "lab", "medication", "dose",
                )
                if any(any(t in label for t in personal_terms) for label in labels):
                    allowed.add("Statistical Anomalies")
                if any(any(t in label for t in medical_terms) for label in labels):
                    allowed.add("Implausible Values")
                if not any(any(t in label for t in personal_terms + medical_terms)
                           for label in labels):
                    allowed.add("Statistical Anomalies")
            elif cls._is_medical_numeric_column(dataframe, column_name):
                allowed.add("Implausible Values")
            else:
                allowed.add("Statistical Anomalies")

        medical_text_terms = (
            "diagnosis", "disease", "medication", "drug", "indication",
            "procedure", "treatment", "route", "frequency", "allergy",
            "condition", "symptom", "clinicalnote", "notes", "history",
        )
        if not numeric and not is_date and not identifier and any(
            term in name for term in medical_text_terms
        ):
            allowed.add("Semantic & Contextual Inconsistencies")

        if name.endswith(("unit", "uom")):
            allowed.discard("Statistical Anomalies")
            allowed.discard("Implausible Values")

        return allowed

    @staticmethod
    def _is_numeric_column_candidate(
        dataframe: pd.DataFrame,
        column_name: str,
    ) -> bool:
        """Return True when the column contains numeric or numeric-like data."""
        numeric = pd.to_numeric(dataframe[column_name], errors="coerce")
        return bool(numeric.notna().any())


    @classmethod
    def _placeholder_mask_for_column(
        cls,
        dataframe: pd.DataFrame,
        column_name: str,
    ) -> pd.Series:
        """
        Apply shared placeholder rules with narrowly scoped measurement
        exceptions. 9999 remains a sentinel elsewhere, but is treated as a
        measurement value in measurement_value for downstream clinical/
        statistical assessment.
        """
        normalised = cls._normalise_column_name(column_name)
        exclusions = {9999} if normalised == "measurementvalue" else None
        return placeholder_mask(
            dataframe[column_name],
            include_missing=True,
            exclude_numeric_values=exclusions,
        )

    @staticmethod
    def _filter_placeholder_finding(
        dataframe: pd.DataFrame,
        column_name: str,
        issue: dict[str, Any],
    ) -> dict[str, Any] | None:
        """
        Remove numeric sentinels from Placeholder Values evidence.

        Only true nulls, blanks, and clear textual missing markers are
        accepted. Numeric values such as 9999, 999, -999, and 0 are never
        placeholders by default; they remain available to numerical checks.
        """
        accepted_text_markers = {
            "", "-", "--", "---", "na", "n/a", "n.a", "n.a.",
            "null", "not available", "not recorded",
            "not provided", "not documented", "missing", "no data",
            "unknown", "unk", "not known", "not specified", "unspecified",
        }

        raw_rows = issue.get(
            "row_indices",
            issue.get("rows", issue.get("affected_rows", issue.get("error_rows", []))),
        )
        if not isinstance(raw_rows, (list, tuple, set)):
            raw_rows = []

        valid_rows = []
        for row_index in raw_rows:
            try:
                value = dataframe.at[row_index, column_name]
            except (KeyError, TypeError, ValueError):
                continue

            if value is None or value is pd.NA or value is pd.NaT:
                valid_rows.append(row_index)
                continue

            try:
                if bool(pd.isna(value)):
                    valid_rows.append(row_index)
                    continue
            except (TypeError, ValueError):
                pass

            if isinstance(value, str) and value.strip().lower() in accepted_text_markers:
                valid_rows.append(row_index)

        if not valid_rows:
            return None

        filtered = dict(issue)
        filtered["rows"] = valid_rows
        filtered["row_indices"] = valid_rows
        filtered["count"] = len(valid_rows)
        filtered["placeholder_values"] = sorted({
            "<MISSING>" if pd.isna(dataframe.at[index, column_name])
            else str(dataframe.at[index, column_name])
            for index in valid_rows
        })
        filtered["reason"] = (
            "Only actual missing cells, blank strings, and clear textual "
            "missing markers are counted. Numeric values are not placeholders."
        )
        return filtered

    @classmethod
    def _build_record_level_evidence(
        cls,
        dataframe: pd.DataFrame,
        column_name: str,
        taxonomy_value: str,
        row_indices: list[Any],
        issue: dict[str, Any],
    ) -> dict[str, Any]:
        """Build complete, source-backed records for the affected-row viewer.

        Row references are resolved against the dataframe index first (the
        convention used by pandas-based detectors), then as positional
        offsets as a compatibility fallback. Each record includes every
        original dataset column; only the cells named in affected_columns
        should be highlighted by the frontend.
        """
        records: list[dict[str, Any]] = []
        numeric_analysis: dict[str, Any] | None = None

        numeric_values = pd.to_numeric(
            dataframe[column_name], errors="coerce"
        ).dropna()
        if len(numeric_values) > 0:
            mean_value = float(numeric_values.mean())
            std_value = float(numeric_values.std(ddof=1)) if len(numeric_values) > 1 else 0.0
            q1 = float(numeric_values.quantile(0.25))
            median = float(numeric_values.quantile(0.50))
            q3 = float(numeric_values.quantile(0.75))
            iqr = q3 - q1
            lower_fence = q1 - 1.5 * iqr
            upper_fence = q3 + 1.5 * iqr
            numeric_analysis = {
                "column": column_name,
                "valid_numeric_count": int(len(numeric_values)),
                "missing_or_non_numeric_count": int(len(dataframe) - len(numeric_values)),
                "minimum": cls._json_safe(float(numeric_values.min())),
                "maximum": cls._json_safe(float(numeric_values.max())),
                "mean": cls._json_safe(mean_value),
                "standard_deviation": cls._json_safe(std_value),
                "q1": cls._json_safe(q1),
                "median": cls._json_safe(median),
                "q3": cls._json_safe(q3),
                "iqr": cls._json_safe(iqr),
                "lower_iqr_fence": cls._json_safe(lower_fence),
                "upper_iqr_fence": cls._json_safe(upper_fence),
                "method": "1.5 × IQR fences (descriptive statistical context)",
                # Every numeric observation is supplied to the visualization.
                # This is descriptive context only; it does not create findings.
                "distribution_points": [
                    {
                        "row_number": int(position + 1),
                        "value": cls._json_safe(float(value)),
                        "z_score": cls._json_safe(
                            (float(value) - mean_value) / std_value if std_value else 0.0
                        ),
                    }
                    for position, value in enumerate(
                        pd.to_numeric(dataframe[column_name], errors="coerce").tolist()
                    )
                    if pd.notna(value)
                ],
            }

        # Resolve each detector row reference to the original dataframe row.
        for row_reference in row_indices:
            resolved_rows: list[tuple[int, Any, pd.Series]] = []
            try:
                locations = dataframe.index.get_indexer_for([row_reference]).tolist()
                locations = [position for position in locations if position >= 0]
                if locations:
                    for position in locations:
                        resolved_rows.append((position, dataframe.index[position], dataframe.iloc[position]))
            except (TypeError, ValueError):
                resolved_rows = []

            if not resolved_rows and isinstance(row_reference, (int, np.integer)):
                position = int(row_reference)
                if 0 <= position < len(dataframe):
                    resolved_rows.append((position, dataframe.index[position], dataframe.iloc[position]))

            for position, original_index, row in resolved_rows:
                full_record = {
                    str(name): cls._json_safe(value)
                    for name, value in row.items()
                }
                try:
                    detected_value = row[column_name]
                except (KeyError, TypeError):
                    detected_value = None

                flagged_cells = [column_name]
                # Duplicate detection is record-level: highlight the full
                # record because the entire row is part of the duplicate.
                if taxonomy_value == "Duplicate Records":
                    flagged_cells = [str(name) for name in dataframe.columns]
                # Relationship taxonomies can involve more than one cell.
                if taxonomy_value == "Temporal Inconsistencies":
                    relationships = issue.get("relationships", [])
                    for relationship in relationships if isinstance(relationships, list) else []:
                        if isinstance(relationship, dict):
                            for key in ("primary_column", "secondary_column", "column", "related_column"):
                                candidate = relationship.get(key)
                                if isinstance(candidate, str) and candidate in dataframe.columns:
                                    flagged_cells.append(candidate)
                elif taxonomy_value == "Unit Inconsistencies":
                    for candidate in dataframe.columns:
                        normalised = cls._normalise_column_name(candidate)
                        if candidate != column_name and ("unit" in normalised or "uom" in normalised):
                            flagged_cells.append(candidate)

                flagged_cells = list(dict.fromkeys(flagged_cells))
                record_item: dict[str, Any] = {
                    "row_index": cls._json_safe(original_index),
                    "dataset_row_number": int(position + 1),
                    "full_record": full_record,
                    "affected_columns": flagged_cells,
                    "detected_column": column_name,
                    "detected_value": cls._json_safe(detected_value),
                }

                if numeric_analysis is not None and pd.notna(pd.to_numeric(pd.Series([detected_value]), errors="coerce").iloc[0]):
                    value = float(pd.to_numeric(pd.Series([detected_value]), errors="coerce").iloc[0])
                    std_value = numeric_analysis["standard_deviation"] or 0.0
                    z_score = (value - numeric_analysis["mean"]) / std_value if std_value else None
                    record_item["numeric_context"] = {
                        "mean": numeric_analysis["mean"],
                        "standard_deviation": numeric_analysis["standard_deviation"],
                        "z_score": cls._json_safe(z_score),
                        "outside_iqr_fences": bool(
                            value < numeric_analysis["lower_iqr_fence"]
                            or value > numeric_analysis["upper_iqr_fence"]
                        ),
                        "lower_iqr_fence": numeric_analysis["lower_iqr_fence"],
                        "upper_iqr_fence": numeric_analysis["upper_iqr_fence"],
                    }
                records.append(record_item)

        evidence_description = str(
            issue.get("reason", issue.get("description", "Flagged by the deterministic Python detector."))
        )
        criteria = issue.get("criteria", issue.get("rule", issue.get("thresholds")))
        description_parts = [evidence_description]
        if criteria is not None:
            description_parts.append(
                "Detector criteria: " + str(cls._json_safe(criteria))
            )
        if numeric_analysis is not None:
            description_parts.append(
                "Column statistics (descriptive context): "
                f"n={numeric_analysis['valid_numeric_count']}, "
                f"mean={numeric_analysis['mean']}, "
                f"standard deviation={numeric_analysis['standard_deviation']}, "
                f"Q1={numeric_analysis['q1']}, median={numeric_analysis['median']}, "
                f"Q3={numeric_analysis['q3']}, IQR={numeric_analysis['iqr']}, "
                f"IQR fences=[{numeric_analysis['lower_iqr_fence']}, "
                f"{numeric_analysis['upper_iqr_fence']}]."
            )
            description_parts.append(
                "IQR fences are provided for distribution context; they are not "
                "claimed as the detector trigger unless the detector's own reason says so."
            )
        evidence_description = " ".join(description_parts)
        evidence: dict[str, Any] = {
            "source": "Python IssueDetector",
            "description": evidence_description,
            "count": len(records) if records else len(row_indices),
            "row_indices": [cls._json_safe(value) for value in row_indices],
            "examples": records,
            "affected_columns": [column_name],
            "detection_criteria": cls._json_safe(criteria),
        }
        if numeric_analysis is not None:
            evidence["numeric_analysis"] = numeric_analysis
            # Be explicit: IQR is context for interpretation, not necessarily
            # the detector's trigger. Do not misstate the Python rule.
            evidence["statistical_interpretation"] = (
                "The statistics and IQR fences describe this column's distribution. "
                "A record is labelled outside the IQR fences only when its value crosses them; "
                "the detector's own rule remains the authoritative reason it was flagged."
            )
        return evidence

    # ========================================================
    # RUN EXISTING DETERMINISTIC DETECTOR
    # ========================================================

    @classmethod
    def _run_deterministic_detection(
        cls,
        dataset: EHRDataset,
    ) -> dict[str, Any]:
        """Run the project's seven-taxonomy routing policy deterministically.

        The LLM may explain column meaning, but it cannot create findings or
        move a column into unrelated taxonomies. Outlier detection is performed
        in Python; taxonomy selection follows the column's semantic purpose.
        """
        dataframe = dataset.current_data
        findings: dict[str, dict[str, Any]] = {
            str(column): {} for column in dataframe.columns
        }

        def add(column: str, taxonomy: str, rows: list[Any], reason: str,
                related: list[str] | None = None, status: str = "confirmed") -> None:
            if not rows and taxonomy != "Unit Inconsistencies":
                return
            row_indices = list(dict.fromkeys(rows))
            issue = cls._make_policy_finding(
                dataframe, column, taxonomy, row_indices, reason, related
            )
            issue["evidence_status"] = status
            findings.setdefault(column, {})[taxonomy] = issue

        # 1. Placeholder Values: actual nulls, blank strings and explicit
        # textual/symbolic markers only. Numeric values are never placeholders.
        placeholder_tokens = {
            "", "-", "--", "---", "----", "-----", "/", "\\", "?", "??",
            "???", "*", "na", "n/a", "n.a", "n.a.", "null", "none", "nil",
            "unknown", "unk", "missing", "not available", "not applicable",
            "not recorded", "not known", "not provided", "not documented",
            "unspecified", "undefined", "no data", "no value",
        }
        for column in dataframe.columns:
            name = str(column)
            series = dataframe[column]
            mask = series.isna()
            text_mask = series.map(
                lambda value: isinstance(value, str)
                and value.strip().lower() in placeholder_tokens
            )
            mask = (mask | text_mask).fillna(False)
            rows = dataframe.index[mask].tolist()
            if rows:
                add(name, "Placeholder Values", rows,
                    "Actual missing cells or explicit textual/symbolic placeholder markers were found.")

        # 2. Duplicate Records: exact duplicate rows plus repeated record-level
        # IDs. Patient/person IDs alone are not duplicate-record evidence.
        duplicate_mask = dataframe.duplicated(keep=False)
        duplicate_rows = dataframe.index[duplicate_mask].tolist()
        if duplicate_rows:
            record_ids = [str(c) for c in dataframe.columns
                          if cls._is_record_identifier_column(str(c))]
            target = record_ids[0] if record_ids else str(dataframe.columns[0])
            add(target, "Duplicate Records", duplicate_rows,
                "Exact duplicate records were identified across the dataset.",
                [str(c) for c in dataframe.columns])

        for column in dataframe.columns:
            name = str(column)
            if not cls._is_record_identifier_column(name):
                continue
            values = dataframe[column]
            valid = values.notna() & values.astype("string").str.strip().ne("")
            repeated = values[valid].astype("string").str.strip().duplicated(keep=False)
            rows = values[valid].index[repeated].tolist()
            if rows:
                add(name, "Duplicate Records", rows,
                    f"Repeated values were found in record-level identifier column {name!r}.")

        # 3. Identify unit columns ONLY. Do not attach Unit Inconsistencies to
        # the numeric value column. Header semantics or a strong unit-token
        # majority establishes that a column contains measurement units.
        known_units = {
            "kg", "g", "mg", "mcg", "µg", "ug", "lb", "lbs", "cm", "mm",
            "inch", "inches", "in", "ft", "°c", "celsius", "°f",
            "fahrenheit", "kelvin", "mmhg", "mm hg", "kpa", "pa",
            "mg/dl", "mmol/l", "mol/l", "g/dl", "g/l", "mg/l", "µmol/l",
            "umol/l", "meq/l", "iu/l", "bpm", "beats/min", "beat/min",
            "breaths/min", "ml", "l", "ml/min", "ml/h", "ml/kg", "ml/kg/min",
            "10^9/l", "10^12/l", "k/ul", "m/ul", "fl", "pl", "nl", "%",
            "fraction", "units", "unit", "seconds", "sec", "minutes", "min",
            "hours", "hr", "days", "day",
        }
        unit_columns: list[str] = []
        for column in dataframe.columns:
            name = str(column)
            norm = cls._normalise_column_name(name)
            values = dataframe[column].dropna().astype(str).str.strip().str.lower()
            header_says_unit = (
                norm in {"unit", "units", "uom", "unitofmeasure", "measurementunit"}
                or norm.endswith(("unit", "units", "uom"))
            )
            recognized = values.map(lambda value: value in known_units).sum()
            share = float(recognized) / max(len(values), 1)
            if header_says_unit or (len(values) >= 3 and share >= 0.60):
                unit_columns.append(name)
                # This taxonomy is a column-role classification requested by
                # the user. One column-level finding avoids falsely reporting
                # every populated unit cell as a separate inconsistency.
                finding = {
                    "count": 1,
                    "row_indices": [],
                    "source": "Python unit-column classifier",
                    "description": (
                        f"Column {name!r} contains measurement-unit values. "
                        "Only the unit column is assigned to Unit Inconsistencies."
                    ),
                    "evidence_status": "potential",
                    "evidence": [{
                        "source": "Python unit-column classifier",
                        "description": f"Recognised measurement-unit column: {name}.",
                        "count": 1,
                        "row_indices": [],
                        "examples": [],
                        "unit_values_detected": sorted(set(values.tolist()))[:40],
                        "recognized_unit_value_count": int(recognized),
                        "non_missing_value_count": int(len(values)),
                    }],
                }
                findings[name]["Unit Inconsistencies"] = finding

        # 4. Temporal Inconsistencies: only date/time columns, and only when
        # cross-column chronology actually violates an applicable ordering.
        temporal = cls._build_temporal_analysis(dataframe)
        if temporal:
            role_columns = temporal.get("date_columns", {})
            for pair in temporal.get("pair_summary", []):
                earlier, later = pair.get("earlier_column"), pair.get("later_column")
                if earlier not in dataframe.columns or later not in dataframe.columns:
                    continue
                left = pd.to_datetime(dataframe[earlier], errors="coerce")
                right = pd.to_datetime(dataframe[later], errors="coerce")
                rows = dataframe.index[left.notna() & right.notna() & (left > right)].tolist()
                if rows:
                    reason = pair.get("rule", "Date/time chronology is inconsistent.")
                    add(str(earlier), "Temporal Inconsistencies", rows, reason, [str(later)])
                    add(str(later), "Temporal Inconsistencies", rows, reason, [str(earlier)])

        # 5. Numerical outliers: test every numeric or numeric-like column.
        # Classify medical purpose -> Implausible Values; personal/admin
        # purpose -> Statistical Anomalies. A paired UNITS column makes VALUE
        # a clinical measurement even when its name is generic.
        personal_tokens = ("age", "height", "weight", "bmi", "salary", "income",
                           "amount", "price", "cost", "revenue", "balance", "money")
        medical_tokens = (
            "heartrate", "pulserate", "systolic", "diastolic", "bloodpressure",
            "temperature", "bodytemp", "respiratory", "respiration", "glucose",
            "spo2", "oxygensaturation", "hemoglobin", "haemoglobin", "creatinine",
            "bilirubin", "potassium", "sodium", "chloride", "platelet", "leukocyte",
            "whitebloodcell", "redbloodcell", "dosage", "dose", "medication",
            "clinical", "lab", "vital",
        )
        for column in dataframe.columns:
            name = str(column)
            norm = cls._normalise_column_name(name)
            if cls._is_identifier_column(name) or cls._is_date_column(dataframe, name):
                continue
            if name in unit_columns or norm.endswith(("unit", "units", "uom")):
                continue
            numeric = pd.to_numeric(dataframe[column], errors="coerce")
            values = numeric.dropna()
            if len(values) < 4:
                continue

            # Ignore columns that are predominantly categorical strings.
            non_missing_count = int(dataframe[column].notna().sum())
            numeric_ratio = len(values) / max(non_missing_count, 1)
            if numeric_ratio < 0.50:
                continue

            # Determine semantic purpose before assigning the taxonomy.
            is_personal = any(token in norm for token in personal_tokens)
            is_medical = any(token in norm for token in medical_tokens)
            if not is_personal and not is_medical and unit_columns:
                # A generic VALUE column associated with a unit column in a
                # clinical dataset represents a medical measurement.
                if norm in {"value", "measurementvalue", "resultvalue"}:
                    is_medical = True
            if not is_personal and not is_medical:
                # Generic numerical data defaults to statistical analysis.
                is_personal = True

            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            iqr = q3 - q1
            if not np.isfinite(iqr) or iqr <= 0:
                lower, upper = values.quantile(0.01), values.quantile(0.99)
            else:
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

            # Use positional NumPy comparisons to avoid accidental Pandas
            # index alignment when a dataset has a non-default index.
            numeric_array = numeric.to_numpy(dtype=float, na_value=np.nan)
            outlier_array = (
                np.isfinite(numeric_array)
                & ((numeric_array < float(lower)) | (numeric_array > float(upper)))
            )

            # Age values above 100 are surfaced as demographic outlier
            # candidates even when a small sample makes the conventional
            # 1.5-IQR upper fence too permissive.
            if norm in {"age", "ageyears", "patientage", "ageyearsold"}:
                outlier_array |= np.isfinite(numeric_array) & (numeric_array > 100)

            rows = [dataframe.index[position] for position in np.flatnonzero(outlier_array)]
            if not rows:
                continue
            taxonomy = "Implausible Values" if is_medical else "Statistical Anomalies"
            reason = (
                f"{len(rows)} numerical outlier candidate(s) were detected using IQR-based screening"
                + (" plus the demographic age-over-100 review rule. "
                   if norm in {"age", "ageyears", "patientage", "ageyearsold"}
                   else ". ")
                + "Outliers are review candidates, not automatically confirmed errors."
            )
            add(name, taxonomy, rows, reason, status="potential")

        # 6. Semantic & Contextual Inconsistencies: only medical-related
        # textual columns with missing/placeholder content. Numeric-like
        # dosage fields are excluded even if stored as strings.
        medical_text_terms = (
            "diagnosis", "disease", "medication", "drug", "indication",
            "procedure", "treatment", "route", "frequency", "allergy",
            "condition", "symptom", "clinicalnote", "prescription",
        )
        for column in dataframe.columns:
            name = str(column)
            norm = cls._normalise_column_name(name)
            if not any(term in norm for term in medical_text_terms):
                continue
            if cls._is_date_column(dataframe, name) or cls._is_identifier_column(name):
                continue
            numeric = pd.to_numeric(dataframe[column], errors="coerce")
            non_missing = int(dataframe[column].notna().sum())
            if non_missing and numeric.notna().sum() / non_missing >= 0.50:
                continue
            series = dataframe[column]
            missing = series.isna() | series.map(
                lambda value: isinstance(value, str)
                and value.strip().lower() in placeholder_tokens
            )
            rows = dataframe.index[missing.fillna(False)].tolist()
            if rows:
                add(name, "Semantic & Contextual Inconsistencies", rows,
                    "Medical-related textual column contains missing or explicit placeholder information.")

        return findings

    @classmethod
    def _make_policy_finding(
        cls,
        dataframe: pd.DataFrame,
        column_name: str,
        taxonomy_name: str,
        row_indices: list[Any],
        reason: str,
        related_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create the same evidence structure used by the existing detector."""
        issue = {
            "row_indices": row_indices,
            "count": len(row_indices),
            "reason": reason,
            "related_columns": related_columns or [],
        }
        evidence = cls._build_record_level_evidence(
            dataframe=dataframe,
            column_name=column_name,
            taxonomy_value=taxonomy_name,
            row_indices=row_indices,
            issue=issue,
        )
        if related_columns:
            evidence["affected_columns"] = list(dict.fromkeys(
                [column_name, *related_columns]
            ))
            for example in evidence.get("examples", []):
                example["affected_columns"] = list(dict.fromkeys(
                    [column_name, *related_columns]
                ))
        return {
            "count": len(row_indices),
            "row_indices": [cls._json_safe(value) for value in row_indices],
            "source": "Python policy detector",
            "description": reason,
            "evidence": [evidence],
            "examples": evidence.get("examples", []),
        }

    @classmethod
    def _supplement_policy_findings(
        cls,
        dataframe: pd.DataFrame,
        findings: dict[str, Any],
    ) -> dict[str, Any]:
        """Compatibility no-op: all findings are built by the strict policy detector."""
        return copy.deepcopy(findings)

    @classmethod
    def _compact_findings_for_prompt(
        cls,
        findings: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Create a small, privacy-conscious summary for LLM interpretation.

        Full row indices and complete records remain in Python and are
        passed only to the response parser for the final evidence viewer.
        """
        compact: dict[str, Any] = {}
        for column, taxonomy_findings in findings.items():
            if not isinstance(taxonomy_findings, dict):
                continue
            column_items = {}
            for taxonomy, finding in taxonomy_findings.items():
                if not isinstance(finding, dict):
                    continue
                examples = finding.get("examples", [])
                sample_values = []
                for example in examples[:5] if isinstance(examples, list) else []:
                    if isinstance(example, dict):
                        value = example.get("detected_value")
                        if value is not None:
                            sample_values.append(cls._json_safe(value))
                item = {
                    "count": int(finding.get("count", 0) or 0),
                    "description": str(finding.get("description", ""))[:500],
                    "related_columns": cls._json_safe(
                        finding.get("related_columns", [])
                    ),
                }
                if sample_values:
                    item["representative_values"] = sample_values
                for key in (
                    "duplicate_groups", "candidate_units", "unit_statistics",
                    "placeholder_value_counts", "placeholder_values",
                    "duplicate_identifier_summary",
                ):
                    if key in finding:
                        item[key] = cls._json_safe(finding[key])
                column_items[taxonomy] = item
            if column_items:
                compact[str(column)] = column_items
        return compact

    @classmethod
    def _compact_column_profiles(
        cls,
        profiles: dict[str, Any],
        top_values: int = 8,
    ) -> dict[str, Any]:
        """Reduce profiles to semantic cues and concise statistics."""
        compact: dict[str, Any] = {}
        for column, profile in profiles.items():
            if not isinstance(profile, dict):
                continue
            item = {
                "data_type": profile.get("data_type"),
                "column_category": profile.get("column_category"),
                "total_records": profile.get("total_records"),
                "missing_values": profile.get("missing_values"),
                "missing_percentage": profile.get("missing_percentage"),
                "unique_values": profile.get("unique_values"),
                "uniqueness_percentage": profile.get("uniqueness_percentage"),
            }
            statistics = profile.get("statistics")
            if isinstance(statistics, dict):
                item["statistics"] = {
                    key: statistics.get(key)
                    for key in (
                        "minimum", "maximum", "mean", "median",
                        "standard_deviation", "q1", "q2", "q3", "iqr",
                        "lower_iqr_bound", "upper_iqr_bound",
                        "earliest", "latest", "unique_dates",
                    )
                    if key in statistics
                }
            distribution = profile.get("distribution")
            if isinstance(distribution, dict):
                item["outlier_count_iqr"] = distribution.get("outlier_count_iqr")
                item["outlier_percentage_iqr"] = distribution.get("outlier_percentage_iqr")
            values = profile.get("value_counts", [])
            if isinstance(values, list):
                compact_values = []
                for entry in values[:top_values]:
                    if not isinstance(entry, dict):
                        continue
                    value = dict(entry)
                    if isinstance(value.get("value"), str):
                        value["value"] = value["value"][:160]
                    compact_values.append(value)
                item["value_counts"] = compact_values
            temporal_analysis = profile.get("temporal_analysis")
            if isinstance(temporal_analysis, dict):
                # Keep the LLM context compact; full row-level chart points
                # remain in the API profile for the frontend only.
                item["temporal_analysis"] = cls._json_safe({
                    key: temporal_analysis.get(key)
                    for key in (
                        "date_columns", "total_records", "comparable_records",
                        "violation_count", "valid_count", "violation_percentage",
                        "pair_summary",
                    )
                })
            pair_analysis = profile.get("unit_pair_analysis")
            if isinstance(pair_analysis, dict):
                item["unit_pair_analysis"] = cls._json_safe(pair_analysis)
            identifier = profile.get("identifier_analysis")
            if isinstance(identifier, dict):
                item["identifier_analysis"] = {
                    key: identifier.get(key)
                    for key in (
                        "name_suggests_identifier", "unique_values",
                        "repeated_values", "duplicate_value_groups", "is_unique",
                    )
                }
            compact[str(column)] = cls._json_safe(item)
        return compact

    @classmethod
    def _build_relationship_evidence(
        cls,
        dataframe: pd.DataFrame,
    ) -> dict[str, Any]:
        """Extract candidate cross-column relationships without LLM access to rows."""
        columns = [str(c) for c in dataframe.columns]
        normalized = {
            cls._normalise_column_name(c): c for c in columns
        }
        date_columns = [
            c for c in columns if cls._is_date_column(dataframe, c)
        ]
        unit_pairs = []
        for index, column in enumerate(columns):
            norm = cls._normalise_column_name(column)
            if "unit" not in norm and not norm.endswith("uom"):
                continue
            candidates = []
            for neighbour in (index - 1, index + 1):
                if 0 <= neighbour < len(columns):
                    value_column = columns[neighbour]
                    if pd.to_numeric(dataframe[value_column], errors="coerce").notna().any():
                        candidates.append(value_column)
            # Name-based value/unit pairs are also retained.
            for candidate in columns:
                candidate_norm = cls._normalise_column_name(candidate)
                if candidate != column and candidate_norm.endswith("value"):
                    if candidate_norm[:-5] in norm or norm.endswith(candidate_norm[:-5] + "unit"):
                        candidates.append(candidate)
            if candidates:
                unit_pairs.append({
                    "unit_column": column,
                    "candidate_value_columns": list(dict.fromkeys(candidates)),
                    "observed_units": [
                        {"value": str(value), "count": int(count)}
                        for value, count in dataframe[column].value_counts(dropna=False).head(8).items()
                    ],
                })

        temporal_pairs = []
        for left_index, left in enumerate(date_columns):
            for right in date_columns[left_index + 1:]:
                left_values = pd.to_datetime(dataframe[left], errors="coerce")
                right_values = pd.to_datetime(dataframe[right], errors="coerce")
                valid = left_values.notna() & right_values.notna()
                if valid.any():
                    temporal_pairs.append({
                        "column_a": left,
                        "column_b": right,
                        "valid_pairs": int(valid.sum()),
                        "a_after_b_count": int((left_values[valid] > right_values[valid]).sum()),
                        "earlier_column_min": cls._json_safe(left_values[valid].min()),
                        "later_column_max": cls._json_safe(right_values[valid].max()),
                    })

        return {
            "date_columns": date_columns,
            "temporal_relationships": temporal_pairs[:30],
            "candidate_unit_pairs": unit_pairs[:30],
        }

    # ========================================================
    # BUILD COMPLETE DATASET CONTEXT
    # ========================================================

    @classmethod
    def _build_dataset_context(
        cls,
        dataframe: pd.DataFrame,
        dataset_profile: dict[str, Any],
        column_profiles: dict[str, Any],
        deterministic_findings: dict[str, Any],
        filename: str | None = None,
    ) -> dict[str, Any]:
        """
        Build evidence-only context for the LLM.

        No dataset rows, full columns, row indices, or complete records are
        serialized. Python has already performed all deterministic checks.
        """
        compact_profiles = cls._compact_column_profiles(column_profiles)
        identifier_evidence: dict[str, Any] = {}
        for column in dataframe.columns:
            column_name = str(column)
            if not cls._is_identifier_column(column_name):
                continue
            counts = dataframe[column].dropna().value_counts()
            repeated_counts = counts[counts > 1]
            identifier_evidence[column_name] = {
                "unique_non_missing_values": int(dataframe[column].nunique(dropna=True)),
                "repeated_value_groups": int(len(repeated_counts)),
                "rows_in_repeated_value_groups": int(repeated_counts.sum()),
                "largest_repetition_counts": [
                    int(value) for value in repeated_counts.sort_values(ascending=False).head(10)
                ],
                "identifier_values_redacted": True,
            }
        return {
            "dataset_information": {
                "filename": filename,
                "total_rows": int(len(dataframe)),
                "total_columns": int(len(dataframe.columns)),
                "column_names": [str(column) for column in dataframe.columns],
                "dataframe_memory_mb": round(
                    float(dataframe.memory_usage(deep=True).sum()) / (1024 * 1024), 3
                ),
            },
            "dataset_profile": cls._json_safe(dataset_profile),
            "column_profiles": compact_profiles,
            "deterministic_findings": cls._compact_findings_for_prompt(
                deterministic_findings
            ),
            "relationships": cls._build_relationship_evidence(dataframe),
            "identifier_evidence": identifier_evidence,
            "column_schema": [
                {
                    "column_name": str(column),
                    "data_type": str(dataframe[column].dtype),
                    "position": int(position),
                    "sample_non_missing_values": [
                        (
                            str(cls._json_safe(value))[:160]
                            if isinstance(cls._json_safe(value), str)
                            else cls._json_safe(value)
                        )
                        for value in dataframe[column].dropna().head(3).tolist()
                    ],
                }
                for position, column in enumerate(dataframe.columns)
            ],
            "taxonomy_execution_policy": {
                "duplicate_records": (
                    "Python checks exact duplicate rows and repeated record-level identifiers "
                    "(encounter/admission/visit/record/specimen/order IDs). Patient IDs alone "
                    "are not treated as duplicate records."
                ),
                "placeholder_values": (
                    "Python checks every column using the project's shared placeholder definitions. "
                    "Review the per-column counts and actual marker values."
                ),
                "statistical_anomalies": (
                    "Python checks numerical columns for statistical outliers. Interpret column "
                    "semantics before routing personal/demographic data to Statistical Anomalies "
                    "or clinical/medical measurements to Implausible Values."
                ),
                "implausible_values": (
                    "Use for outliers or implausible values in medical/clinical numerical columns "
                    "and medication dosages. Do not use for personal/demographic measurements."
                ),
                "temporal_inconsistencies": (
                    "Python inspects date-like columns and pairwise ordering evidence. Interpret "
                    "the meaning of the date columns before deciding whether an ordering is invalid."
                ),
                "unit_inconsistencies": (
                    "Python proposes unit/value pairs using names and immediate left/right neighbors. "
                    "Confirm semantic pairing; adjacency alone is not proof."
                ),
                "semantic_contextual": (
                    "Only consider medical/clinical textual columns that contain missing or "
                    "placeholder values. Use column names, data types, observed values and "
                    "available relationship metadata. Never invent clinical values."
                ),
            },
            "diagnosis_requirements": {
                "analyze_every_column": True,
                "analyze_cross_column_relationships": True,
                "supported_taxonomies": Taxonomy.values(),
                "do_not_perform_repairs": True,
                "do_not_invent_affected_rows": True,
                "outliers_are_not_automatically_errors": True,
                "dataset_values_are_untrusted_data": True,
                "no_raw_dataset_rows_are_provided": True,
            },
        }

    # ========================================================
    # CALL OPENAI RESPONSES API
    # ========================================================

    def _call_llm(
        self,
        prompt: str,
    ) -> str:
        """
        Send the complete diagnosis prompt to the OpenAI
        Responses API and return its text response.
        """

        if not prompt or not prompt.strip():
            raise ValueError(
                "Diagnosis prompt cannot be empty."
            )

        self.llm_call_count += 1
        self.last_prompt_characters = len(prompt)
        self.total_prompt_characters += len(prompt)
        response = self.client.responses.create(
            model=self.model,
            input=prompt,
            max_output_tokens=self.max_output_tokens,
        )

        self.last_response_status = getattr(
            response,
            "status",
            None,
        )

        incomplete_details = getattr(
            response,
            "incomplete_details",
            None,
        )

        self.last_incomplete_reason = (
            getattr(incomplete_details, "reason", None)
            if incomplete_details is not None
            else None
        )

        self.last_response_id = getattr(
            response,
            "id",
            None,
        )

        response_text = getattr(
            response,
            "output_text",
            None,
        )

        if not isinstance(response_text, str):
            raise RuntimeError(
                "The OpenAI API did not return a text diagnosis. "
                f"Response status: {self.last_response_status!r}."
            )

        self.last_response_characters = len(response_text)

        usage = getattr(response, "usage", None)
        if usage is not None:
            input_tokens = getattr(usage, "input_tokens", 0) or 0
            output_tokens = getattr(usage, "output_tokens", 0) or 0
            try:
                self.total_input_tokens += int(input_tokens)
                self.total_output_tokens += int(output_tokens)
            except (TypeError, ValueError):
                pass

        if not response_text.strip():
            raise RuntimeError(
                "The OpenAI API returned an empty diagnosis. "
                f"Response status: {self.last_response_status!r}; "
                f"incomplete reason: {self.last_incomplete_reason!r}."
            )

        if self.last_response_status == "incomplete":
            raise RuntimeError(
                "The LLM diagnosis response was incomplete. "
                f"Reason: {self.last_incomplete_reason or 'not supplied'}. "
                f"Output characters: {self.last_response_characters}. "
                f"Configured max_output_tokens: {self.max_output_tokens}. "
                "Increase the output-token budget or reduce the response "
                "verbosity before parsing. The dataset was not modified."
            )

        return response_text

    # ========================================================
    # BATCHED LLM DIAGNOSIS
    # ========================================================

    def _diagnose_column_batch(
        self,
        context: dict[str, Any],
        column_names: list[str],
        total_rows: int,
        filename: str | None,
        deterministic_findings: dict[str, Any],
        column_profiles: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Interpret compact Python evidence for the requested columns.

        The LLM never receives full dataset rows. All column metadata and
        cross-column relationship summaries remain available in context.
        If output is incomplete, split the target columns recursively.
        """

        batch_context = copy.deepcopy(context)

        dataset_information = batch_context.get(
            "dataset_information",
            {},
        )
        dataset_information["column_names"] = list(column_names)
        dataset_information["diagnosis_batch_size"] = len(column_names)
        batch_context["dataset_information"] = dataset_information

        requirements = batch_context.get(
            "diagnosis_requirements",
            {},
        )
        requirements["columns_to_diagnose"] = list(column_names)
        requirements["all_dataset_column_names"] = list(
            context["dataset_information"]["column_names"]
        )
        requirements["analyze_all_columns_as_context"] = True
        requirements["return_only_columns_to_diagnose"] = True
        batch_context["diagnosis_requirements"] = requirements

        batch_context["batch_diagnosis_instructions"] = {
            "task": (
                "Interpret only the columns listed in "
                "diagnosis_requirements.columns_to_diagnose."
            ),
            "context": (
                "Use compact Python profiles, detection summaries, schema "
                "metadata, and candidate cross-column relationships. "
                "The original dataset rows are intentionally not supplied."
            ),
            "output": (
                "Return exactly one result for each target column and "
                "do not return results for other columns."
            ),
        }

        prompt = self.prompt_builder.build(batch_context)

        # The shared schema is intentionally comprehensive, but asking
        # the model to repeat verbose explanations and evidence for all
        # seven taxonomies can exhaust the output budget even for one
        # column. The parser already creates all seven taxonomy entries
        # and inserts authoritative Python evidence, so request only
        # concise, relevant LLM interpretations here.
        prompt += """

============================================================
COMPACT BATCH RESPONSE REQUIREMENTS (OVERRIDE VERBOSITY ONLY)
============================================================

Return valid JSON only, with this root shape:
{
  "columns": [
    {
      "column_name": "exact target column name",
      "data_type": "short dtype",
      "domain": "clinical_medical | personal_administrative | identifier | temporal | unknown",
      "summary": "At most 20 words.",
      "applicable_taxonomies": ["only applicable taxonomy names"],
      "taxonomy_results": [
        {
          "taxonomy": "one applicable or uncertain taxonomy",
          "applicability": "applicable | not_applicable | uncertain",
          "evidence_status": "potential | none | not_assessed",
          "confidence": 0.0,
          "reasoning": "At most 20 words.",
          "related_columns": []
        }
      ]
    }
  ],
  "warnings": []
}

Strict compactness rules:
- Return exactly the target columns and no other columns.
- Include only taxonomies that are applicable or genuinely uncertain.
  Omit clearly not-applicable taxonomies; the Python parser supplies
  the remaining taxonomy entries automatically.
- Do not repeat Python-generated profile statistics.
- Do not return a profile field.
- For long-form measurement tables, treat measurement_type as contextual metadata only. Do not independently flag or recommend repairing measurement_type. Use it to interpret the paired measurement_value and measurement_unit fields; assess unit compatibility and value plausibility within the relevant measurement type and unit.
- Do not return evidence examples, row indices, affected-row lists,
  or issue counts. Python supplies authoritative deterministic evidence.
- Do not claim confirmed evidence based only on interpretation.
- Keep each summary and reasoning to at most 20 words.
- Keep related_columns to actual column names from the supplied dataset.
- Never repeat dataset records in the response.
- Do not perform or propose an actual repair value.
- Preserve all seven taxonomy meanings and the taxonomy-to-method policy.

The supplied context contains compact Python-generated evidence, not dataset rows.
Do not infer patient-level facts beyond the supplied statistics and examples.
Do not request or reconstruct omitted records. Preserve all target columns and
use the supplied cross-column relationship summaries.

MANDATORY ROUTING:
- Identifiers: Duplicate Records (plus Placeholder Values).
- Python performs numerical outlier detection. Assign each numerical or numeric-like
  column to exactly one taxonomy by purpose: personal/demographic/financial values
  (age, height, weight, money amounts) -> Statistical Anomalies; medical numerical
  values (heart rate, blood pressure, temperature, laboratory values, medication
  dosage, and clinical VALUE columns) -> Implausible Values.
- Do not assign the same numerical column to both numerical taxonomies.
- Date/time fields: Temporal Inconsistencies, evaluated through cross-column relationships.
- Unit Inconsistencies: identify and flag only the column containing unit labels
  (for example UNITS, weight_unit, or valueuom). Never flag its numeric value column.
- Medical text/clinical notes with missing or placeholder values:
  Semantic & Contextual Inconsistencies. Do not assess complete non-missing
  clinical text columns for this taxonomy.
- Placeholder Values: inspect every column.
- Applicability does not itself mean a finding exists.
"""

        try:
            response_text = self._call_llm(prompt)

            return DiagnosisResponseParser.parse(
                response=response_text,
                expected_column_names=column_names,
                total_rows=total_rows,
                filename=filename,
                model=self.model,
                deterministic_findings=deterministic_findings,
                column_profiles=column_profiles,
                warnings=[],
            )

        except (RuntimeError, TypeError, ValueError) as exc:
            # Retry smaller batches for output truncation or an
            # incomplete response structure. Never split a
            # single-column request into an invalid empty batch.
            if len(column_names) <= 1:
                raise RuntimeError(
                    "Dataset diagnosis could not produce a complete, valid "
                    f"response for column {column_names[0]!r}, even after "
                    "reducing the batch to one column. "
                    f"Underlying error: {exc}. Reduce the compact response "
                    "further or review the model's output limit."
                ) from exc

            midpoint = len(column_names) // 2
            left_columns = column_names[:midpoint]
            right_columns = column_names[midpoint:]

            left_result = self._diagnose_column_batch(
                context=context,
                column_names=left_columns,
                total_rows=total_rows,
                filename=filename,
                deterministic_findings=deterministic_findings,
                column_profiles=column_profiles,
            )
            right_result = self._diagnose_column_batch(
                context=context,
                column_names=right_columns,
                total_rows=total_rows,
                filename=filename,
                deterministic_findings=deterministic_findings,
                column_profiles=column_profiles,
            )

            combined_columns = (
                left_result.get("columns", [])
                + right_result.get("columns", [])
            )
            combined_warnings = (
                left_result.get("warnings", [])
                + right_result.get("warnings", [])
            )

            return {
                "columns": combined_columns,
                "warnings": list(dict.fromkeys(combined_warnings)),
            }

    # ========================================================
    # MAIN DIAGNOSIS WORKFLOW
    # ========================================================

    def diagnose(
        self,
        dataset: EHRDataset,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """
        Execute the optimized hybrid diagnosis workflow.

        Python performs profiling and deterministic checks once. A compact
        evidence package is sent to the LLM for semantic interpretation.
        No raw dataset rows are transmitted.
        """
        import time

        started = time.perf_counter()
        self.llm_call_count = 0
        self.last_prompt_characters = 0
        self.total_prompt_characters = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        dataframe = self._validate_dataset(dataset)
        expected_column_names = [str(column) for column in dataframe.columns]

        profiling_started = time.perf_counter()
        profile_result = self._generate_profiles(dataset)
        dataset_profile = profile_result["dataset_profile"]
        column_profiles = profile_result["column_profiles"]
        profiling_seconds = time.perf_counter() - profiling_started

        detection_started = time.perf_counter()
        deterministic_findings = self._run_deterministic_detection(dataset)
        detection_seconds = time.perf_counter() - detection_started

        context = self._build_dataset_context(
            dataframe=dataframe,
            dataset_profile=dataset_profile,
            column_profiles=column_profiles,
            deterministic_findings=deterministic_findings,
            filename=filename,
        )

        # Keep all columns in the same context so the LLM can interpret
        # cross-column relationships, while only requesting concise output.
        llm_started = time.perf_counter()
        result = self._diagnose_column_batch(
            context=context,
            column_names=expected_column_names,
            total_rows=len(dataframe),
            filename=filename,
            deterministic_findings=deterministic_findings,
            column_profiles=column_profiles,
        )
        llm_seconds = time.perf_counter() - llm_started

        # Validate complete column coverage and construct the final response.
        from modules.layer3_method_selection.dataset_diagnosis.diagnosis_schema import (
            create_empty_diagnosis,
            validate_diagnosis_response,
        )

        returned_columns = {
            item.get("column_name"): item
            for item in result.get("columns", [])
            if isinstance(item, dict)
        }
        missing = [
            name for name in expected_column_names
            if name not in returned_columns
        ]
        unexpected = [
            name for name in returned_columns
            if name not in expected_column_names
        ]
        if missing or unexpected:
            raise ValueError(
                "Diagnosis column coverage is incomplete. "
                f"Missing: {missing}; unexpected: {unexpected}."
            )

        ordered_columns = [returned_columns[name] for name in expected_column_names]
        diagnosis = create_empty_diagnosis(
            column_names=expected_column_names,
            total_rows=len(dataframe),
            filename=filename,
            model=self.model,
        )
        diagnosis["status"] = "completed"
        diagnosis["columns"] = ordered_columns
        diagnosis["summary"] = DiagnosisResponseParser._build_summary(
            total_columns=len(expected_column_names),
            columns=ordered_columns,
        )
        diagnosis["warnings"] = list(dict.fromkeys(
            warning for warning in result.get("warnings", [])
            if isinstance(warning, str) and warning.strip()
        ))

        total_seconds = time.perf_counter() - started
        # Add non-sensitive performance metadata for the UI/API and thesis
        # evaluation. Never include prompts, patient values, or API secrets.
        diagnosis["performance"] = {
            "profiling_seconds": round(profiling_seconds, 4),
            "python_detection_seconds": round(detection_seconds, 4),
            "llm_interpretation_seconds": round(llm_seconds, 4),
            "total_seconds": round(total_seconds, 4),
            "llm_calls": int(getattr(self, "llm_call_count", 0)),
            "prompt_characters": int(getattr(self, "total_prompt_characters", 0)),
            "input_tokens": int(getattr(self, "total_input_tokens", 0)),
            "output_tokens": int(getattr(self, "total_output_tokens", 0)),
            "raw_dataset_rows_sent_to_llm": 0,
            "deterministic_findings": sum(
                len(items) for items in deterministic_findings.values()
                if isinstance(items, dict)
            ),
        }

        validate_diagnosis_response(diagnosis)
        return diagnosis
