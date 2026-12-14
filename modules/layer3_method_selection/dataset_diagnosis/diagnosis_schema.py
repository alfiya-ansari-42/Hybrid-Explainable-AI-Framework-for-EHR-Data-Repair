
"""
Dataset Diagnosis Schema

Defines the shared response structure for dataset-wide AI diagnosis.

The diagnosis workflow:
    Dataset
        -> Column-wise analysis
        -> Taxonomy applicability
        -> Evidence evaluation
        -> Repair-method recommendation
        -> User review

IMPORTANT:
    This module defines diagnosis results only.
    It does not modify dataset values or execute repairs.
"""

from __future__ import annotations

import math

from datetime import datetime, timezone
from typing import (
    Any,
    Literal,
    NotRequired,
    TypedDict,
)


# ============================================================
# SUPPORTED TAXONOMIES
# ============================================================

TAXONOMIES = (
    "Placeholder Values",
    "Duplicate Records",
    "Statistical Anomalies",
    "Implausible Values",
    "Temporal Inconsistencies",
    "Unit Inconsistencies",
    "Semantic & Contextual Inconsistencies",
)


# ============================================================
# DIAGNOSIS STATES
# ============================================================

DiagnosisStatus = Literal[
    "confirmed_issue",
    "potential_issue",
    "no_issue",
    "not_assessed",
]

ApplicabilityStatus = Literal[
    "applicable",
    "not_applicable",
    "uncertain",
]

EvidenceStatus = Literal[
    "confirmed",
    "potential",
    "none",
    "not_assessed",
]

DomainType = Literal[
    "clinical_medical",
    "personal_administrative",
    "identifier",
    "temporal",
    "unknown",
]

RecommendedMethod = Literal[
    "Direct Resolution Service (DRS)",
    "Statistical Repair",
    "LLM-Based Repair",
    "Rule-Based Repair",
    "Manual Review",
    "Not Applicable",
]


# ============================================================
# TAXONOMY EVIDENCE
# ============================================================

class DiagnosisEvidence(TypedDict):
    """
    Evidence supporting a taxonomy finding.

    Evidence may originate from:
        - Python detection
        - Dataset profiling
        - Cross-column analysis
        - LLM interpretation
    """

    source: str

    description: str

    count: int

    row_indices: list[str | int]

    examples: list[Any]

    # Optional deterministic record-level evidence for the affected-record viewer.
    affected_columns: NotRequired[list[str]]
    detection_criteria: NotRequired[Any]
    numeric_analysis: NotRequired[dict[str, Any]]
    statistical_interpretation: NotRequired[str]


# ============================================================
# TAXONOMY-LEVEL DIAGNOSIS
# ============================================================

class TaxonomyDiagnosis(TypedDict):
    """
    Diagnosis result for one taxonomy within one column.
    """

    taxonomy: str

    applicability: ApplicabilityStatus

    evidence_status: EvidenceStatus

    issue_count: int

    confidence: float

    reasoning: str

    recommended_method: str

    related_columns: list[str]

    evidence: list[DiagnosisEvidence]


# ============================================================
# COLUMN-LEVEL DIAGNOSIS
# ============================================================

class ColumnDiagnosis(TypedDict):
    """
    Complete diagnosis information for one dataset column.
    """

    column_name: str

    data_type: str

    domain: DomainType

    diagnosis_status: DiagnosisStatus

    summary: str

    applicable_taxonomies: list[str]

    confirmed_issue_count: int

    potential_issue_count: int

    taxonomy_results: list[TaxonomyDiagnosis]

    profile: dict[str, Any]


# ============================================================
# DATASET SUMMARY
# ============================================================

class DiagnosisSummary(TypedDict):
    """
    Overall diagnosis statistics.
    """

    total_columns: int

    analyzed_columns: int

    columns_with_confirmed_issues: int

    columns_with_potential_issues: int

    columns_without_issues: int

    total_confirmed_issues: int

    total_potential_issues: int

    taxonomy_counts: dict[str, int]


# ============================================================
# DATASET INFORMATION
# ============================================================

class DatasetInformation(TypedDict):
    """
    Basic information about the diagnosed dataset.
    """

    filename: str | None

    total_rows: int

    total_columns: int

    column_names: list[str]


# ============================================================
# COMPLETE DATASET DIAGNOSIS RESPONSE
# ============================================================

class DatasetDiagnosisResponse(TypedDict):
    """
    Root response returned by the dataset diagnosis engine.

    This structure is shared by:
        - Backend diagnosis service
        - Diagnosis API
        - React diagnosis dashboard
        - Column details page
    """

    schema_version: str

    status: Literal["completed", "partial"]

    generated_at: str

    model: str

    dataset: DatasetInformation

    summary: DiagnosisSummary

    columns: list[ColumnDiagnosis]

    warnings: list[str]


# ============================================================
# DEFAULT SUMMARY
# ============================================================

def create_empty_summary(
    total_columns: int = 0,
) -> DiagnosisSummary:
    """
    Create an empty diagnosis summary.
    """

    return {
        "total_columns": total_columns,
        "analyzed_columns": 0,
        "columns_with_confirmed_issues": 0,
        "columns_with_potential_issues": 0,
        "columns_without_issues": 0,
        "total_confirmed_issues": 0,
        "total_potential_issues": 0,
        "taxonomy_counts": {
            taxonomy: 0
            for taxonomy in TAXONOMIES
        },
    }


# ============================================================
# CREATE INITIAL DATASET DIAGNOSIS RESPONSE
# ============================================================

def create_empty_diagnosis(
    column_names: list[str],
    total_rows: int,
    filename: str | None = None,
    model: str = "",
) -> DatasetDiagnosisResponse:
    """
    Create an initial diagnosis response.

    The diagnosis engine fills the column results and summary
    after completing its analysis.
    """

    if total_rows < 0:
        raise ValueError(
            "total_rows cannot be negative."
        )

    return {
        "schema_version": "1.0",

        "status": "partial",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "model": model,

        "dataset": {
            "filename": filename,
            "total_rows": total_rows,
            "total_columns": len(column_names),
            "column_names": list(column_names),
        },

        "summary": create_empty_summary(
            total_columns=len(column_names)
        ),

        "columns": [],

        "warnings": [],
    }


# ============================================================
# CONFIDENCE NORMALIZATION
# ============================================================

def normalize_confidence(
    value: Any,
) -> float:
    """
    Normalize confidence to the range [0, 1].

    Accepts:
        0.85 -> 0.85
        85   -> 0.85

    Invalid or non-finite values are rejected.
    """

    try:
        confidence = float(value)

    except (TypeError, ValueError):
        raise ValueError(
            "Confidence must be a valid number."
        )

    if not math.isfinite(confidence):
        raise ValueError(
            "Confidence must be finite."
        )

    if confidence > 1:
        confidence /= 100.0

    if not 0 <= confidence <= 1:
        raise ValueError(
            "Confidence must be between 0 and 1, "
            "or between 0 and 100."
        )

    return round(confidence, 4)


# ============================================================
# TAXONOMY VALIDATION
# ============================================================

def validate_taxonomy(
    taxonomy: str,
) -> str:
    """
    Ensure that a taxonomy belongs to the seven
    officially supported project taxonomies.
    """

    if not isinstance(taxonomy, str):
        raise ValueError(
            "Taxonomy must be a string."
        )

    taxonomy = taxonomy.strip()

    if taxonomy not in TAXONOMIES:
        raise ValueError(
            f"Unsupported taxonomy: {taxonomy}"
        )

    return taxonomy


# ============================================================
# DIAGNOSIS RESPONSE VALIDATION
# ============================================================

def validate_diagnosis_response(
    response: dict[str, Any],
) -> DatasetDiagnosisResponse:
    """
    Validate the main dataset diagnosis response.

    This function checks the response structure before it
    is stored in application state or returned by the API.

    It does not independently verify clinical correctness.
    """

    if not isinstance(response, dict):
        raise ValueError(
            "Diagnosis response must be a dictionary."
        )

    required_fields = {
        "schema_version",
        "status",
        "generated_at",
        "model",
        "dataset",
        "summary",
        "columns",
        "warnings",
    }

    missing_fields = (
        required_fields - response.keys()
    )

    if missing_fields:
        raise ValueError(
            "Diagnosis response is missing fields: "
            + ", ".join(sorted(missing_fields))
        )

    if response["status"] not in {
        "completed",
        "partial",
    }:
        raise ValueError(
            "Invalid diagnosis status."
        )

    dataset = response["dataset"]

    if not isinstance(dataset, dict):
        raise ValueError(
            "Dataset information must be a dictionary."
        )

    columns = response["columns"]

    if not isinstance(columns, list):
        raise ValueError(
            "Diagnosis columns must be a list."
        )

    expected_column_names = dataset.get(
        "column_names",
        [],
    )

    if not isinstance(expected_column_names, list):
        raise ValueError(
            "Dataset column_names must be a list."
        )

    seen_columns = set()

    for column in columns:

        if not isinstance(column, dict):
            raise ValueError(
                "Each column diagnosis must be a dictionary."
            )

        column_name = column.get("column_name")

        if not isinstance(column_name, str) or not column_name.strip():
            raise ValueError(
                "Every column diagnosis requires a valid column_name."
            )

        if column_name in seen_columns:
            raise ValueError(
                f"Duplicate column diagnosis: {column_name}"
            )

        seen_columns.add(column_name)

        if column_name not in expected_column_names:
            raise ValueError(
                f"Unknown diagnosed column: {column_name}"
            )

        if column.get("diagnosis_status") not in {
            "confirmed_issue",
            "potential_issue",
            "no_issue",
            "not_assessed",
        }:
            raise ValueError(
                f"Invalid diagnosis status for {column_name}."
            )

        taxonomy_results = column.get(
            "taxonomy_results",
            [],
        )

        if not isinstance(taxonomy_results, list):
            raise ValueError(
                f"Invalid taxonomy results for {column_name}."
            )

        seen_taxonomies = set()

        for result in taxonomy_results:

            taxonomy = validate_taxonomy(
                result.get("taxonomy")
            )

            if taxonomy in seen_taxonomies:
                raise ValueError(
                    f"Duplicate taxonomy '{taxonomy}' "
                    f"for column '{column_name}'."
                )

            seen_taxonomies.add(taxonomy)

            if result.get("applicability") not in {
                "applicable",
                "not_applicable",
                "uncertain",
            }:
                raise ValueError(
                    f"Invalid applicability for {taxonomy}."
                )

            if result.get("evidence_status") not in {
                "confirmed",
                "potential",
                "none",
                "not_assessed",
            }:
                raise ValueError(
                    f"Invalid evidence status for {taxonomy}."
                )

            result["confidence"] = normalize_confidence(
                result.get("confidence", 0)
            )

            issue_count = result.get(
                "issue_count",
                0,
            )

            if (
                not isinstance(issue_count, int)
                or isinstance(issue_count, bool)
                or issue_count < 0
            ):
                raise ValueError(
                    f"Invalid issue count for {taxonomy}."
                )

            if not isinstance(
                result.get("related_columns", []),
                list,
            ):
                raise ValueError(
                    f"Invalid related columns for {taxonomy}."
                )

            if not isinstance(
                result.get("evidence", []),
                list,
            ):
                raise ValueError(
                    f"Invalid evidence for {taxonomy}."
                )

            # Validate optional record-level evidence while retaining
            # backward compatibility with older diagnosis responses.
            for evidence_item in result.get("evidence", []):
                if not isinstance(evidence_item, dict):
                    raise ValueError(
                        f"Invalid evidence item for {taxonomy}."
                    )

                if not isinstance(evidence_item.get("examples", []), list):
                    raise ValueError(
                        f"Invalid evidence examples for {taxonomy}."
                    )

                affected_columns = evidence_item.get("affected_columns")
                if affected_columns is not None and (
                    not isinstance(affected_columns, list)
                    or any(not isinstance(name, str) for name in affected_columns)
                ):
                    raise ValueError(
                        f"Invalid affected columns for {taxonomy}."
                    )

                numeric_analysis = evidence_item.get("numeric_analysis")
                if numeric_analysis is not None and not isinstance(numeric_analysis, dict):
                    raise ValueError(
                        f"Invalid numeric analysis for {taxonomy}."
                    )

                interpretation = evidence_item.get("statistical_interpretation")
                if interpretation is not None and not isinstance(interpretation, str):
                    raise ValueError(
                        f"Invalid statistical interpretation for {taxonomy}."
                    )

    if not isinstance(response["warnings"], list):
        raise ValueError(
            "Diagnosis warnings must be a list."
        )

    return response
