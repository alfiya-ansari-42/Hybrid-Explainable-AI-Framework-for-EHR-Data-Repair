
"""
Dataset Diagnosis Response Parser

Parses, validates, and normalizes the JSON response returned
by the dataset-wide diagnosis LLM.

Responsibilities:
    1. Extract JSON from the LLM response.
    2. Validate the seven supported taxonomies.
    3. Ensure every expected dataset column is represented.
    4. Normalize diagnosis and applicability statuses.
    5. Validate confidence scores.
    6. Preserve deterministic Python evidence as authoritative.
    7. Prevent LLM-generated affected-row counts from being
       treated as confirmed findings.
    8. Calculate the final dataset diagnosis summary.

IMPORTANT:
    This parser does not execute repairs.

    The LLM may interpret evidence and identify potential
    concerns, but Python detection results are authoritative
    for confirmed issue counts and row indices.
"""

from __future__ import annotations

import json
import math
import re

from typing import Any

from modules.layer3_method_selection.dataset_diagnosis.diagnosis_schema import (
    TAXONOMIES,
    create_empty_diagnosis,
    normalize_confidence,
    validate_taxonomy,
    validate_diagnosis_response,
)


class DiagnosisResponseParser:
    """
    Parser for dataset-wide LLM diagnosis responses.
    """

    # ========================================================
    # ALLOWED VALUES
    # ========================================================

    ALLOWED_DOMAINS = {
        "clinical_medical",
        "personal_administrative",
        "identifier",
        "temporal",
        "unknown",
    }

    ALLOWED_DIAGNOSIS_STATUSES = {
        "confirmed_issue",
        "potential_issue",
        "no_issue",
        "not_assessed",
    }

    ALLOWED_APPLICABILITY = {
        "applicable",
        "not_applicable",
        "uncertain",
    }

    ALLOWED_EVIDENCE_STATUSES = {
        "confirmed",
        "potential",
        "none",
        "not_assessed",
    }

    ALLOWED_METHODS = {
        "Direct Resolution Service (DRS)",
        "Statistical Repair",
        "LLM-Based Repair",
        "Rule-Based Repair",
        "Manual Review",
        "Not Applicable",
    }

    # ========================================================
    # DEFAULT REPAIR METHOD POLICY
    # ========================================================

    TAXONOMY_METHODS = {
        "Placeholder Values": "Direct Resolution Service (DRS)",
        "Duplicate Records": "Direct Resolution Service (DRS)",
        "Statistical Anomalies": "Statistical Repair",
        "Implausible Values": "LLM-Based Repair",
        "Temporal Inconsistencies": "LLM-Based Repair",
        "Unit Inconsistencies": "LLM-Based Repair",
        "Semantic & Contextual Inconsistencies": "LLM-Based Repair",
    }

    # ========================================================
    # JSON EXTRACTION
    # ========================================================

    @staticmethod
    def _extract_json(
        response: str,
    ) -> dict[str, Any]:
        """
        Extract the JSON object from the LLM response.

        Supports:
            - Plain JSON
            - JSON inside Markdown code fences
            - JSON surrounded by explanatory text

        The returned object must be a dictionary.
        """

        if not isinstance(response, str):
            raise TypeError(
                "LLM diagnosis response must be a string."
            )

        response = response.strip()

        if not response:
            raise ValueError(
                "The LLM returned an empty diagnosis response."
            )

        # ----------------------------------------------------
        # Case 1: Markdown JSON code fence
        # ----------------------------------------------------

        fenced_match = re.search(
            r"```(?:json)?\s*(.*?)\s*```",
            response,
            flags=re.DOTALL | re.IGNORECASE,
        )

        if fenced_match:
            response = fenced_match.group(1).strip()

        # ----------------------------------------------------
        # Case 2: Parse the complete response
        # ----------------------------------------------------

        try:
            data = json.loads(response)

        except json.JSONDecodeError:

            # ------------------------------------------------
            # Case 3: Extract the first complete JSON object
            # ------------------------------------------------

            decoder = json.JSONDecoder()

            data = None

            for match in re.finditer(
                r"\{",
                response,
            ):
                try:
                    candidate, _ = decoder.raw_decode(
                        response[match.start():]
                    )

                    if isinstance(candidate, dict):
                        data = candidate
                        break

                except json.JSONDecodeError:
                    continue

            if data is None:
                raise ValueError(
                    "The LLM returned invalid JSON. "
                    "No valid diagnosis object could be extracted."
                )

        if not isinstance(data, dict):
            raise ValueError(
                "The LLM diagnosis response must be a JSON object."
            )

        return data

    # ========================================================
    # SAFE TEXT NORMALIZATION
    # ========================================================

    @staticmethod
    def _safe_text(
        value: Any,
        default: str = "",
    ) -> str:
        """
        Convert a value into a safe text representation.
        """

        if value is None:
            return default

        if not isinstance(value, str):
            return default

        return value.strip()

    # ========================================================
    # SAFE LIST NORMALIZATION
    # ========================================================

    @staticmethod
    def _safe_string_list(
        value: Any,
    ) -> list[str]:
        """
        Return a list containing only non-empty strings.
        """

        if not isinstance(value, list):
            return []

        result = []

        for item in value:

            if not isinstance(item, str):
                continue

            item = item.strip()

            if item and item not in result:
                result.append(item)

        return result

    # ========================================================
    # DOMAIN VALIDATION
    # ========================================================

    @classmethod
    def _normalize_domain(
        cls,
        value: Any,
    ) -> str:
        """
        Normalize the column domain.
        """

        if not isinstance(value, str):
            return "unknown"

        domain = value.strip().lower()

        if domain not in cls.ALLOWED_DOMAINS:
            return "unknown"

        return domain

    # ========================================================
    # APPLICABILITY VALIDATION
    # ========================================================

    @classmethod
    def _normalize_applicability(
        cls,
        value: Any,
    ) -> str:
        """
        Normalize taxonomy applicability.
        """

        if not isinstance(value, str):
            return "uncertain"

        applicability = value.strip().lower()

        if applicability not in cls.ALLOWED_APPLICABILITY:
            return "uncertain"

        return applicability

    # ========================================================
    # EVIDENCE STATUS VALIDATION
    # ========================================================

    @classmethod
    def _normalize_evidence_status(
        cls,
        value: Any,
    ) -> str:
        """
        Normalize the LLM's evidence status.

        This is an interpretation only.

        Confirmed evidence will be independently checked
        against deterministic Python findings.
        """

        if not isinstance(value, str):
            return "not_assessed"

        status = value.strip().lower()

        if status not in cls.ALLOWED_EVIDENCE_STATUSES:
            return "not_assessed"

        return status

    # ========================================================
    # REPAIR METHOD VALIDATION
    # ========================================================

    @classmethod
    def _normalize_method(
        cls,
        taxonomy: str,
        value: Any,
    ) -> str:
        """
        Enforce the project's taxonomy-to-method policy.

        The LLM cannot override the designated repair pathway.
        """

        expected_method = cls.TAXONOMY_METHODS[taxonomy]

        # The taxonomy policy is authoritative.
        # The LLM's method is not used to change routing.

        return expected_method

    # ========================================================
    # DETERMINISTIC FINDINGS ACCESS
    # ========================================================

    @staticmethod
    def _get_deterministic_finding(
        deterministic_findings: dict[str, Any],
        column_name: str,
        taxonomy: str,
    ) -> dict[str, Any]:
        """
        Retrieve Python detection evidence.

        Expected structure:

        {
            "heart_rate": {
                "Implausible Values": {
                    "count": 3,
                    "row_indices": [2, 8, 15],
                    "evidence": [...]
                }
            }
        }
        """

        if not isinstance(deterministic_findings, dict):
            return {}

        column_findings = deterministic_findings.get(
            column_name,
            {},
        )

        if not isinstance(column_findings, dict):
            return {}

        finding = column_findings.get(
            taxonomy,
            {},
        )

        if not isinstance(finding, dict):
            return {}

        return finding

    # ========================================================
    # ROW INDEX NORMALIZATION
    # ========================================================

    @staticmethod
    def _normalize_row_indices(
        values: Any,
    ) -> list[str | int]:
        """
        Normalize row indices supplied by Python.

        LLM-generated row indices are never passed here.
        """

        if not isinstance(values, (list, tuple, set)):
            return []

        normalized = []

        for value in values:

            if value is None or isinstance(value, bool):
                continue

            if isinstance(value, int):
                normalized.append(value)
                continue

            if isinstance(value, str):
                value = value.strip()

                if value:
                    normalized.append(value)

        # Remove duplicates while preserving order.
        return list(dict.fromkeys(normalized))

    # ========================================================
    # SAFE EVIDENCE VALUE
    # ========================================================

    @staticmethod
    def _safe_json_value(
        value: Any,
    ) -> Any:
        """
        Convert common Python and NumPy-like values into
        JSON-compatible values.

        Non-finite floating-point values become None.
        """

        if value is None:
            return None

        if isinstance(value, bool):
            return value

        if isinstance(value, (str, int)):
            return value

        if isinstance(value, float):
            if not math.isfinite(value):
                return None

            return value

        if hasattr(value, "item"):
            try:
                return DiagnosisResponseParser._safe_json_value(
                    value.item()
                )
            except (ValueError, TypeError):
                pass

        if hasattr(value, "isoformat"):
            try:
                return value.isoformat()
            except (ValueError, TypeError):
                pass

        if isinstance(value, dict):
            return {
                str(key): DiagnosisResponseParser._safe_json_value(
                    item
                )
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [
                DiagnosisResponseParser._safe_json_value(item)
                for item in value
            ]

        return str(value)

    # ========================================================
    # DETERMINISTIC EVIDENCE NORMALIZATION
    # ========================================================

    @classmethod
    def _build_authoritative_evidence(
        cls,
        finding: dict[str, Any],
    ) -> tuple[int, list[str | int], list[dict[str, Any]]]:
        """
        Normalize deterministic Python evidence without discarding
        record-level information produced by the diagnosis engine.

        Supported finding fields:
            count / issue_count, row_indices / rows, evidence,
            description, source, examples, affected_columns,
            detection_criteria, numeric_analysis,
            statistical_interpretation.

        The LLM is never allowed to create confirmed row references
        or complete source records.
        """

        raw_count = finding.get(
            "count",
            finding.get("issue_count", 0),
        )
        try:
            count = int(raw_count)
        except (TypeError, ValueError, OverflowError):
            count = 0

        if isinstance(raw_count, bool) or count < 0:
            count = 0

        raw_indices = finding.get(
            "row_indices",
            finding.get("rows", finding.get("affected_rows", [])),
        )
        row_indices = cls._normalize_row_indices(raw_indices)

        # Explicit row references are authoritative for the count.
        if row_indices:
            count = len(row_indices)

        raw_evidence = finding.get("evidence", [])
        if not isinstance(raw_evidence, list):
            raw_evidence = []

        # Some detector versions place the evidence fields directly
        # on the finding rather than inside an evidence list.
        if not raw_evidence and count > 0:
            raw_evidence = [finding]

        evidence: list[dict[str, Any]] = []

        for item in raw_evidence:
            if not isinstance(item, dict):
                continue

            item_indices = cls._normalize_row_indices(
                item.get("row_indices", row_indices)
            )

            raw_examples = item.get(
                "examples",
                item.get("detected_records", item.get("records", [])),
            )
            examples = (
                [
                    cls._safe_json_value(value)
                    for value in raw_examples
                ]
                if isinstance(raw_examples, list)
                else []
            )

            # Preserve every full record and its highlighting metadata.
            # Do not flatten or reconstruct records: the engine is the
            # source of truth for original row contents.
            normalized_item = {
                "source": cls._safe_text(
                    item.get("source"),
                    "Python detection",
                ),
                "description": cls._safe_text(
                    item.get("description"),
                    "Deterministic detection evidence.",
                ),
                "count": max(
                    0,
                    cls._safe_integer(item.get("count", len(item_indices) or count)),
                ),
                "row_indices": item_indices,
                "examples": examples,
            }

            affected_columns = cls._safe_string_list(
                item.get(
                    "affected_columns",
                    finding.get("affected_columns", []),
                )
            )
            if affected_columns:
                normalized_item["affected_columns"] = affected_columns

            criteria = item.get(
                "detection_criteria",
                item.get(
                    "criteria",
                    finding.get(
                        "detection_criteria",
                        finding.get("criteria", finding.get("rule", finding.get("thresholds"))),
                    ),
                ),
            )
            if criteria is not None:
                normalized_item["detection_criteria"] = cls._safe_json_value(criteria)

            numeric_analysis = item.get(
                "numeric_analysis",
                finding.get("numeric_analysis"),
            )
            if isinstance(numeric_analysis, dict):
                normalized_item["numeric_analysis"] = cls._safe_json_value(
                    numeric_analysis
                )

            statistical_interpretation = item.get(
                "statistical_interpretation",
                finding.get("statistical_interpretation"),
            )
            if isinstance(statistical_interpretation, str) and statistical_interpretation.strip():
                normalized_item["statistical_interpretation"] = statistical_interpretation.strip()

            evidence.append(normalized_item)

        return count, row_indices, evidence

    @staticmethod
    def _safe_integer(value: Any) -> int:
        """Convert a count to a non-negative integer safely."""
        if isinstance(value, bool):
            return 0
        try:
            return max(0, int(value))
        except (TypeError, ValueError, OverflowError):
            return 0

    # ========================================================
    # BUILD TAXONOMY RESULT
    # ========================================================

    @classmethod
    def _build_taxonomy_result(
        cls,
        llm_result: dict[str, Any],
        column_name: str,
        taxonomy: str,
        deterministic_findings: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Combine LLM interpretation with authoritative
        Python evidence for one column and taxonomy.
        """

        finding = cls._get_deterministic_finding(
            deterministic_findings,
            column_name,
            taxonomy,
        )

        count, row_indices, evidence = (
            cls._build_authoritative_evidence(
                finding
            )
        )

        applicability = cls._normalize_applicability(
            llm_result.get("applicability")
        )

        llm_evidence_status = cls._normalize_evidence_status(
            llm_result.get("evidence_status")
        )

        # ----------------------------------------------------
        # LLM-led taxonomy applicability + evidence validation
        # ----------------------------------------------------
        # Python detector labels are supporting evidence only. They must
        # never force a taxonomy onto a column that the LLM judged
        # inapplicable. Conversely, the LLM cannot create a confirmed
        # row count without source-backed Python evidence.

        # Python policy findings are authoritative in both directions:
        # the LLM cannot invent a finding when Python found none, and it
        # cannot suppress a finding by returning not_applicable.
        if count > 0:
            evidence_status = cls._safe_text(
                finding.get("evidence_status"), "confirmed"
            ).lower()
            if evidence_status not in {"confirmed", "potential"}:
                evidence_status = "confirmed"
            applicability = "applicable"
        else:
            count = 0
            row_indices = []
            evidence = []
            evidence_status = "none"
            # LLM may describe applicability for explanatory UI, but it
            # cannot create a taxonomy finding or affected-row count.
            if applicability not in {"applicable", "not_applicable", "uncertain"}:
                applicability = "uncertain"

        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        try:
            confidence = normalize_confidence(
                llm_result.get("confidence", 0)
            )

        except ValueError:
            confidence = 0.0

        # ----------------------------------------------------
        # Related columns
        # ----------------------------------------------------

        related_columns = cls._safe_string_list(
            llm_result.get("related_columns")
        )

        # ----------------------------------------------------
        # Reasoning
        # ----------------------------------------------------

        reasoning = cls._safe_text(
            llm_result.get("reasoning")
        )

        if count > 0 and not reasoning:
            reasoning = (
                "Python detection identified deterministic "
                "evidence for this taxonomy."
            )

        # ----------------------------------------------------
        # Final taxonomy result
        # ----------------------------------------------------

        return {
            "taxonomy": taxonomy,

            "applicability": applicability,

            "evidence_status": evidence_status,

            "issue_count": count,

            "confidence": confidence,

            "reasoning": reasoning,

            "recommended_method": cls._normalize_method(
                taxonomy,
                llm_result.get("recommended_method"),
            ),

            "related_columns": related_columns,

            "evidence": evidence,
        }

    # ========================================================
    # BUILD COLUMN RESULT
    # ========================================================

    @classmethod
    def _build_column_result(
        cls,
        llm_column: dict[str, Any],
        column_name: str,
        deterministic_findings: dict[str, Any],
        profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Build the final diagnosis for one dataset column.

        All seven taxonomy entries are required.
        """

        llm_taxonomy_results = llm_column.get(
            "taxonomy_results",
            [],
        )

        if not isinstance(llm_taxonomy_results, list):
            llm_taxonomy_results = []

        taxonomy_lookup = {}

        for result in llm_taxonomy_results:

            if not isinstance(result, dict):
                continue

            try:
                taxonomy = validate_taxonomy(
                    result.get("taxonomy")
                )

            except (ValueError, TypeError):
                continue

            if taxonomy in taxonomy_lookup:
                raise ValueError(
                    f"Duplicate taxonomy '{taxonomy}' "
                    f"for column '{column_name}'."
                )

            taxonomy_lookup[taxonomy] = result

        taxonomy_results = []

        for taxonomy in TAXONOMIES:

            llm_result = taxonomy_lookup.get(
                taxonomy,
                {
                    "applicability": "not_applicable",
                    "evidence_status": "none",
                    "confidence": 0,
                    "reasoning": (
                        "The LLM did not select this taxonomy as applicable "
                        "for this column."
                    ),
                    "related_columns": [],
                },
            )

            taxonomy_results.append(
                cls._build_taxonomy_result(
                    llm_result=llm_result,
                    column_name=column_name,
                    taxonomy=taxonomy,
                    deterministic_findings=deterministic_findings,
                )
            )

        # ----------------------------------------------------
        # Count confirmed and potential findings
        # ----------------------------------------------------

        confirmed_count = sum(
            result["issue_count"]
            for result in taxonomy_results
            if result["evidence_status"] == "confirmed"
        )

        potential_count = sum(
            1
            for result in taxonomy_results
            if result["evidence_status"] == "potential"
        )

        # ----------------------------------------------------
        # Determine applicable taxonomies
        # ----------------------------------------------------

        applicable_taxonomies = [
            result["taxonomy"]
            for result in taxonomy_results
            if result["applicability"] == "applicable"
        ]

        # ----------------------------------------------------
        # Determine column diagnosis status
        # ----------------------------------------------------

        if confirmed_count > 0:
            diagnosis_status = "confirmed_issue"

        elif potential_count > 0:
            diagnosis_status = "potential_issue"

        elif all(
            result["evidence_status"] == "not_assessed"
            for result in taxonomy_results
        ):
            diagnosis_status = "not_assessed"

        else:
            diagnosis_status = "no_issue"

        # ----------------------------------------------------
        # Column summary
        # ----------------------------------------------------

        summary = cls._safe_text(
            llm_column.get("summary")
        )

        if not summary:
            if diagnosis_status == "confirmed_issue":
                summary = (
                    f"Confirmed deterministic evidence was "
                    f"identified in column '{column_name}'."
                )

            elif diagnosis_status == "potential_issue":
                summary = (
                    f"Potential data-quality concerns were "
                    f"identified in column '{column_name}'. "
                    "Further assessment is recommended."
                )

            elif diagnosis_status == "not_assessed":
                summary = (
                    "The available information was insufficient "
                    "to complete the diagnosis."
                )

            else:
                summary = (
                    "No issue evidence was identified in "
                    "the evaluated taxonomies."
                )

        return {
            "column_name": column_name,

            "data_type": cls._safe_text(
                llm_column.get("data_type"),
                "unknown",
            ),

            "domain": cls._normalize_domain(
                llm_column.get("domain")
            ),

            "diagnosis_status": diagnosis_status,

            "summary": summary,

            "applicable_taxonomies": applicable_taxonomies,

            "confirmed_issue_count": confirmed_count,

            "potential_issue_count": potential_count,

            "taxonomy_results": taxonomy_results,

            # Profiles are generated by Python, not the LLM.
            "profile": (
                profile.copy()
                if isinstance(profile, dict)
                else {}
            ),
        }

    # ========================================================
    # BUILD DATASET SUMMARY
    # ========================================================

    @staticmethod
    def _build_summary(
        total_columns: int,
        columns: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Calculate dataset-wide diagnosis statistics.
        """

        confirmed_columns = 0
        potential_columns = 0
        no_issue_columns = 0

        total_confirmed = 0
        total_potential = 0

        taxonomy_counts = {
            taxonomy: 0
            for taxonomy in TAXONOMIES
        }

        for column in columns:

            status = column["diagnosis_status"]

            if status == "confirmed_issue":
                confirmed_columns += 1

            elif status == "potential_issue":
                potential_columns += 1

            elif status == "no_issue":
                no_issue_columns += 1

            total_confirmed += (
                column["confirmed_issue_count"]
            )

            total_potential += (
                column["potential_issue_count"]
            )

            for result in column["taxonomy_results"]:

                if result["evidence_status"] == "confirmed":
                    taxonomy_counts[
                        result["taxonomy"]
                    ] += result["issue_count"]

        return {
            "total_columns": total_columns,

            "analyzed_columns": len(columns),

            "columns_with_confirmed_issues": confirmed_columns,

            "columns_with_potential_issues": potential_columns,

            "columns_without_issues": no_issue_columns,

            "total_confirmed_issues": total_confirmed,

            "total_potential_issues": total_potential,

            "taxonomy_counts": taxonomy_counts,
        }

    # ========================================================
    # MAIN PARSER
    # ========================================================

    @classmethod
    def parse(
        cls,
        response: str,
        expected_column_names: list[str],
        total_rows: int,
        filename: str | None = None,
        model: str = "",
        deterministic_findings: dict[str, Any] | None = None,
        column_profiles: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Parse and validate the complete dataset diagnosis.

        Parameters
        ----------
        response:
            Raw text returned by the LLM.

        expected_column_names:
            Complete ordered list of dataset column names.

        total_rows:
            Number of rows in the dataset.

        filename:
            Optional uploaded filename.

        model:
            LLM model identifier.

        deterministic_findings:
            Python detection evidence.

            Expected structure:

            {
                "heart_rate": {
                    "Implausible Values": {
                        "count": 2,
                        "row_indices": [3, 8],
                        "description": "Detected implausible values"
                    }
                }
            }

        column_profiles:
            Python-generated column profiles.

            Expected structure:

            {
                "heart_rate": {
                    "dtype": "float64",
                    "missing_count": 0,
                    "mean": 80.5
                }
            }

        warnings:
            Additional warnings generated by Python.

        Returns
        -------
        dict
            Validated DatasetDiagnosisResponse.
        """

        # ----------------------------------------------------
        # Validate input
        # ----------------------------------------------------

        if not isinstance(expected_column_names, list):
            raise TypeError(
                "expected_column_names must be a list."
            )

        if not expected_column_names:
            raise ValueError(
                "The dataset must contain at least one column."
            )

        if any(
            not isinstance(name, str) or not name.strip()
            for name in expected_column_names
        ):
            raise ValueError(
                "Every dataset column must have a valid name."
            )

        if len(set(expected_column_names)) != len(
            expected_column_names
        ):
            raise ValueError(
                "Duplicate dataset column names are not supported "
                "by the diagnosis response schema."
            )

        if (
            not isinstance(total_rows, int)
            or isinstance(total_rows, bool)
            or total_rows < 0
        ):
            raise ValueError(
                "total_rows must be a non-negative integer."
            )

        deterministic_findings = (
            deterministic_findings
            if isinstance(deterministic_findings, dict)
            else {}
        )

        column_profiles = (
            column_profiles
            if isinstance(column_profiles, dict)
            else {}
        )

        warnings = (
            warnings
            if isinstance(warnings, list)
            else []
        )

        # ----------------------------------------------------
        # Extract LLM JSON
        # ----------------------------------------------------

        data = cls._extract_json(
            response
        )

        llm_columns = data.get(
            "columns"
        )

        if not isinstance(llm_columns, list):
            raise ValueError(
                "The LLM response must contain a columns list."
            )

        # ----------------------------------------------------
        # Index LLM results by column name
        # ----------------------------------------------------

        llm_column_lookup = {}

        for llm_column in llm_columns:

            if not isinstance(llm_column, dict):
                continue

            column_name = llm_column.get(
                "column_name"
            )

            if not isinstance(column_name, str):
                continue

            column_name = column_name.strip()

            if not column_name:
                continue

            if column_name in llm_column_lookup:
                raise ValueError(
                    f"The LLM returned duplicate results for "
                    f"column '{column_name}'."
                )

            llm_column_lookup[column_name] = llm_column

        # ----------------------------------------------------
        # Verify complete column coverage
        # ----------------------------------------------------

        expected_columns = set(
            expected_column_names
        )

        returned_columns = set(
            llm_column_lookup
        )

        missing_columns = (
            expected_columns - returned_columns
        )

        unexpected_columns = (
            returned_columns - expected_columns
        )

        if missing_columns:
            raise ValueError(
                "The LLM omitted dataset columns: "
                + ", ".join(sorted(missing_columns))
            )

        if unexpected_columns:
            raise ValueError(
                "The LLM returned unknown dataset columns: "
                + ", ".join(sorted(unexpected_columns))
            )

        # ----------------------------------------------------
        # Build column results in original dataset order
        # ----------------------------------------------------

        columns = []

        for column_name in expected_column_names:

            llm_column = llm_column_lookup[
                column_name
            ]

            profile = column_profiles.get(
                column_name,
                {},
            )

            column_result = cls._build_column_result(
                llm_column=llm_column,
                column_name=column_name,
                deterministic_findings=deterministic_findings,
                profile=profile,
            )

            columns.append(
                column_result
            )

        # ----------------------------------------------------
        # Build root response
        # ----------------------------------------------------

        result = create_empty_diagnosis(
            column_names=expected_column_names,
            total_rows=total_rows,
            filename=filename,
            model=model,
        )

        result["status"] = "completed"

        result["columns"] = columns

        result["summary"] = cls._build_summary(
            total_columns=len(expected_column_names),
            columns=columns,
        )

        result["warnings"] = [
            str(warning)
            for warning in warnings
            if warning is not None
        ]

        # Preserve valid warnings returned by the LLM.
        llm_warnings = data.get(
            "warnings",
            [],
        )

        if isinstance(llm_warnings, list):

            for warning in llm_warnings:

                if (
                    isinstance(warning, str)
                    and warning.strip()
                    and warning not in result["warnings"]
                ):
                    result["warnings"].append(
                        warning.strip()
                    )

        # ----------------------------------------------------
        # Final schema validation
        # ----------------------------------------------------

        validate_diagnosis_response(
            result
        )

        return result
