"""
LLM Repair

Evidence-based LLM repair for taxonomies that require LLM reasoning.
Unit Inconsistencies use a separate deterministic conversion path; the LLM
provides an explanation only after Python has calculated the result.

    - Implausible Values
    - Temporal Inconsistencies
    - Unit Inconsistencies (deterministic conversion + LLM explanation only)
    - Semantic & Contextual Inconsistencies

Architecture:

    user-selected taxonomy
            ↓
    RepairDispatcher
            ↓
    LLMRepair
            ↓
    contextual / semantic reasoning
            ↓
    repair proposal
            ↓
    deterministic validation
            ↓
    human approval
            ↓
    commitment by the review layer

Important:

    - The LLM does NOT select the taxonomy.
    - The LLM does NOT select the top-level repair method.
    - The LLM does NOT perform statistical imputation.
    - Unit Inconsistency detection and canonicalization are deterministic.
    - Python selects canonical units and calculates replacement values/units.
    - For Unit Inconsistencies, the LLM is asked for an explanation only; it
      cannot propose or modify values, units, or conversion factors.
    - If a safe deterministic conversion is unavailable, the row requires
      review and the original value/unit are preserved.
    - Proposed changes remain separate from the live dataset until approval.
    - LLM proposals remain proposal-only until human approval.
    - Missing Values is NOT a repair taxonomy.
"""

import json
import math
import os
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

import pandas as pd
from openai import OpenAI

from config import OPENAI_MODEL

from modules.common.ehr_dataset import EHRDataset
from modules.common.assessment_result import AssessmentResult
from modules.common.repair_result import RepairResult
from modules.common.repair_method import RepairMethod

from .medical_context_builder import MedicalContextBuilder
from .llm_prompt_builder import LLMPromptBuilder
from .llm_response_parser import LLMResponseParser
from modules.layer5_hybrid_repair.rule_based.unit_repair import UnitRepair


class LLMRepair:
    """
    LLM-based repair engine.

    The engine is invoked only after RepairDispatcher has
    determined that the selected taxonomy requires LLM-based
    reasoning.

    Supported taxonomies:

        Implausible Values
        Temporal Inconsistencies
        Unit Inconsistencies
        Semantic & Contextual Inconsistencies
    """

    SUPPORTED_TAXONOMIES = {
        "Implausible Values",
        "Temporal Inconsistencies",
        "Unit Inconsistencies",
        "Semantic & Contextual Inconsistencies",
    }

    MAX_ATTEMPTS = 4

    def __init__(self):

        self.repair_method = (
            RepairMethod.LLM_BASED
        )

        self.client = OpenAI()

    # ========================================================
    # TAXONOMY HELPERS
    # ========================================================

    @staticmethod
    def _taxonomy_value(
        assessment: AssessmentResult,
    ) -> str:
        """
        Return the selected taxonomy as a string.
        """

        taxonomy = getattr(
            assessment,
            "detected_taxonomy",
            None,
        )

        if taxonomy is None:

            metadata = getattr(
                assessment,
                "metadata",
                {},
            ) or {}

            taxonomy = metadata.get(
                "selected_taxonomy"
            )

        value = getattr(
            taxonomy,
            "value",
            taxonomy,
        )

        if value is None:
            return ""

        return str(
            value
        ).strip()

    # ========================================================
    # MAIN REPAIR
    # ========================================================

    def repair(
        self,
        dataset: EHRDataset,
        assessment: AssessmentResult,
        attempt_number: int = 1,
        review_feedback: str | None = None,
        additional_information: str | None = None,
    ) -> RepairResult:
        """
        Execute one evidence-based LLM repair proposal.

        The dataframe is copied before any proposal is generated.

        The returned dataframe therefore represents a proposed
        repair state. It is NOT the committed live dataset.
        """

        dataframe = dataset.current_data.copy(
            deep=True
        )

        # ----------------------------------------------------
        # Normalize attempt number
        # ----------------------------------------------------

        try:

            attempt_number = max(
                1,
                min(
                    self.MAX_ATTEMPTS,
                    int(attempt_number),
                ),
            )

        except (
            TypeError,
            ValueError,
        ):

            attempt_number = 1

        review_feedback = (
            str(
                review_feedback
            ).strip()
            if review_feedback is not None
            else ""
        )

        additional_information = (
            str(
                additional_information
            ).strip()
            if additional_information is not None
            else ""
        )

        column = assessment.column_name

        taxonomy_value = self._taxonomy_value(
            assessment
        )

        # ----------------------------------------------------
        # Validate taxonomy
        # ----------------------------------------------------

        if taxonomy_value not in self.SUPPORTED_TAXONOMIES:

            return self._failure_result(
                dataframe=dataframe,
                assessment=assessment,
                message=(
                    "Unsupported taxonomy for LLM repair: "
                    f"{taxonomy_value or 'None'}"
                ),
                error=(
                    "LLMRepair received a taxonomy that is not "
                    "configured for LLM-based repair."
                ),
            )

        # ----------------------------------------------------
        # Validate target column
        # ----------------------------------------------------

        if column not in dataframe.columns:

            return self._failure_result(
                dataframe=dataframe,
                assessment=assessment,
                message="LLM repair failed.",
                error="Target column was not found.",
            )

        # ----------------------------------------------------
        # Store explicit routing metadata
        # ----------------------------------------------------

        metadata = getattr(
            assessment,
            "metadata",
            None,
        )

        if metadata is None:

            metadata = {}
            assessment.metadata = metadata

        metadata[
            "selected_taxonomy"
        ] = taxonomy_value

        metadata[
            "repair_method"
        ] = RepairMethod.LLM_BASED.value

        metadata[
            "routing_source"
        ] = "User-selected taxonomy"

        metadata[
            "layer3_method_selection"
        ] = False

        metadata[
            "proposal_only"
        ] = True

        metadata[
            "requires_user_approval"
        ] = True

        metadata[
            "require_user_approval"
        ] = True

        metadata[
            "attempt_number"
        ] = attempt_number

        metadata[
            "max_llm_attempts"
        ] = self.MAX_ATTEMPTS

        metadata[
            "review_feedback"
        ] = review_feedback

        metadata[
            "additional_information"
        ] = additional_information

        # ----------------------------------------------------
        # UNIT INCONSISTENCY
        # ----------------------------------------------------
        # Unit Inconsistency is a deterministic normalization workflow.
        # Python performs detection, canonicalization and conversion.
        # The LLM receives only aggregate conversion-group summaries and
        # produces a human-readable explanation. It never calculates or
        # replaces a numerical value.
        # ----------------------------------------------------

        if taxonomy_value == "Unit Inconsistencies":

            return self._repair_unit_inconsistencies(
                dataframe=dataframe,
                assessment=assessment,
                attempt_number=attempt_number,
                review_feedback=review_feedback,
                additional_information=additional_information,
            )

        # ----------------------------------------------------
        # Determine affected rows
        # ----------------------------------------------------

        affected_rows = self._get_affected_rows(
            dataframe=dataframe,
            assessment=assessment,
            column=column,
        )

        if not affected_rows:

            return self._no_affected_rows_result(
                dataframe=dataframe,
                assessment=assessment,
                attempt_number=attempt_number,
                review_feedback=review_feedback,
                additional_information=additional_information,
            )

        # ----------------------------------------------------
        # Medical/contextual classification
        # ----------------------------------------------------
        #
        # This is contextual information only.
        # It does NOT decide whether LLM repair is used.
        # The taxonomy already made that decision.
        # ----------------------------------------------------

        is_medical = (
            LLMPromptBuilder.is_medical_column(
                column
            )
        )

        metadata[
            "is_medical_column"
        ] = is_medical

        # ----------------------------------------------------
        # Process each affected row
        # ----------------------------------------------------
        #
        # The original implementation called the LLM sequentially
        # for every affected row. With hundreds of affected records
        # this can exceed the frontend's request timeout even though
        # each individual LLM call is valid.
        #
        # We keep the same row-level medical context and the same
        # single-row repair contract, but execute independent LLM
        # evaluations concurrently. Dataframe mutation is still done
        # sequentially below, after all LLM responses are collected.
        # This preserves the existing validation/apply behavior while
        # substantially reducing wall-clock time.
        # ----------------------------------------------------

        repaired_rows = []
        repair_failed_rows = []
        rejected_rows = []

        before_values = []
        after_values = []

        repair_details = []

        confidence_values = []
        reasons = []

        llm_errors = []

        def _process_affected_row(row_index):
            """
            Generate a concrete, executable repair for one affected row.

            A row is retried up to MAX_ATTEMPTS when the model returns an
            incomplete/non-executable proposal or when the API call fails.
            The helper validates the proposal against a temporary dataframe
            copy before returning it, so the main dataframe is mutated only
            once a valid proposal has been selected.
            """
            try:
                contextual_data = MedicalContextBuilder.build(
                    dataframe=dataframe,
                    assessment=assessment,
                    target_row=row_index,
                )
            except Exception as exc:
                return {
                    "row_index": row_index,
                    "status": "repair_failed",
                    "detail": {
                        "row_index": row_index,
                        "status": "repair_failed",
                        "reason": "Context construction failed.",
                        "error": str(exc),
                    },
                    "llm_error": str(exc),
                }

            target_record = contextual_data.get("target_record", {})
            base_prompt = LLMPromptBuilder.build(
                assessment=assessment,
                target_record=target_record,
                medical_context=contextual_data,
            )
            base_prompt = self._augment_prompt_for_taxonomy(
                prompt=base_prompt,
                taxonomy_value=taxonomy_value,
            )
            base_prompt = self._augment_prompt_for_review(
                prompt=base_prompt,
                attempt_number=attempt_number,
                review_feedback=review_feedback,
                additional_information=additional_information,
            )

            last_error = None
            last_parsed = {}
            semantic_inference_fallback = False

            for local_attempt in range(1, self.MAX_ATTEMPTS + 1):
                try:
                    prompt = base_prompt
                    if local_attempt > 1:
                        # Feed the actual validation/API failure back to the
                        # model. Previously every retry repeated essentially
                        # the same prompt, so a rejected value could be
                        # generated again on all remaining attempts.
                        failure_feedback = (
                            str(last_error).strip()
                            if last_error
                            else "The previous response was incomplete or invalid."
                        )
                        prompt = f"""
{base_prompt}

============================================================
REPAIR RETRY {local_attempt} — CORRECT THE PREVIOUS FAILURE
============================================================
The previous response for target row {row_index} was not executable.

PREVIOUS FAILURE:
{failure_feedback}

You MUST address this specific failure. Do not repeat the rejected
replacement. Re-read the complete target record and all supplied
context before proposing a different value.

For Implausible Values:
- Return one numeric replacement for the SAME measurement as the target.
- Preserve item/measurement identity and unit when supplied.
- The replacement must pass the applicable plausibility range.
- If the previous value failed plausibility or measurement compatibility,
  propose a different value that satisfies both constraints.
- Do not copy a value from a different measurement or unit.
- Use contextual evidence from the target record and supplied records;
  do not invent patient-specific facts.

For Temporal Inconsistencies, reconstruct a NEW concrete timestamp
from the complete target record and supplied contextual evidence when
an exact candidate does not exist. Do NOT require the replacement to
be present in candidate_values. NEVER return NO_VALUE or "NoValue".

For other taxonomies, return a concrete replacement value using their
existing rules.

Return JSON only with decision=REPAIR and exactly one executable repair
for target row {row_index}. The replacement_value must be non-null,
non-empty, different from the invalid original, and accompanied by
record-specific evidence.
""".strip()

                    # Semantic & Contextual must always use the dedicated
                    # semantic prompt, including retries. Do not fall back to
                    # the generic prompt because it contains conservative
                    # candidate/safety wording that conflicts with the required
                    # value-generation behavior.
                    if taxonomy_value == "Semantic & Contextual Inconsistencies":
                        prompt = self._build_semantic_inference_prompt(
                            prompt=base_prompt,
                            medical_context=contextual_data,
                            row_index=row_index,
                            column=column,
                        )

                        if local_attempt > 1:
                            prompt = f"""
{prompt}

============================================================
SEMANTIC REPAIR RETRY {local_attempt}
============================================================
The previous response did not produce an executable concrete value.

You MUST return:
- decision: "REPAIR"
- exactly one repair for target row {row_index}
- a non-empty concrete replacement_value
- evidence based only on facts present in the supplied context
- confidence between 0.0 and 1.0

First prefer a genuinely similar existing case.
If no suitable similar case exists, infer the best concrete value
from the affected target record. Do not return NO_VALUE, NoValue,
null, none, or an empty replacement.
Do not use frequency, mode, majority, or the nearest unrelated row.

Return JSON only.
""".strip()

                    raw_response = self._call_llm(prompt)
                    parsed = LLMResponseParser.parse(raw_response)
                    last_parsed = parsed

                    repairs = parsed.get("repairs") or []
                    row_repair = self._find_row_repair(
                        repairs=repairs,
                        row_index=row_index,
                    )

                    # Temporal NO_VALUE is never accepted. Force a dedicated
                    # temporal reconstruction retry using the complete target
                    # record and contextual evidence.
                    if (
                        taxonomy_value == "Temporal Inconsistencies"
                        and (
                            str(parsed.get("decision", "")).upper() == "NO_VALUE"
                            or (
                                row_repair is not None
                                and str(row_repair.get("replacement_value", "")).strip().lower()
                                == "novalue"
                            )
                        )
                    ):
                        forced_prompt = self._build_temporal_inference_prompt(
                            prompt=prompt,
                            medical_context=contextual_data,
                            row_index=row_index,
                            column=column,
                        )
                        forced_response = self._call_llm(forced_prompt)
                        forced_parsed = LLMResponseParser.parse(forced_response)
                        last_parsed = forced_parsed
                        parsed = forced_parsed
                        row_repair = self._find_row_repair(
                            repairs=forced_parsed.get("repairs") or [],
                            row_index=row_index,
                        )

                        if row_repair is None:
                            last_error = "Temporal inference retry did not return a repair proposal."
                            continue

                        if str(row_repair.get("replacement_value", "")).strip().lower() == "novalue":
                            last_error = "Temporal inference retry still returned NoValue."
                            continue

                    # If the first response is incomplete, make a focused
                    # candidate-backed retry before giving up on the row.
                    # Semantic & Contextual has its own two-stage reasoning:
                    # similar existing case first, contextual inference second.
                    # NEVER route it through the generic candidate-only retry,
                    # because that retry can force an unrelated medication/value.
                    if (
                        taxonomy_value != "Semantic & Contextual Inconsistencies"
                        and (
                            row_repair is None
                            or row_repair.get("replacement_value") is None
                            or not row_repair.get("evidence")
                        )
                    ):
                        candidate_values = contextual_data.get("candidate_values", [])
                        if candidate_values:
                            constrained_prompt = self._build_constrained_resolution_prompt(
                                prompt=prompt,
                                medical_context=contextual_data,
                                row_index=row_index,
                            )
                            constrained_response = self._call_llm(constrained_prompt)
                            constrained_parsed = LLMResponseParser.parse(constrained_response)
                            constrained_repair = self._find_row_repair(
                                repairs=constrained_parsed.get("repairs") or [],
                                row_index=row_index,
                            )
                            if constrained_repair is not None:
                                parsed = constrained_parsed
                                last_parsed = parsed
                                row_repair = constrained_repair

                    if row_repair is None:
                        last_error = "No executable repair proposal for the target row."
                        continue

                    # For Implausible Values, prevent the LLM from replacing a
                    # medical measurement with a value belonging to a different
                    # item/unit. Candidate values were pre-filtered by the context
                    # builder. If the model violates that constraint, force a
                    # candidate-only retry instead of accepting the proposal.
                    if taxonomy_value == "Implausible Values":
                        compatibility = self._validate_implausible_candidate(
                            repair=row_repair,
                            candidate_values=contextual_data.get("candidate_values", []),
                            target_record=contextual_data.get("target_record", {}),
                        )
                        if not compatibility.get("valid", False):
                            last_error = compatibility.get(
                                "reason",
                                "Replacement is not measurement-compatible with the target.",
                            )
                            constrained_prompt = self._build_constrained_resolution_prompt(
                                prompt=prompt,
                                medical_context=contextual_data,
                                row_index=row_index,
                            )
                            constrained_response = self._call_llm(constrained_prompt)
                            constrained_parsed = LLMResponseParser.parse(constrained_response)
                            constrained_repair = self._find_row_repair(
                                repairs=constrained_parsed.get("repairs") or [],
                                row_index=row_index,
                            )
                            if constrained_repair is None:
                                continue
                            row_repair = constrained_repair
                            parsed = constrained_parsed
                            last_parsed = parsed
                            compatibility = self._validate_implausible_candidate(
                                repair=row_repair,
                                candidate_values=contextual_data.get("candidate_values", []),
                                target_record=contextual_data.get("target_record", {}),
                            )
                            if not compatibility.get("valid", False):
                                last_error = compatibility.get(
                                    "reason",
                                    "Replacement is not measurement-compatible with the target.",
                                )
                                continue

                    # ----------------------------------------------------
                    # Semantic & Contextual repair
                    # ----------------------------------------------------
                    #
                    # IMPORTANT: Semantic repair has a two-stage behavior:
                    #
                    #   1. If the dataset contains a genuinely relevant
                    #      similar case, the LLM should reuse that existing
                    #      value.
                    #   2. If no relevant similar case exists, the LLM must
                    #      still generate a concrete value related to the
                    #      affected target record.
                    #
                    # Do NOT turn broad candidate retrieval into a hard
                    # whitelist. Candidate retrieval contains contextual
                    # evidence, not a deterministic list of allowed values.
                    # ----------------------------------------------------
                    if taxonomy_value == "Semantic & Contextual Inconsistencies":
                        semantic_check = self._validate_semantic_candidate(
                            repair=row_repair,
                            medical_context=contextual_data,
                        )

                        if not semantic_check.get("valid", False):
                            last_error = semantic_check.get(
                                "reason",
                                "The semantic proposal needs contextual re-evaluation.",
                            )

                            # Do NOT force the LLM to select an unrelated
                            # candidate merely because candidate_values is
                            # non-empty. Instead, explicitly ask it to:
                            #   - reuse a similar existing case when one exists;
                            #   - otherwise infer a concrete value from the
                            #     affected record itself.
                            semantic_prompt = self._build_semantic_inference_prompt(
                                prompt=prompt,
                                medical_context=contextual_data,
                                row_index=row_index,
                                column=column,
                            )
                            semantic_response = self._call_llm(
                                semantic_prompt
                            )
                            semantic_parsed = LLMResponseParser.parse(
                                semantic_response
                            )
                            semantic_repair = self._find_row_repair(
                                repairs=semantic_parsed.get("repairs") or [],
                                row_index=row_index,
                            )

                            if semantic_repair is None:
                                last_error = (
                                    "Semantic inference did not return a concrete "
                                    "replacement value for the affected record."
                                )
                                continue

                            semantic_value = semantic_repair.get(
                                "replacement_value"
                            )
                            if (
                                semantic_value is None
                                or str(semantic_value).strip() == ""
                                or str(semantic_value).strip().casefold()
                                in {"novalue", "no_value", "null", "none"}
                            ):
                                last_error = (
                                    "Semantic inference returned no concrete replacement "
                                    "value for the affected record."
                                )
                                continue

                            # The dedicated semantic inference prompt has
                            # already been instructed to search for a similar
                            # existing case first and to infer only when no
                            # suitable case exists. Its concrete proposal is
                            # therefore valid even when the replacement is a
                            # new value not present in candidate_values.
                            row_repair = semantic_repair
                            parsed = semantic_parsed
                            last_parsed = parsed
                            semantic_inference_fallback = True

                            # Mark the context so validation knows this is the
                            # explicit semantic-inference fallback rather than
                            # an unsupported arbitrary candidate.
                            contextual_data["semantic_inference_fallback"] = True

                        # When a normal existing-value candidate was selected,
                        # it has already passed the contextual validation. When
                        # the fallback generated a new value, it is intentionally
                        # allowed because the semantic prompt explicitly handles
                        # the no-similar-case path.

                    # Temporal repairs may be newly inferred. Validate only that
                    # the proposal is a concrete parseable timestamp and is not
                    # the invalid original value. Do NOT require an exact match
                    # against candidate_values.
                    if taxonomy_value == "Temporal Inconsistencies":
                        temporal_check = self._validate_temporal_repair_proposal(
                            repair=row_repair,
                            medical_context=contextual_data,
                        )
                        if not temporal_check.get("valid", False):
                            last_error = temporal_check.get(
                                "reason",
                                "The inferred temporal replacement failed validation.",
                            )
                            forced_prompt = self._build_temporal_inference_prompt(
                                prompt=prompt,
                                medical_context=contextual_data,
                                row_index=row_index,
                                column=column,
                                validation_feedback=last_error,
                            )
                            forced_response = self._call_llm(forced_prompt)
                            forced_parsed = LLMResponseParser.parse(forced_response)
                            constrained_repair = self._find_row_repair(
                                repairs=forced_parsed.get("repairs") or [],
                                row_index=row_index,
                            )
                            if constrained_repair is None:
                                continue
                            parsed = forced_parsed
                            last_parsed = parsed
                            row_repair = constrained_repair
                            temporal_check = self._validate_temporal_repair_proposal(
                                repair=row_repair,
                                medical_context=contextual_data,
                            )
                            if not temporal_check.get("valid", False):
                                last_error = temporal_check.get(
                                    "reason",
                                    "The inferred temporal replacement failed validation.",
                                )
                                continue

                    # ----------------------------------------------------
                    # Semantic proposal normalization
                    # ----------------------------------------------------
                    # A Semantic & Contextual proposal is a value-generation
                    # task. Evidence is explanatory metadata, not a whitelist
                    # of allowable values. If the model produced a concrete
                    # value but omitted the optional evidence array, derive
                    # concise evidence from facts actually present in the
                    # target record. This prevents a valid contextual value
                    # from becoming repair_failed solely because formatting
                    # metadata was incomplete.
                    if taxonomy_value == "Semantic & Contextual Inconsistencies":
                        semantic_value = row_repair.get("replacement_value")

                        if (
                            semantic_value is None
                            or str(semantic_value).strip() == ""
                            or str(semantic_value).strip().casefold()
                            in {"novalue", "no_value", "null", "none"}
                        ):
                            last_error = (
                                "Semantic repair did not provide a concrete replacement value."
                            )
                            continue

                        existing_evidence = row_repair.get("evidence", [])
                        if not isinstance(existing_evidence, list):
                            existing_evidence = [existing_evidence] if existing_evidence else []

                        existing_evidence = [
                            str(item).strip()
                            for item in existing_evidence
                            if str(item).strip()
                        ][:3]

                        if not existing_evidence:
                            target_facts = []
                            target_record = contextual_data.get("target_record", {}) or {}

                            for key, value in target_record.items():
                                if key == column:
                                    continue
                                if value is None:
                                    continue
                                text_value = str(value).strip()
                                if not text_value or text_value.casefold() in {
                                    "nan", "nat", "none", "null"
                                }:
                                    continue

                                target_facts.append(
                                    f"Target record contains {key}: {text_value}."
                                )
                                if len(target_facts) >= 3:
                                    break

                            if target_facts:
                                row_repair["evidence"] = target_facts
                            else:
                                row_repair["evidence"] = [
                                    "The replacement was inferred from the populated attributes of the affected record."
                                ]

                        # Do not manufacture a generic rationale. The LLM's
                        # record-specific explanation should be preserved as-is.
                        # If it is absent, mark the limitation explicitly so
                        # reviewers are not misled into treating a template as evidence.
                        if not str(row_repair.get("reason") or "").strip():
                            row_repair["reason"] = (
                                "The model proposed a value but did not provide a "
                                "record-specific rationale. The proposal requires "
                                "manual verification before acceptance."
                            )

                        why_this_value = row_repair.get("why_this_value", [])
                        if not isinstance(why_this_value, list):
                            why_this_value = [why_this_value] if why_this_value else []
                        row_repair["why_this_value"] = [
                            str(item).strip()
                            for item in why_this_value
                            if str(item).strip()
                        ][:3]

                    # Validate on a private copy. This catches datatype problems
                    # and original-value mismatches before the proposal is accepted.
                    validation_copy = dataframe.copy(deep=True)
                    confidence = self._safe_confidence(parsed.get("confidence", 0.0))
                    validation = self._validate_and_apply(
                        dataframe=validation_copy,
                        column=column,
                        row_index=row_index,
                        repair=row_repair,
                        confidence=confidence,
                    )

                    if validation.get("status") == "repaired":
                        return {
                            "row_index": row_index,
                            "status": "ok",
                            "parsed": parsed,
                            "repair": row_repair,
                            "confidence": confidence,
                            "validation": validation,
                            "attempts_used": local_attempt,
                        }

                    last_error = validation.get("detail", {}).get(
                        "reason", "The proposed replacement failed validation."
                    )

                except Exception as exc:
                    last_error = str(exc)

            return {
                "row_index": row_index,
                "status": "repair_failed",
                "detail": {
                    "row_index": row_index,
                    "status": "repair_failed",
                    "reason": last_error or "Repair generation failed.",
                    "why_this_value": last_parsed.get("why_this_value", []),
                    "confidence": self._safe_confidence(last_parsed.get("confidence", 0.0)),
                    "evidence": last_parsed.get("evidence", []),
                },
                "llm_error": last_error,
            }

        # Keep concurrency conservative so the repair remains compatible
        # with normal API rate limits. It can be tuned without code changes:
        #
        #   LLM_REPAIR_MAX_WORKERS=3
        #
        # Three workers are used by default to avoid request bursts while
        # still keeping a 30-row repair comfortably within the no-timeout
        # frontend workflow.
        try:
            max_workers = int(
                os.getenv(
                    "LLM_REPAIR_MAX_WORKERS",
                    "3",
                )
            )
        except (TypeError, ValueError):
            max_workers = 3

        max_workers = max(
            1,
            min(
                max_workers,
                len(affected_rows),
                12,
            ),
        )

        metadata["llm_parallel_workers"] = max_workers
        metadata["llm_parallel_processing"] = True
        metadata["llm_affected_rows"] = len(affected_rows)

        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="llm-repair",
        ) as executor:
            processed_results = list(
                executor.map(
                    _process_affected_row,
                    affected_rows,
                )
            )

        # The results are deliberately consumed in the original affected-row
        # order. This keeps repair details, audit records, and exported output
        # deterministic even though the LLM calls ran concurrently.
        for processed in processed_results:
            row_index = processed["row_index"]

            if processed["status"] == "no_value":
                validation_result = processed.get("validation", {})
                if validation_result.get("status") == "repaired":
                    if not pd.api.types.is_object_dtype(dataframe[column].dtype):
                        dataframe[column] = dataframe[column].astype(object)
                    dataframe.at[row_index, column] = "NoValue"

                    repaired_rows.append(row_index)
                    before_values.append(validation_result.get("before_value"))
                    after_values.append("NoValue")
                    repair_details.append(validation_result.get("detail", {}))
                    confidence_values.append(processed.get("confidence", 0.0))
                    continue

                repair_failed_rows.append(row_index)
                repair_details.append(
                    validation_result.get(
                        "detail",
                        {
                            "row_index": row_index,
                            "status": "repair_failed",
                            "reason": "NoValue outcome could not be applied.",
                        },
                    )
                )
                continue

            if processed["status"] != "ok":
                repair_failed_rows.append(row_index)

                detail = processed.get(
                    "detail",
                    {
                        "row_index": row_index,
                        "status": "repair_failed",
                        "reason": "LLM processing failed.",
                    },
                )

                repair_details.append(detail)

                if processed.get("llm_error"):
                    llm_errors.append(
                        {
                            "row_index": row_index,
                            "error": processed["llm_error"],
                        }
                    )

                continue

            parsed = processed["parsed"]

            # ------------------------------------------------
            # Extract response
            # ------------------------------------------------

            decision = str(
                parsed.get(
                    "decision",
                    "REPAIR",
                )
            ).upper()

            confidence = self._safe_confidence(
                parsed.get(
                    "confidence",
                    0.0,
                )
            )

            confidence_values.append(
                confidence
            )

            general_reason = str(
                parsed.get(
                    "reason",
                    "",
                )
                or ""
            )

            if general_reason:

                reasons.append(
                    general_reason
                )

            # ------------------------------------------------
            # Process a response that still needs a valid repair proposal
            # ------------------------------------------------

            if decision != "REPAIR":

                repair_failed_rows.append(
                    row_index
                )

                repair_details.append(
                    {
                        "row_index": row_index,
                        "status": "repair_failed",
                        "confidence": confidence,
                        "reason": general_reason,
                        "evidence": parsed.get(
                            "evidence",
                            [],
                        ),
                    }
                )

                continue

            # ------------------------------------------------
            # Find target-row repair
            # ------------------------------------------------

            repairs = parsed.get(
                "repairs",
                [],
            )

            row_repair = self._find_row_repair(
                repairs=repairs,
                row_index=row_index,
            )

            if row_repair is None:

                repair_failed_rows.append(
                    row_index
                )

                repair_details.append(
                    {
                        "row_index": row_index,
                        "status": "repair_failed",
                        "confidence": confidence,
                        "reason": (
                            "LLM selected REPAIR but "
                            "did not provide a valid "
                            "repair for the target row."
                        ),
                    }
                )

                continue

            # ------------------------------------------------
            # Validate and apply to proposal dataframe
            # ------------------------------------------------

            validation_result = (
                self._validate_and_apply(
                    dataframe=dataframe,
                    column=column,
                    row_index=row_index,
                    repair=row_repair,
                    confidence=confidence,
                )
            )

            if (
                validation_result["status"]
                == "repaired"
            ):

                repaired_rows.append(
                    row_index
                )

                before_values.append(
                    validation_result[
                        "before_value"
                    ]
                )

                after_values.append(
                    validation_result[
                        "after_value"
                    ]
                )

                repair_details.append(
                    validation_result[
                        "detail"
                    ]
                )

            else:

                rejected_rows.append(
                    row_index
                )

                repair_failed_rows.append(
                    row_index
                )

                repair_details.append(
                    validation_result[
                        "detail"
                    ]
                )

        # ----------------------------------------------------
        # Aggregate result
        # ----------------------------------------------------

        repaired_count = len(
            repaired_rows
        )

        average_confidence = (
            sum(confidence_values)
            / len(confidence_values)
            if confidence_values
            else 0.0
        )

        # ----------------------------------------------------
        # Build metadata
        # ----------------------------------------------------

        metadata = dict(
            getattr(
                assessment,
                "metadata",
                {},
            )
            or {}
        )

        metadata.update(
            {
                "decision": "REPAIR",
                "selected_taxonomy": taxonomy_value,
                "repair_method": (
                    RepairMethod.LLM_BASED.value
                ),
                "routing_source": (
                    "User-selected taxonomy"
                ),
                "layer3_method_selection": False,
                "target_column": column,
                "is_medical_column": is_medical,
                "total_affected_rows": len(
                    affected_rows
                ),
                "affected_rows": affected_rows,
                "repaired_rows": repaired_rows,
                "repair_failed_rows": repair_failed_rows,
                "rejected_rows": rejected_rows,
                "actual_repaired_count": repaired_count,
                "before_values": [
                    self._safe_value(
                        value
                    )
                    for value in before_values
                ],
                "after_values": [
                    self._safe_value(
                        value
                    )
                    for value in after_values
                ],
                "repair_details": repair_details,
                "llm_errors": llm_errors,
                "confidence_values": confidence_values,
                "average_confidence": round(
                    average_confidence,
                    4,
                ),
                "llm_proposed_values": [
                    self._safe_value(
                        value
                    )
                    for value in after_values
                    if not self._is_missing(
                        value
                    )
                ],
                "proposed_replacements": [
                    self._safe_value(
                        value
                    )
                    for value in after_values
                    if not self._is_missing(
                        value
                    )
                ],
                "reasoning": reasons,
                "repair_source": (
                    "LLM-Based Repair"
                ),
                "context_builder": (
                    "MedicalContextBuilder"
                ),
                "processing_mode": (
                    "ROW_BY_ROW_CONTEXTUAL"
                ),
                "attempt_number": attempt_number,
                "max_llm_attempts": self.MAX_ATTEMPTS,
                "review_feedback": review_feedback,
                "additional_information": (
                    additional_information
                ),
                "proposal_only": True,
                "requires_user_approval": True,
                "require_user_approval": True,
                "preserve_original_if_repair_failed": True,
                "semantic_value_generation": (
                    taxonomy_value
                    == "Semantic & Contextual Inconsistencies"
                ),
                "allow_guessing": (
                    taxonomy_value
                    == "Semantic & Contextual Inconsistencies"
                ),
                "require_evidence_for_repair": True,
                "next_action": (
                    "HUMAN_IN_LOOP"
                    if (
                        attempt_number >= self.MAX_ATTEMPTS
                        and repair_failed_rows
                    )
                    else (
                        "RETRY"
                        if repair_failed_rows
                        else "REVIEW_PROPOSAL"
                    )
                ),
            }
        )

        # ----------------------------------------------------
        # Human-readable message
        # ----------------------------------------------------

        if repaired_count > 0:

            if repair_failed_rows:

                message = (
                    f"LLM repair completed for "
                    f"{taxonomy_value}. "
                    f"{repaired_count} row(s) have "
                    f"proposed repairs and "
                    f"{len(repair_failed_rows)} row(s) "
                    f"remain failed and require retry/review."
                )

            else:

                message = (
                    f"LLM repair completed for "
                    f"{taxonomy_value}. "
                    f"{repaired_count} row(s) have "
                    f"proposed repairs."
                )

        else:

            message = (
                f"LLM repair evaluated "
                f"{taxonomy_value}, but no repair "
                f"could be safely proposed. "
                f"Original values were preserved."
            )

        # ----------------------------------------------------
        # Return proposal
        # ----------------------------------------------------

        return RepairResult(
            success=repaired_count > 0,
            repaired_dataframe=dataframe,
            repaired_count=repaired_count,
            repair_method=self.repair_method,
            confidence=round(
                average_confidence,
                4,
            ),
            reasoning=(
                reasons[0]
                if reasons
                else (
                    "LLM evaluated the selected "
                    "taxonomy using contextual "
                    "evidence."
                )
            ),
            recommendation=(
                RepairMethod.LLM_BASED.value
            ),
            message=message,
            before_value=(
                before_values[0]
                if before_values
                else None
            ),
            after_value=(
                after_values[0]
                if after_values
                else None
            ),
            metadata=metadata,
        )

    @staticmethod
    def _format_unit_conversion_value(value: Any) -> Any:
        """Round converted measurements to 2 decimals, preserving tiny values.

        Ordinary values use two decimal places with trailing zeros removed.
        Very small non-zero values retain three significant figures to avoid
        clinically meaningful results being rounded to zero.
        """
        try:
            number = Decimal(str(value))
            if not number.is_finite():
                return value
            if number == 0:
                return 0
            if abs(number) >= Decimal("0.01"):
                rounded = number.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            else:
                exponent = number.copy_abs().adjusted() - 2
                rounded = number.quantize(
                    Decimal("1").scaleb(exponent),
                    rounding=ROUND_HALF_UP,
                )
            result = float(rounded)
            return int(result) if result.is_integer() else result
        except (InvalidOperation, TypeError, ValueError, OverflowError):
            return value

    # ========================================================
    # UNIT INCONSISTENCIES
    # ========================================================

    def _repair_unit_inconsistencies(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
        attempt_number: int,
        review_feedback: str,
        additional_information: str,
    ) -> RepairResult:
        """Normalize every complete selected value/unit pair deterministically.

        The user selects the measurement column and its unit column. Python
        identifies the canonical unit from the selected measurement name and
        the known unit-family registry, converts each compatible complete
        pair, and updates the value and unit together. The LLM is not asked to
        calculate conversions. Unknown units and unsafe conversions are left
        untouched and clearly marked for review.
        """
        column = assessment.column_name
        metadata = dict(getattr(assessment, "metadata", {}) or {})
        combined_value_unit = bool(metadata.get("combined_value_unit", False))
        unit_column = metadata.get("unit_column") or metadata.get("selected_unit_column")
        # Recognize common value/unit schemas even when the frontend has not
        # explicitly stored the unit-column choice. OMR uses result_value /
        # unit_name; synthetic lab datasets often use lab_value / lab_unit;
        # MIMIC-IV commonly uses valuenum / valueuom.
        if not combined_value_unit and (
            not isinstance(unit_column, str) or unit_column not in dataframe.columns
        ):
            for candidate in (
                "unit_name", "lab_unit", "lab_units", "valueuom", "value_uom",
                "unit", "units", "uom", "measurement_unit", "result_unit",
            ):
                if candidate in dataframe.columns and candidate != column:
                    unit_column = candidate
                    break

        if column not in dataframe.columns:
            return self._failure_result(
                dataframe=dataframe.copy(deep=True),
                assessment=assessment,
                message="Unit repair failed.",
                error=f"Selected measurement column '{column}' was not found.",
            )

        if not combined_value_unit:
            if not isinstance(unit_column, str) or unit_column not in dataframe.columns:
                unit_column = UnitRepair._resolve_unit_column(dataframe, column, unit_column)
            if not unit_column or unit_column not in dataframe.columns or unit_column == column:
                return RepairResult(
                    success=False,
                    repaired_dataframe=dataframe.copy(deep=True),
                    repaired_count=0,
                    repair_method=self.repair_method,
                    confidence=0.0,
                    reasoning="Unit Inconsistency requires a selected measurement column and a valid unit column.",
                    recommendation=RepairMethod.LLM_BASED.value,
                    message="No valid unit column was selected or found.",
                    metadata={
                        **metadata,
                        "selected_taxonomy": "Unit Inconsistencies",
                        "unit_column": None,
                        "proposal_only": True,
                        "requires_user_approval": True,
                        "next_action": "HUMAN_IN_LOOP",
                    },
                )

        detector_metadata = {
            **metadata,
            "unit_column": unit_column,
            "combined_value_unit": combined_value_unit,
            "measurement_context": (
                metadata.get("measurement_context")
                or metadata.get("selected_measurement")
                or metadata.get("attribute")
                or next((name for name in (
                    "result_name", "lab_test", "lab_test_name", "test_name",
                    "analyte", "analyte_name", "measurement", "attribute",
                    "item_name", "itemname", "label",
                ) if name in dataframe.columns), column)
            ),
            "attribute_column": (
                metadata.get("attribute_column")
                or next((name for name in (
                    "result_name", "lab_test", "lab_test_name", "test_name",
                    "analyte", "analyte_name", "measurement", "attribute",
                    "item_name", "itemname", "label",
                ) if name in dataframe.columns), None)
            ),
            "grouping_column": None,
            "selected_grouping_column": None,
        }
        proposal, _, detection = UnitRepair.apply_global_column_normalization(
            dataframe=dataframe,
            value_column=column,
            metadata=detector_metadata,
        )
        proposal = dataframe.copy(deep=True)
        resolved_unit_column = detection.get("unit_column") or unit_column

        # Pandas StringDtype rejects numeric assignments (for example, assigning
        # 70.0 into a column loaded as dtype "str"). Use object storage for the
        # proposal's value column so deterministic numeric conversions are safe.
        # The original dataframe remains untouched until the proposal is approved.
        if not combined_value_unit:
            proposal[column] = proposal[column].astype(object)
            if resolved_unit_column and resolved_unit_column in proposal.columns:
                proposal[resolved_unit_column] = proposal[resolved_unit_column].astype(object)
        detail_by_row = {
            item.get("row_index"): item
            for item in (detection.get("repair_details") or [])
            if isinstance(item, dict) and item.get("row_index") is not None
        }
        # Normalize ALL complete pairs, not only rows flagged by the detector.
        # This guarantees that already-valid rows stay intact while every
        # compatible unit variant is converted to its canonical representation.
        rows_to_process = list(detection.get("complete_pair_rows") or [])
        if not rows_to_process:
            rows_to_process = list(detection.get("detected_rows") or [])

        proposed_rows = []
        unchanged_rows = []
        failed_rows = []
        before_values = []
        after_values = []
        proposed_replacements = []
        repair_details = []

        measurement_context = str(detector_metadata.get("measurement_context") or column)

        # MIMIC-IV uses d_items.csv for chartevents and d_labitems.csv for
        # labevents. UnitRepair resolves the matching dictionary based on the
        # uploaded table shape, or uses an explicitly supplied itemid map/path.
        itemid_label_map = UnitRepair._load_mimic_itemid_labels(
            dataframe,
            metadata,
        )

        def _canonical_for_lab_label(label):
            # Label-specific targets override generic unit-family defaults.
            # Conversion remains deterministic and is validated below by
            # UnitRepair._conversion; the LLM never chooses a target unit.
            return UnitRepair._mimic_canonical_unit_for_label(label)

        for row_index in rows_to_process:
            if row_index not in dataframe.index:
                continue
            detail = dict(detail_by_row.get(row_index, {}))
            original_value = dataframe.at[row_index, column]
            raw_unit = None if combined_value_unit else dataframe.at[row_index, resolved_unit_column]

            # OMR datasets identify each measurement in result_name (e.g.
            # "Weight") while unit_name contains the observed unit (e.g.
            # "Lbs"). Use that row-specific label to select kg for weight
            # and cm for height, rather than falling back to generic grams.
            row_measurement_context = measurement_context
            # Use row-level measurement identity when available. This supports
            # OMR result_name, synthetic lab_test/analyte columns, and MIMIC
            # labels, while retaining the selected value column as a fallback.
            for context_column in (
                "result_name", "lab_test", "lab_test_name", "test_name",
                "analyte", "analyte_name", "measurement", "attribute",
                "item_name", "itemname", "label",
            ):
                if context_column in dataframe.columns:
                    context_value = dataframe.at[row_index, context_column]
                    if not UnitRepair._is_missing(context_value):
                        row_measurement_context = str(context_value).strip()
                        break
            # Blood pressure is a paired systolic/diastolic measurement
            # (for example, "110/70"), not a single numeric quantity.
            # Never pass it through scalar unit conversion, which could turn
            # the pair into a meaningless number such as 1.57. Preserve the
            # reading and use mmHg as its canonical unit.
            is_blood_pressure = bool(
                re.search(r"blood\s*pressure|\bbp\b", row_measurement_context, re.IGNORECASE)
            )
            bp_match = re.fullmatch(
                r"\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*",
                str(original_value) if not UnitRepair._is_missing(original_value) else "",
            )
            if is_blood_pressure and bp_match:
                source_unit = UnitRepair._normalize_unit(raw_unit)
                if source_unit in (None, "mmHg"):
                    if not combined_value_unit and resolved_unit_column:
                        proposal.at[row_index, resolved_unit_column] = "mmHg"
                    unit_changed = source_unit != "mmHg"
                    if unit_changed:
                        proposed_rows.append(row_index)
                        before_values.append(self._safe_value(original_value))
                        after_values.append(self._safe_value(original_value))
                        proposed_replacements.append({
                            "row_index": row_index,
                            "original_value": self._safe_value(original_value),
                            "replacement_value": self._safe_value(original_value),
                            "original_unit": self._safe_value(raw_unit),
                            "replacement_unit": "mmHg",
                        })
                    else:
                        unchanged_rows.append(row_index)
                    repair_details.append({
                        **detail,
                        "row_index": row_index,
                        "status": "proposed" if unit_changed else "unchanged",
                        "original_value": self._safe_value(original_value),
                        "replacement_value": self._safe_value(original_value),
                        "source_unit": self._safe_value(raw_unit),
                        "canonical_unit": "mmHg",
                        "replacement_unit": "mmHg",
                        "reason": (
                            "Blood pressure is a systolic/diastolic pair; the reading was preserved "
                            "without numeric conversion and its unit set to mmHg."
                            if unit_changed else
                            "Blood pressure is already expressed as a systolic/diastolic pair in mmHg; no conversion was needed."
                        ),
                        "conversion_source": "blood_pressure_pair_preservation",
                        "confidence": 1.0,
                        "requires_human_review": False,
                        "proposal_only": True,
                    })
                    continue

                failed_rows.append(row_index)
                repair_details.append({
                    **detail,
                    "row_index": row_index,
                    "status": "needs_review",
                    "original_value": self._safe_value(original_value),
                    "source_unit": self._safe_value(raw_unit),
                    "replacement_value": None,
                    "replacement_unit": None,
                    "reason": f"Blood pressure unit '{raw_unit}' is not safely convertible; original reading was preserved for review.",
                    "requires_human_review": True,
                })
                continue

            numeric_value, embedded_unit = UnitRepair._extract_numeric_and_embedded_unit(original_value)
            source_unit = embedded_unit or UnitRepair._normalize_unit(raw_unit)
            if not source_unit:
                failed_rows.append(row_index)
                repair_details.append({
                    **detail,
                    "row_index": row_index,
                    "status": "needs_review",
                    "original_value": self._safe_value(original_value),
                    "source_unit": self._safe_value(raw_unit),
                    "replacement_value": None,
                    "replacement_unit": None,
                    "reason": "The source unit is missing or could not be recognized; original data was preserved.",
                    "requires_human_review": True,
                })
                continue
            if numeric_value is None or not math.isfinite(float(numeric_value)):
                failed_rows.append(row_index)
                repair_details.append({
                    **detail,
                    "row_index": row_index,
                    "status": "needs_review",
                    "original_value": self._safe_value(original_value),
                    "source_unit": source_unit,
                    "replacement_value": None,
                    "replacement_unit": None,
                    "reason": "The measurement is not a finite numeric value; original data was preserved.",
                    "requires_human_review": True,
                })
                continue

            # If the dataset explicitly labels the expected unit family, treat
            # that label as a safety constraint. Never convert a row whose
            # stated family conflicts with its actual source unit.
            declared_family = None
            family_column = metadata.get("unit_family_column")
            if not family_column and "unit_family" in dataframe.columns:
                family_column = "unit_family"
            if isinstance(family_column, str) and family_column in dataframe.columns:
                family_value = dataframe.at[row_index, family_column]
                if not UnitRepair._is_missing(family_value):
                    declared_family = str(family_value).strip().casefold().replace("-", "_").replace(" ", "_")
            source_family = UnitRepair._medical_unit_family(source_unit, row_measurement_context)
            family_aliases = {
                "mass": {"mass"},
                "volume": {"volume"},
                "concentration": {"concentration_mass_mg", "concentration_mass_ug", "concentration_mass_ng", "concentration_mass_pg", "concentration_mass_g"},
                "activity": {"activity"},
            }
            if declared_family in family_aliases and source_family not in family_aliases[declared_family]:
                failed_rows.append(row_index)
                repair_details.append({
                    **detail,
                    "row_index": row_index,
                    "status": "needs_review",
                    "original_value": self._safe_value(original_value),
                    "source_unit": source_unit,
                    "replacement_value": None,
                    "replacement_unit": None,
                    "reason": f"Declared unit family '{declared_family}' conflicts with source unit '{source_unit}'; original pair was preserved.",
                    "requires_human_review": True,
                })
                continue

            # Dosage-specific canonical units are selected by the actual unit
            # dimension. This avoids normalizing small medication doses to g,
            # where fixed-decimal formatting can erase the dose.
            context_key = row_measurement_context.casefold().replace("_", " ").replace("-", " ")
            context_key = re.sub(r"\s+", " ", context_key).strip()
            if any(token in context_key for token in ("dose", "dosage", "medication")):
                source_norm = UnitRepair._normalize_unit(source_unit)
                if source_norm in {"kg", "g", "mg", "µg", "ng", "pg", "lb"}:
                    target_unit = "mg"
                elif source_norm in {"L", "mL"}:
                    target_unit = "mL"
                elif source_norm in {"g/L", "g/dL", "mg/L", "mg/dL", "mg/mL", "µg/L", "µg/dL", "ng/L", "ng/mL", "ng/dL", "pg/L", "pg/mL"}:
                    target_unit = "mg/mL"
                else:
                    target_unit = UnitRepair._medical_canonical_unit(source_unit, row_measurement_context)
            else:
                target_unit = UnitRepair._medical_canonical_unit(source_unit, row_measurement_context)

            # Preserve picograms exactly as requested: do not normalize a
            # source unit of pg to grams through the generic mass-family rule.
            # This applies even when d_labitems metadata is unavailable.
            if UnitRepair._normalize_unit(source_unit) == "pg":
                target_unit = "pg"

            # Override generic family defaults with a clinically appropriate
            # canonical unit when this row's MIMIC-IV itemid label is known.
            itemid_label = None
            if "itemid" in dataframe.columns and itemid_label_map:
                raw_itemid = dataframe.at[row_index, "itemid"]
                if not UnitRepair._is_missing(raw_itemid):
                    try:
                        itemid_key = str(int(float(str(raw_itemid).strip())))
                    except (TypeError, ValueError, OverflowError):
                        itemid_key = str(raw_itemid).strip()
                    itemid_label = itemid_label_map.get(itemid_key)
                    if itemid_label:
                        # Use the actual MIMIC item label as analyte context for
                        # analyte-specific deterministic conversions (e.g. a
                        # glucose mmol/L -> mg/dL conversion). itemid itself is
                        # an identifier, not a measurement name.
                        row_measurement_context = itemid_label
            lab_target = _canonical_for_lab_label(itemid_label)
            if lab_target:
                target_unit = lab_target

            # OMR-specific canonical targets are explicit: weight -> kg and
            # height -> cm. Blood pressure is handled above as a paired value
            # and must never enter scalar conversion.
            context_key_omr = re.sub(
                r"\s+", " ",
                str(row_measurement_context or "").casefold().replace("_", " ").replace("-", " ")
            ).strip()
            source_norm_omr = UnitRepair._normalize_unit(source_unit)
            if any(token in context_key_omr for token in ("bmi", "body mass index")):
                # BMI is already a derived quantity. Normalize only the unit
                # spelling; never apply a mass/length conversion to its value.
                if source_norm_omr in {"kg/m2", "kg/m²", "kg per m2", "kg per m²"}:
                    target_unit = "kg/m²"
            elif "weight" in context_key_omr and source_norm_omr in {"lb", "kg", "g", "mg"}:
                target_unit = "kg"
            elif "height" in context_key_omr and source_norm_omr in {"in", "m", "cm", "mm"}:
                target_unit = "cm"

            # Keep pg as pg even after applying analyte-specific defaults.
            if UnitRepair._normalize_unit(source_unit) == "pg":
                target_unit = "pg"

            # MCH results are conventionally reported in pg. If the source is
            # already pg, preserve both value and unit exactly; do not route
            # through any generic mass-unit canonicalization.
            normalized_label = re.sub(
                r"[^a-z0-9]+", " ", str(itemid_label or "").casefold()
            ).strip()
            normalized_source_unit = UnitRepair._normalize_unit(source_unit)
            if (
                (normalized_label == "mch"
                 or "mean corpuscular hemoglobin" in normalized_label
                 or "mean corpuscular haemoglobin" in normalized_label)
                and normalized_source_unit == "pg"
            ):
                target_unit = "pg"

            # Do not fall back to a generic unit-family default for generic
            # MIMIC valuenum rows if the analyte identity cannot be resolved.
            if not target_unit and not (
                str(column).strip().lower() == "valuenum"
                and "itemid" in dataframe.columns
                and not itemid_label
                and not metadata.get("measurement_context")
                and not metadata.get("selected_measurement")
                and not metadata.get("attribute")
            ):
                target_unit = UnitRepair._global_canonical_unit(source_unit)
            if not target_unit:
                failed_rows.append(row_index)
                repair_details.append({
                    **detail,
                    "row_index": row_index,
                    "status": "needs_review",
                    "original_value": self._safe_value(original_value),
                    "source_unit": source_unit,
                    "replacement_value": None,
                    "replacement_unit": None,
                    "reason": f"No safe canonical unit is registered for '{source_unit}'; original data was preserved.",
                    "requires_human_review": True,
                })
                continue

            converted_value, conversion_ok, conversion_reason = UnitRepair._conversion(
                float(numeric_value), source_unit, str(target_unit), row_measurement_context
            )
            if not conversion_ok or converted_value is None or not math.isfinite(float(converted_value)):
                failed_rows.append(row_index)
                repair_details.append({
                    **detail,
                    "row_index": row_index,
                    "status": "needs_review",
                    "original_value": self._safe_value(original_value),
                    "source_unit": source_unit,
                    "canonical_unit": target_unit,
                    "replacement_value": None,
                    "replacement_unit": None,
                    "reason": "No safe deterministic conversion was available; original data was preserved.",
                    "validation_notes": conversion_reason,
                    "requires_human_review": True,
                })
                continue

            converted_value = self._format_unit_conversion_value(converted_value)
            if float(converted_value).is_integer():
                converted_value = int(converted_value)
            if combined_value_unit:
                replacement_value = f"{converted_value} {target_unit}"
                proposal.at[row_index, column] = replacement_value
                value_changed = str(original_value).strip() != replacement_value
            else:
                replacement_value = converted_value
                proposal.at[row_index, column] = converted_value
                proposal.at[row_index, resolved_unit_column] = str(target_unit)
                try:
                    value_changed = not math.isclose(float(numeric_value), float(converted_value), rel_tol=1e-12, abs_tol=1e-12)
                except (TypeError, ValueError):
                    value_changed = True
                raw_unit_text = str(raw_unit).strip() if raw_unit is not None else ""
                unit_changed = raw_unit_text != str(target_unit)
                value_changed = value_changed or unit_changed

            record_detail = {
                **detail,
                "row_index": row_index,
                "original_value": self._safe_value(original_value),
                "source_unit": source_unit,
                "original_unit": self._safe_value(raw_unit) if not combined_value_unit else source_unit,
                "canonical_unit": str(target_unit),
                "replacement_value": self._safe_value(converted_value),
                "replacement_unit": str(target_unit),
                "conversion": conversion_reason,
                "conversion_source": "deterministic_python",
                "confidence": 1.0,
                "requires_human_review": False,
                "proposal_only": True,
            }
            if value_changed:
                proposed_rows.append(row_index)
                before_values.append(self._safe_value(original_value))
                after_values.append(self._safe_value(replacement_value))
                proposed_replacements.append({
                    "row_index": self._safe_value(row_index),
                    "original_value": self._safe_value(original_value),
                    "original_unit": self._safe_value(raw_unit) if not combined_value_unit else source_unit,
                    "replacement_value": self._safe_value(converted_value),
                    "replacement_unit": str(target_unit),
                })
                record_detail.update({
                    "status": "proposed",
                    "reason": f"Converted {source_unit} to canonical unit {target_unit} using a deterministic conversion rule.",
                })
            else:
                unchanged_rows.append(row_index)
                record_detail.update({
                    "status": "unchanged",
                    "reason": f"The value already uses canonical unit {target_unit}; no change was needed.",
                })
            repair_details.append(record_detail)

        result_metadata = {
            **detection,
            **metadata,
            "selected_taxonomy": "Unit Inconsistencies",
            "repair_method": RepairMethod.LLM_BASED.value,
            "target_column": column,
            "unit_column": resolved_unit_column,
            "combined_value_unit": combined_value_unit,
            "measurement_context": measurement_context,
            "repair_strategy": "Deterministic Canonical Unit Normalization",
            "canonical_unit_source": (
                "MIMIC-IV d_items/d_labitems item label plus deterministic unit registry"
                if itemid_label_map
                else "Context-aware deterministic unit registry; item labels unavailable, so unsupported or ambiguous conversions are held for review"
            ),
            "itemid_label_lookup_used": bool(itemid_label_map),
            "itemid_label_map_size": len(itemid_label_map),
            "rule_based_detection": True,
            "python_performs_conversion": True,
            "llm_must_not_calculate_conversion": True,
            "llm_role": "Explanation only; Python alone determines canonical units and calculates conversions",
            "global_selected_pair_scan": True,
            "scanned_rows": len(dataframe),
            "complete_pair_count": len(rows_to_process),
            "detected_rows": list(detection.get("detected_rows") or []),
            "affected_rows": list(detection.get("detected_rows") or []),
            "repaired_rows": proposed_rows,
            "proposed_rows": proposed_rows,
            "unchanged_rows": unchanged_rows,
            "repair_failed_rows": failed_rows,
            "actual_repaired_count": len(proposed_rows),
            "total_affected_rows": len(proposed_rows),
            "repair_details": repair_details,
            "unit_normalization_details": repair_details,
            "before_values": before_values,
            "after_values": after_values,
            "proposed_replacements": proposed_replacements,
            "proposal_only": True,
            "requires_user_approval": True,
            "require_user_approval": True,
            "preserve_original_if_repair_failed": True,
            "next_action": "REVIEW_PROPOSAL" if proposed_rows else ("HUMAN_IN_LOOP" if failed_rows else "NO_CHANGE_REQUIRED"),
            "failed_count": len(failed_rows),
            "unchanged_count": len(unchanged_rows),
        }

        # The LLM may explain the already-computed results, but it must never
        # supply, alter, or recalculate replacement values or canonical units.
        explanation_prompt = (
            "Explain the following deterministic unit-normalization results for a thesis reviewer. "
            "Python has already calculated and validated every conversion. Do not calculate, suggest, "
            "change, or output any replacement values or units. Explain only the purpose of canonical "
            "unit normalization, the rule-based process, and the handling of rows requiring review. "
            "Use 2-4 concise sentences.\n\n"
            f"Measurement column: {column}\n"
            f"Unit column: {resolved_unit_column if not combined_value_unit else 'embedded in value'}\n"
            f"Measurement context: {measurement_context}\n"
            f"Rows proposed for normalization: {len(proposed_rows)}\n"
            f"Rows already canonical/unchanged: {len(unchanged_rows)}\n"
            f"Rows preserved for review: {len(failed_rows)}\n"
            "Do not repeat or generate individual row values, conversion examples, or unit pairs."
        )
        try:
            explanation = str(self._call_llm(explanation_prompt) or "").strip()
            # Do not expose raw JSON or empty model output as an explanation.
            if explanation.startswith("```"):
                explanation = re.sub(r"^```(?:\w+)?\s*|\s*```$", "", explanation).strip()
            result_metadata["llm_explanation"] = explanation or (
                "Python applied deterministic conversion rules and retained unsupported or incomplete pairs for review."
            )
            result_metadata["llm_explanation_only"] = True
        except Exception as exc:
            result_metadata["llm_explanation"] = (
                "Python applied deterministic conversion rules. The optional LLM explanation was unavailable; "
                "conversion results are unaffected."
            )
            result_metadata["llm_explanation_error"] = str(exc)
            result_metadata["llm_explanation_only"] = True

        if proposed_rows:
            message = f"Canonical unit normalization proposed for {len(proposed_rows)} row(s). Review the changes before accepting them."
        elif failed_rows:
            message = f"No safe unit conversion was available for {len(failed_rows)} row(s); those original values were preserved for review."
        else:
            message = "All complete value/unit pairs already use their canonical units. No changes were needed."

        reasoning = next(
            (item.get("reason") for item in repair_details if item.get("status") == "proposed"),
            "Unit pairs were checked against the deterministic canonical-unit registry.",
        )
        return RepairResult(
            # A complete assessment is not a repair failure just because all
            # rows are already canonical or some rows were safely held for
            # review. Keep repaired_count tied strictly to actual changes.
            success=bool(proposed_rows or unchanged_rows or failed_rows),
            repaired_dataframe=proposal,
            repaired_count=len(proposed_rows),
            repair_method=self.repair_method,
            confidence=1.0 if proposed_rows else (0.75 if unchanged_rows else 0.0),
            reasoning=reasoning,
            recommendation=RepairMethod.LLM_BASED.value,
            message=message,
            before_value=before_values[0] if before_values else None,
            after_value=after_values[0] if after_values else None,
            metadata=result_metadata,
        )

    # ========================================================
    # TAXONOMY PROMPT AUGMENTATION
    # ========================================================

    @staticmethod
    def _augment_prompt_for_taxonomy(
        prompt: str,
        taxonomy_value: str,
    ) -> str:
        """
        Tell the LLM which taxonomy the user selected.

        The LLM must reason within this taxonomy and must not
        choose another taxonomy.
        """

        if taxonomy_value == "Implausible Values":

            instructions = """
The user selected the taxonomy: Implausible Values.

Do NOT classify the problem into another taxonomy.

Determine whether the selected value is clinically or
domain-wise implausible using only the supplied evidence.

If a repair is justified, propose the safest context-supported
replacement estimate. The system should reason over the COMPLETE
affected record, not only the isolated numeric value. A plausible
number is not automatically the correct repair, so explain the
record-specific evidence and keep confidence calibrated.

For medical numerical measurements, the replacement MUST represent
the same measurement as the target. Treat measurement identity
(itemid/item_id/concept/test identifier when supplied) and unit
(valueuom/unit when supplied) as hard constraints.

NEVER replace a target measured in bpm with a value from mmHg, %,
mg/dL, mL, °C, or another unit. NEVER use a value from a different
itemid merely because it occurs at the same charttime.

When compatible candidate_values are supplied, first assess whether
any candidate is genuinely relevant to the target record. Prefer a
candidate supported by the strongest combination of same measurement,
same unit, same patient/admission, and temporal proximity. However,
candidate_values are contextual evidence, NOT a hard whitelist: if no
candidate is sufficiently relevant, infer a new plausible value from
the target record and supplied clinical/contextual evidence.

Use all populated fields in the target record together. Consider the
patient/admission context, related measurements, age or other relevant
clinical attributes when supplied, and the target measurement's unit.
Never borrow a number from another measurement or unit. Do not use
frequency, mode, majority vote, or random values. If the supplied
context cannot support an exact original value, return the most
reasonable evidence-based estimate and state the uncertainty.
"""

        elif taxonomy_value == "Temporal Inconsistencies":

            instructions = """
The user selected the taxonomy: Temporal Inconsistencies.

Do NOT classify the problem into another taxonomy.

This is a CONTEXT-AWARE TEMPORAL RECONSTRUCTION task. The target
timestamp may be newly inferred; it does not need to already exist
as an exact candidate value.

Use ALL populated attributes of the target record together, including
admission type, disease/diagnosis, procedures, treatments, medications,
clinical events, encounter information, and all relevant timestamps.
Use related patient/admission/temporal records as supplementary evidence.

Infer the most plausible concrete replacement timestamp that restores
temporal consistency. Explain the inference using facts in the supplied
context. Do not use frequency, mode, majority vote, random dates, or
unrelated patient facts.

HARD TEMPORAL CONSTRAINTS:
- If the target column is a discharge-time field and an admission-time
  field is present for the same target record, the replacement discharge
  timestamp MUST be strictly later than admission. It MUST NOT be equal
  to or earlier than admission.
- If the target column is an end-time field and a corresponding start-time
  field is present, the replacement end timestamp MUST NOT be earlier than
  the start timestamp.
- If the target column is a start-time field and a corresponding end-time
  field is present, the replacement start timestamp MUST NOT be later than
  the end timestamp.
- If a reliable terminal/death indicator is present and a death timestamp
  is available for the same target record, a replacement discharge
  timestamp MUST NOT be later than the death timestamp.
- If an explicit ED departure/out timestamp is present for the same
  encounter, a replacement hospital discharge timestamp MUST NOT be
  earlier than that ED departure/out timestamp.
- ALL applicable constraints above must hold for the final replacement.
- Do NOT blindly add or subtract a fixed number of hours.
- Do NOT blindly copy the admission timestamp.
- A timestamp is invalid even if it appears clinically plausible when it
  violates any applicable hard temporal constraint.

ALWAYS return REPAIR with a concrete timestamp. NEVER return NO_VALUE
or the literal replacement value "NoValue" for this taxonomy.
"""

        elif taxonomy_value == "Semantic & Contextual Inconsistencies":

            instructions = """
The user selected the taxonomy:
Semantic & Contextual Inconsistencies.

Do NOT classify the problem into another taxonomy.

This is a CONTEXT-AWARE LLM VALUE PREDICTION task.

The TARGET RECORD is the PRIMARY input. Use ALL populated
attributes of that record together to predict the missing or
inconsistent semantic/textual value.

Related patient, admission, linked, and temporal records are
SUPPLEMENTARY evidence only. A related record containing the
target value is NOT required.

Do NOT use mode, frequency, majority vote, popularity, mean,
median, or any statistical imputation.

General medical knowledge MAY be used to interpret clinical
relationships among facts explicitly present in the target
record. Do not invent patient-specific facts.

When a best semantic prediction can be generated, RETURN THE
PREDICTED VALUE as a REPAIR proposal. The proposal is not the
final safety/approval decision; downstream HITL may accept,
modify, or reject it.

Do NOT return REPAIR solely because candidate_values are
empty or related records do not contain the target value.

If uncertainty exists, represent it with a lower confidence
score and a clear explanation rather than using REPAIR as
a default.
"""

        elif taxonomy_value == "Unit Inconsistencies":

            instructions = """
The user selected the taxonomy: Unit Inconsistencies.

Do NOT classify the problem into another taxonomy.

Python has performed rule-based detection only. It has NOT converted
or modified the measurement value or its unit.

For each detected row, propose BOTH:
- replacement_value: a finite numeric value for the same measurement;
- replacement_unit: the unit that belongs with that numeric value.

When the measurement identity and source/target units make the conversion
unambiguous, calculate the conversion and preserve the physical quantity:
the numeric value and unit must be converted together. Do not change only
the unit or only the number. Treat any canonical-unit hint from Python as
detection metadata, not as an authoritative conversion result.

Do not normalize unrelated measurements or alter rows that were not flagged.
If the measurement identity or conversion is ambiguous, do not invent a
number; return NEEDS_REVIEW with null replacement_value and replacement_unit.
Explain the conversion relationship or uncertainty, and provide calibrated
confidence and evidence grounded in the supplied row context.
"""

        else:

            instructions = """
The user-selected taxonomy must be preserved.
Do not change or infer a different taxonomy.
"""

        return f"""
{prompt}

============================================================
USER-SELECTED TAXONOMY
============================================================

{taxonomy_value}

============================================================
TAXONOMY-SPECIFIC INSTRUCTIONS
============================================================

{instructions}

============================================================
FINAL SEMANTIC PROPOSAL OVERRIDE
============================================================

If the selected taxonomy is Semantic & Contextual Inconsistencies:

- Generate a concrete replacement_value from the target
  record's populated attributes whenever possible.
- The target record is the primary evidence.
- Related candidate values are optional.
- Do not use mode/frequency/statistical imputation.
- Do not stop at REPAIR solely because related records
  contain no target value.
- The proposal can be accepted, modified, or rejected by
  the downstream execution mode.

============================================================
END TAXONOMY-SPECIFIC INSTRUCTIONS
============================================================
"""

    # ========================================================
    # REVIEW / RETRY PROMPT
    # ========================================================

    @staticmethod
    def _augment_prompt_for_review(
        prompt: str,
        attempt_number: int,
        review_feedback: str,
        additional_information: str,
    ) -> str:
        """
        Add human review information to the next LLM attempt.
        """

        feedback_text = (
            review_feedback
            or
            "No previous rejection feedback was provided."
        )

        information_text = (
            additional_information
            or
            "No additional information was provided by the user."
        )

        return f"""
{prompt}

============================================================
HYBRID REPAIR REVIEW STATE
============================================================

This is LLM repair attempt {attempt_number} of {LLMRepair.MAX_ATTEMPTS}.

Previous user feedback:
{feedback_text}

Additional information supplied by the user:
{information_text}

RETRY RULES

- Treat previous feedback as additional information to investigate.
- Do not blindly follow feedback if it conflicts with supplied records.
- Re-evaluate the target row using the supplied evidence.
- Do not use frequency, mode, statistical imputation, or majority vote.
- Do not invent values.
- If evidence does not support a defensible repair, return REPAIR with the best supported replacement value.
- If you return REPAIR, provide:
    row_index
    original_value
    replacement_value
    reason
    evidence
    confidence
- Evidence must describe facts visible in the supplied context.
- Return valid JSON only.

============================================================
END HYBRID REVIEW STATE
============================================================
"""

    # ========================================================
    # SEMANTIC INFERENCE RETRY
    # ========================================================

    @staticmethod
    def _build_semantic_inference_prompt(
        prompt: str,
        medical_context: Dict[str, Any],
        row_index: Any,
        column: str,
    ) -> str:
        """
        Build a STANDALONE Semantic & Contextual value-generation
        prompt.

        Important:
            The original generic repair prompt is intentionally NOT
            embedded here. It contains conservative generic rules
            such as "never guess" and "return REPAIR when
            evidence is insufficient". Those rules conflict with
            the intended semantic proposal behavior.

        This pass is a proposal generator:
            complete target record
                    ↓
              LLM semantic reasoning
                    ↓
             concrete replacement
                    ↓
              downstream HITL/auto
        """

        target_record = medical_context.get(
            "target_record",
            {},
        )

        supplementary = {
            "same_patient_records": medical_context.get(
                "same_patient_records",
                [],
            ),
            "same_admission_records": medical_context.get(
                "same_admission_records",
                [],
            ),
            "linked_records": medical_context.get(
                "linked_records",
                [],
            ),
            "temporal_records": medical_context.get(
                "temporal_records",
                [],
            ),
            "candidate_values": medical_context.get(
                "candidate_values",
                [],
            ),
        }

        return f"""
You are performing LLM-based repair for a healthcare data-quality
system.

============================================================
TASK
============================================================

Taxonomy:
Semantic & Contextual Inconsistencies

Target column:
{column}

Target row:
{row_index}

The target value in this row is missing or semantically
inconsistent and needs an LLM-generated repair proposal.

============================================================
PRIMARY TARGET RECORD
============================================================

The COMPLETE POPULATED TARGET RECORD is the PRIMARY input.

Use every populated attribute below that is relevant to the
clinical meaning of the target column.

{json.dumps(
    target_record,
    indent=2,
    ensure_ascii=False,
    default=str,
)}

============================================================
SUPPLEMENTARY RECORD EVIDENCE
============================================================

The following records are OPTIONAL supporting evidence. They are used to
find a SIMILAR EXISTING CASE before any new value is inferred:

{json.dumps(
    supplementary,
    indent=2,
    ensure_ascii=False,
    default=str,
)}

============================================================
SEMANTIC REPAIR POLICY
============================================================

This is NOT statistical imputation.

The repair must follow this exact decision order:

STEP 1 — SEARCH FOR A SIMILAR EXISTING CASE
- Examine the existing records supplied in the context.
- Compare the affected target record with other records using the
  populated attributes that describe the case.
- Look for records with a similar combination/pattern of attributes,
  not merely a nearby row or a common medication.
- If a genuinely similar existing case is found and its selected-column
  value is clear, reuse that existing value.

STEP 2 — IF NO SIMILAR CASE EXISTS, INFER A VALUE
- Do NOT return NO_VALUE, NoValue, null, or an empty replacement merely
  because no similar existing case was found.
- Instead, use the populated attributes of the affected target record
  and relevant clinical relationships to generate the most reasonable
  concrete value for the selected column.
- The generated value must be related to THIS affected record.
- This is semantic/contextual inference, not frequency-based imputation.

NEVER:
- use the target-column mode;
- use frequency or majority vote;
- choose the most common value;
- choose a medication merely because it is temporally closest;
- choose a medication merely because it appears in the same admission;
- copy a value without checking whether the supporting record resembles
  the target case;
- invent patient-specific facts absent from the supplied target record.

DO:
- reason across the populated attributes of the target record;
- compare multiple supplied records before selecting an existing value;
- treat repeated similar cases as stronger evidence than one nearby
  unrelated record;
- use symptoms, history, findings, demographics, vitals, laboratory
  results, medications, procedures, treatments, encounter information,
  and other supplied clinical attributes when available;
- use general medical knowledge only to interpret relationships among
  facts explicitly present in the target record;
- when no similar case exists, make the best concrete semantic prediction
  for the affected record instead of failing the repair.

============================================================
MANDATORY RECORD-SPECIFIC EXPLANATION
============================================================

The explanation is a core output, not optional metadata.

For THIS target row, write a concise explanation for a non-technical user.
Use natural, plain language. Do NOT expose raw JSON, Python/list syntax,
internal field names (such as clinical_note= or candidate_values=[]), or
technical metadata in the user-facing explanation. Translate field names
into readable phrases such as "the clinical note says" or "the medication
record lists".

Return exactly 3 distinct `why_this_value` points. Each point must be one
complete, concise sentence (prefer 12-22 words); never cut a sentence off or
use ellipses. The three points must answer why THIS value was proposed:
1. TARGET-ROW FACT: name the actual fact in the affected row and explain how
   it supports the proposed value for the selected column.
2. STRONGEST SUPPORT: cite one specific, actually supplied field/value or a
   genuinely comparable record, and explain its relevance. Do not merely list
   a medication or repeat the clinical note without explaining the link.
3. LIMITATION: state the most important missing or conflicting information,
   or say briefly when the supplied facts directly support the value and no
   material limitation is apparent. Do not invent uncertainty or certainty.

Use natural language, not raw JSON, Python/list syntax, internal field names,
empty-record lists, or generic phrases such as "most compatible replacement."
Do not repeat the same fact across points. Distinguish direct evidence from
contextual clues and inference. Never invent facts, diagnoses, routes,
frequencies, laboratory results, or supporting rows. A medication's general
use, temporal proximity, or presence in the same admission does not prove a
specific diagnosis or dose. If evidence is indirect or incomplete, say so
plainly; do not present the proposal as confirmed ground truth.

The purpose of this step is to GENERATE A VALUE PROPOSAL.
It is NOT the final safety or approval decision.

The downstream workflow handles:
- Human-in-the-Loop acceptance;
- Human modification;
- Human rejection;
- Fully Automatic execution when that mode is selected.

Therefore, do not turn proposal generation into a safety gate.

============================================================
MANDATORY OUTPUT BEHAVIOR
============================================================

For this Semantic & Contextual task, ALWAYS attempt to return a
concrete replacement value for the affected record.

First search the supplied existing records for a similar case.
If a similar case exists, reuse its selected-column value.
If no similar case exists, infer a new concrete value from the
target record and supplied clinical/contextual information.

NEVER fail merely because candidate_values is empty, because the
existing candidates are not sufficiently similar, or because no
related record contains the exact target value.

NEVER return NO_VALUE, NoValue, null, or an empty replacement_value
for a Semantic & Contextual repair when a contextual prediction can
be made.

============================================================
REQUIRED JSON
============================================================

Return JSON only.

{{
  "decision": "REPAIR",
  "repairs": [
    {{
      "row_index": {row_index},
      "original_value": null,
      "replacement_value": "<CONCRETE PREDICTED VALUE>",
      "reason": "<brief, record-specific summary of why the value was proposed and the key limitation>",
      "why_this_value": [
        "<point 1: target-row fact and why it supports the proposed value>",
        "<point 2: one specific supporting field/value and its relevance>",
        "<point 3: key limitation, conflict, or appropriately qualified certainty>"
      ],
      "evidence": [
        "<specific supplied fact, including field/value and source row when applicable>"
      ],
      "supporting_rows": [{row_index}],
      "confidence": 0.0
    }}
  ],
  "reason": "<concise overall explanation>",
  "evidence": [
    "<specific supplied fact>"
  ],
  "confidence": 0.0
}}

IMPORTANT:
- replacement_value MUST be non-empty.
- replacement_value MUST contain the semantic value for
  column "{column}".
- supporting_rows MUST include {row_index}.
- confidence must be between 0.0 and 1.0.
- Every repair MUST include a record-specific reason and exactly 3 distinct,
  complete, concise why_this_value sentences. Do not truncate them with ellipses.
  Generic reusable explanations are invalid.
- evidence must identify actual supplied facts; do not fabricate evidence.
- Do not put explanations outside the JSON.
- Do not return a Markdown code fence.
- Return JSON only.
""".strip()

    # ========================================================
    # CONSTRAINED CANDIDATE RESOLUTION
    # ========================================================

    @staticmethod
    def _build_constrained_resolution_prompt(
        prompt: str,
        medical_context: Dict[str, Any],
        row_index: Any,
    ) -> str:
        """
        Request a candidate-backed decision.

        The LLM may select only a value already supplied by the
        retrieval/context layer.
        """

        candidates = medical_context.get(
            "candidate_values",
            [],
        )

        target_record = medical_context.get("target_record", {}) or {}
        target_column = str(
            medical_context.get("target_column", "")
        ).strip().lower()

        target_order = (
            target_record.get("poe_id")
            or target_record.get("order_id")
        )

        medication_order_rule = ""
        if (
            target_column in {
                "medication",
                "drug",
                "drug_name",
                "medication_name",
            }
            and target_order not in (None, "")
        ):
            medication_order_rule = f"""
============================================================
MEDICATION / ORDER EVIDENCE
============================================================

The target record has poe_id/order_id: {target_order}

Use an exact order-linked medication as strong evidence when it exists.
However, it is NOT an automatic override. Compare the complete set of
populated target attributes against the supporting records for each
existing candidate medication.

Prefer the existing medication whose supporting records show the strongest
meaningful attribute-level similarity to the target. Do not reject a
strongly matching repeated medication merely because its order identifier
differs. Never use frequency or majority as the reason for selection.
""".strip()

        implausible_contextual_rule = ""
        if "Implausible Values" in str(prompt):
            implausible_contextual_rule = """
IMPLAUSIBLE-VALUE CONTEXTUAL REASONING:
- Treat candidate_values as evidence, not as a mandatory whitelist.
- First decide whether any candidate is genuinely relevant to the target
  measurement and target record. Prefer a strong same-measurement, same-unit,
  same-patient/admission candidate when the evidence supports it.
- If no candidate is sufficiently relevant, infer a new plausible estimate
  from ALL populated attributes of the affected record and the supplied
  clinical/contextual records. Do not copy a number from another measurement.
- Preserve the target measurement identity and unit. The replacement must
  pass the plausibility range for that unit and must not merely be another
  implausible value.
- Explain which supplied record attributes support the estimate and express
  uncertainty honestly. Never claim the estimate is verified ground truth.
- Do not use mode, frequency, majority vote, random values, or blind guessing.
""".strip()

        return f"""
{prompt}

============================================================
CONTEXTUAL CANDIDATE RESOLUTION
============================================================
{medication_order_rule}
{implausible_contextual_rule}

Target row:
{row_index}

Candidate values already present in supplied context:

{candidates}

Rules:

1. Use candidate values when a candidate is genuinely supported by the
   complete target record and relevant context; otherwise follow the
   taxonomy-specific inference rules above.
2. For Implausible Values, measurement compatibility is mandatory:
   preserve the target measurement identity/itemid and unit when supplied.
   A value from mmHg, %, mL, °C, or another item cannot repair a bpm target
   merely because it occurs at the same charttime.
3. Do not use mode, frequency, majority vote, or statistical imputation.
5. Prefer stronger record relationships in this order:
   exact target order (poe_id/order_id),
   same admission/encounter,
   same patient,
   identifier linkage,
   temporal relationship.
6. For medication targets, an exact poe_id/order_id candidate
   MUST override a medication supported only by broader context.
7. Use supplied attributes to distinguish candidates.
8. For Temporal Inconsistencies, a supplied candidate MAY be used
   when it is appropriate, but a candidate is NOT required. If no
   candidate is suitable, infer a new concrete timestamp from the
   complete target record and contextual evidence. NEVER return
   decision=NO_VALUE or replacement_value="NoValue" for Temporal
   Inconsistencies. For other taxonomies, select the best-supported
   supplied candidate and return REPAIR.
9. Evidence must describe only supplied records.
10. Return valid JSON only.

Example structure:

{{
  "decision": "REPAIR",
  "repairs": [
    {{
      "row_index": {row_index},
      "original_value": null,
      "replacement_value": "<exact supplied candidate>",
      "reason": "Supported by supplied contextual evidence.",
      "evidence": [
        "Supplied contextual record evidence"
      ]
    }}
  ],
  "confidence": 0.80,
  "reason": "The supplied records support the candidate."
}}
""".strip()

    # ========================================================
    # GET AFFECTED ROWS
    # ========================================================

    @staticmethod
    def _get_affected_rows(
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
        column: str,
    ) -> List[Any]:
        """
        Obtain rows explicitly identified by Layer 2.

        IMPORTANT:

        There is intentionally NO fallback to missing/NaN rows.

        Missing Values is not one of the seven supported
        taxonomies and must never be converted into an implicit
        repair target.
        """

        metadata = getattr(
            assessment,
            "metadata",
            {},
        ) or {}

        # Do not use ``a or b or c`` here. Assessment pipelines can populate
        # more than one row field from different detector/normalization stages,
        # and the first non-empty field may be only a partial list. Union all
        # supported fields in their declared priority order, preserving order.
        row_fields = (
            "affected_row_indices",
            "affected_rows",
            "error_rows",
            "row_indices",
            "missing_rows",
        )

        candidates = []
        seen = set()

        for field in row_fields:
            values = metadata.get(field, [])
            if values is None:
                continue
            if not isinstance(values, (list, tuple, set)):
                values = [values]

            for row in values:
                try:
                    if row not in dataframe.index:
                        continue
                    marker = (type(row).__name__, repr(row))
                    if marker in seen:
                        continue
                    seen.add(marker)
                    candidates.append(row)
                except Exception:
                    continue

        return candidates

    # ========================================================
    # IMPLAUSIBLE-VALUE CANDIDATE VALIDATION
    # ========================================================

    @staticmethod
    def _validate_implausible_candidate(
        repair: Dict[str, Any],
        candidate_values: List[Dict[str, Any]],
        target_record: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Validate an implausible-value proposal against both compatibility and plausibility.

        A candidate is not acceptable merely because it came from the same
        measurement/item. It must also pass the same plausibility envelope
        used by Layer 2. This prevents repairs such as 430 -> 335 bpm when
        335 bpm is itself classified as implausible.
        """
        replacement = repair.get("replacement_value")
        if replacement is None:
            return {"valid": False, "reason": "No replacement value was returned."}

        def norm(value):
            if value is None:
                return None
            return str(value).strip().casefold()

        def numeric(value):
            try:
                if value is None or str(value).strip() == "":
                    return None
                return float(value)
            except (TypeError, ValueError):
                return None

        def canonical_unit(value):
            if value is None:
                return None
            text = str(value).strip().lower().replace("μ", "µ")
            text = re.sub(r"\s+", "", text)
            aliases = {
                "bpm": "bpm", "beats/min": "bpm", "beat/min": "bpm",
                "mmhg": "mmHg", "%": "%", "percent": "%",
                "°c": "°C", "c": "°C", "celsius": "°C",
                "°f": "°F", "f": "°F", "fahrenheit": "°F",
                "breaths/min": "breaths/min", "breath/min": "breaths/min",
                "kg": "kg", "lb": "lb", "lbs": "lb",
                "cm": "cm", "m": "m",
            }
            return aliases.get(text)

        def passes_plausibility(value):
            number = numeric(value)
            if number is None:
                # Implausible Values is a numerical repair taxonomy.
                return False

            unit = None
            if isinstance(target_record, dict):
                for key in ("valueuom", "value_uom", "value_unit", "unit", "units", "uom"):
                    if key in target_record and target_record.get(key) not in (None, ""):
                        unit = canonical_unit(target_record.get(key))
                        break

            unit_ranges = {
                "mmHg": (20.0, 300.0),
                "%": (0.0, 100.0),
                "°C": (25.0, 45.0),
                "°F": (77.0, 113.0),
                "bpm": (20.0, 300.0),
                "breaths/min": (1.0, 100.0),
                "kg": (0.0, 500.0),
                "lb": (0.0, 1100.0),
                "cm": (0.0, 300.0),
                "m": (0.0, 3.0),
            }

            if unit in unit_ranges:
                lower, upper = unit_ranges[unit]
                return lower <= number <= upper

            # Match Layer 2's deliberately broad fallback for numerical
            # measurements without a recognised unit.
            return -100.0 <= number <= 300.0

        if not passes_plausibility(replacement):
            return {
                "valid": False,
                "reason": (
                    f"The proposed replacement {replacement} also fails the plausibility "
                    "criteria for this measurement and cannot be used as a repair."
                ),
            }

        replacement_norm = norm(replacement)
        for candidate in candidate_values or []:
            if not isinstance(candidate, dict):
                continue
            if norm(candidate.get("value")) == replacement_norm:
                return {
                    "valid": True,
                    "reason": "Replacement matches a measurement-compatible and plausible candidate.",
                }

        # Candidate retrieval is contextual evidence, not a strict whitelist.
        # A new value may be proposed when no relevant candidate matches, but
        # it must pass the plausibility envelope and include an explanation.
        # This validates executability, not truth: downstream evaluation and
        # human review must distinguish a plausible estimate from a recovered
        # ground-truth value.
        evidence = repair.get("evidence")
        reason = repair.get("reason")
        has_evidence = bool(
            (isinstance(evidence, list) and any(str(item).strip() for item in evidence))
            or (isinstance(evidence, str) and evidence.strip())
            or (isinstance(reason, str) and reason.strip())
        )
        if has_evidence:
            return {
                "valid": True,
                "reason": (
                    "Replacement is a plausible contextual estimate with an explanation; "
                    "it is not verified ground truth."
                ),
            }

        return {
            "valid": False,
            "reason": (
                "The proposed replacement is not a supplied compatible candidate and "
                "has no contextual evidence explaining the estimate."
            ),
        }

    # ========================================================
    # SEMANTIC / CONTEXTUAL CANDIDATE VALIDATION
    # ========================================================

    @staticmethod
    def _validate_semantic_candidate(
        repair: Dict[str, Any],
        medical_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate a Semantic & Contextual replacement.

        Existing dataset values are preferred when the contextual retrieval
        layer supplies supporting records for that value. Exact order links
        are useful evidence but are not a hard exclusion rule: the purpose
        of semantic repair is to compare the target's populated attributes
        with repeated contextual patterns in the dataset.
        """
        replacement = repair.get("replacement_value")
        if replacement is None or str(replacement).strip() == "":
            return {
                "valid": False,
                "reason": "No semantic replacement value was supplied.",
            }

        target_column = str(
            medical_context.get("target_column", "")
        ).strip().lower()

        medication_columns = {
            "medication",
            "drug",
            "drug_name",
            "medication_name",
        }

        # Non-medication semantic repairs retain the existing generic
        # validation behavior: a concrete replacement is sufficient.
        if target_column not in medication_columns:
            return {
                "valid": True,
                "reason": "Concrete semantic replacement supplied.",
            }

        def norm(value):
            if value is None:
                return None
            text = str(value).strip().casefold()
            return text if text else None

        replacement_norm = norm(replacement)
        candidates = medical_context.get("candidate_values", []) or []

        # Explicit semantic-inference fallback: the LLM has been instructed
        # to search the existing dataset for a similar case first. If no
        # suitable similar case can support the target, a concrete value
        # inferred from the affected record is intentionally allowed.
        if medical_context.get("semantic_inference_fallback"):
            return {
                "valid": True,
                "reason": (
                    "Concrete semantic inference accepted because the dedicated "
                    "semantic fallback was used after contextual candidate review."
                ),
            }

        # Existing dataset values are the preferred repair source. If the
        # retrieval layer found candidates, the LLM should select one of
        # those values rather than inventing a new medication.
        matched_candidates = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            value = candidate.get("value")
            if value in (None, ""):
                continue
            if norm(value) == replacement_norm:
                matched_candidates.append(candidate)

        if matched_candidates:
            supporting_rows = []
            strongest_sources = []
            for candidate in matched_candidates:
                source = candidate.get("strongest_source")
                if source:
                    strongest_sources.append(source)
                for record in candidate.get("supporting_records", []) or []:
                    if isinstance(record, dict) and record.get("row_index") is not None:
                        supporting_rows.append(record.get("row_index"))

            return {
                "valid": True,
                "reason": (
                    "The proposed medication is an existing dataset value "
                    "supported by contextual records matching the target pattern."
                ),
                "supporting_rows": list(dict.fromkeys(supporting_rows)),
                "support_sources": list(dict.fromkeys(str(v) for v in strongest_sources)),
            }

        # If no contextual candidate exists, allow genuine LLM semantic
        # inference. This is the required fallback rather than producing a
        # warning/no-value response.
        if not candidates:
            return {
                "valid": True,
                "reason": (
                    "No existing contextual candidate was retrieved; "
                    "the concrete LLM semantic inference is allowed as fallback."
                ),
            }

        return {
            "valid": False,
            "reason": (
                "The proposed medication is not one of the existing contextual "
                "candidate values supplied by the dataset. Select a supported "
                "existing value when candidates are available."
            ),
            "expected_values": [
                str(candidate.get("value"))
                for candidate in candidates
                if isinstance(candidate, dict) and candidate.get("value") not in (None, "")
            ],
        }

    # ========================================================
    # TEMPORAL REPAIR VALIDATION
    # ========================================================

    @staticmethod
    def _validate_temporal_repair_proposal(
        repair: Dict[str, Any],
        medical_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate an LLM-inferred Temporal Inconsistency repair.

        Temporal repairs are allowed to contain a newly reconstructed
        timestamp. The value therefore does NOT have to occur in
        candidate_values.

        In addition to syntax/no-op validation, this method applies
        deterministic chronology constraints to the target record. These
        constraints are intentionally limited to Temporal Inconsistencies
        so that the existing Implausible, Unit, Semantic, and other repair
        logic remains unchanged.
        """
        replacement = repair.get("replacement_value")

        if replacement is None or str(replacement).strip() == "":
            return {
                "valid": False,
                "reason": "No concrete temporal replacement timestamp was supplied.",
            }

        if str(replacement).strip().lower() == "novalue":
            return {
                "valid": False,
                "reason": "Temporal repair must provide an inferred timestamp, not NoValue.",
            }

        try:
            proposed = pd.to_datetime(replacement, errors="raise")
        except Exception:
            return {
                "valid": False,
                "reason": "The proposed temporal replacement is not a valid timestamp.",
            }

        original = repair.get("original_value")
        if original not in (None, ""):
            try:
                original_ts = pd.to_datetime(original, errors="raise")
                if proposed == original_ts:
                    return {
                        "valid": False,
                        "reason": "The inferred timestamp is identical to the invalid original timestamp.",
                    }
            except Exception:
                pass

        target_record = medical_context.get("target_record", {}) or {}
        target_column = str(
            medical_context.get("target_column")
            or repair.get("column")
            or ""
        ).strip()

        def _normalize_name(value: Any) -> str:
            return (
                str(value)
                .strip()
                .lower()
                .replace(" ", "")
                .replace("-", "")
                .replace("_", "")
            )

        def _record_value(aliases):
            normalized_aliases = {_normalize_name(alias) for alias in aliases}
            for key, value in target_record.items():
                if _normalize_name(key) in normalized_aliases:
                    if value is not None and str(value).strip().lower() not in {
                        "",
                        "nan",
                        "nat",
                        "none",
                        "null",
                    }:
                        return value, str(key)
            return None, None

        def _parse_context_timestamp(aliases):
            value, field_name = _record_value(aliases)
            if value is None:
                return None, None
            try:
                parsed = pd.to_datetime(value, errors="raise")
                return parsed, field_name
            except Exception:
                return None, field_name

        def _compare(left, right):
            """
            Compare pandas timestamps while tolerating a rare mixture of
            timezone-aware and timezone-naive context values.
            """
            try:
                return left, right
            except Exception:
                return left, right

        normalized_target = _normalize_name(target_column)

        discharge_columns = {
            "dischtime",
            "dischargetime",
            "dischargedatetime",
            "dischargeat",
            "hospitaldischargetime",
            "hospitaldischargedatetime",
        }
        admission_columns = {
            "admittime",
            "admissiontime",
            "admissiondatetime",
            "admissionat",
            "hospitaladmissiontime",
            "hospitaladmissiondatetime",
        }
        start_columns = {
            "starttime",
            "startdatetime",
            "startat",
            "eventstarttime",
            "procedurestarttime",
            "treatmentstarttime",
        }
        end_columns = {
            "endtime",
            "enddatetime",
            "endat",
            "eventendtime",
            "procedureendtime",
            "treatmentendtime",
        }
        death_columns = {
            "deathtime",
            "deathdatetime",
            "deathdate",
            "deathat",
        }
        ed_out_columns = {
            "edouttime",
            "edoutdatetime",
            "eddeparturetime",
            "eddeparturedatetime",
            "eddeparttime",
            "edout",
        }

        # ------------------------------------------------------------
        # HARD CONSTRAINT 1: discharge must be after admission.
        # ------------------------------------------------------------
        if normalized_target in discharge_columns:
            admission_ts, admission_field = _parse_context_timestamp(
                admission_columns
            )
            if admission_ts is not None:
                try:
                    if proposed <= admission_ts:
                        return {
                            "valid": False,
                            "reason": (
                                f"Invalid discharge timestamp {proposed}: it must be "
                                f"strictly later than {admission_field}={admission_ts}. "
                                "The proposed value is equal to or earlier than admission."
                            ),
                            "constraint": "discharge_after_admission",
                            "proposed_value": str(proposed),
                            "reference_value": str(admission_ts),
                            "reference_field": admission_field,
                        }
                except TypeError:
                    # Handle an unusual aware/naive mixture by comparing
                    # normalized wall-clock timestamps rather than allowing
                    # validation to fail open.
                    try:
                        proposed_cmp = pd.Timestamp(proposed).tz_localize(None)
                        admission_cmp = pd.Timestamp(admission_ts).tz_localize(None)
                        if proposed_cmp <= admission_cmp:
                            return {
                                "valid": False,
                                "reason": (
                                    f"Invalid discharge timestamp {proposed}: it must be "
                                    f"strictly later than {admission_field}={admission_ts}. "
                                    "The proposed value is equal to or earlier than admission."
                                ),
                                "constraint": "discharge_after_admission",
                                "proposed_value": str(proposed),
                                "reference_value": str(admission_ts),
                                "reference_field": admission_field,
                            }
                    except Exception:
                        pass

        # ------------------------------------------------------------
        # HARD CONSTRAINT 2/3: start/end ordering.
        # Equality is allowed for generic start/end pairs because some
        # events can legitimately have zero duration.
        # ------------------------------------------------------------
        if normalized_target in end_columns:
            start_ts, start_field = _parse_context_timestamp(start_columns)
            if start_ts is not None:
                try:
                    if proposed < start_ts:
                        return {
                            "valid": False,
                            "reason": (
                                f"Invalid end timestamp {proposed}: it must not be "
                                f"earlier than {start_field}={start_ts}."
                            ),
                            "constraint": "end_not_before_start",
                            "proposed_value": str(proposed),
                            "reference_value": str(start_ts),
                            "reference_field": start_field,
                        }
                except TypeError:
                    try:
                        proposed_cmp = pd.Timestamp(proposed).tz_localize(None)
                        start_cmp = pd.Timestamp(start_ts).tz_localize(None)
                        if proposed_cmp < start_cmp:
                            return {
                                "valid": False,
                                "reason": (
                                    f"Invalid end timestamp {proposed}: it must not be "
                                    f"earlier than {start_field}={start_ts}."
                                ),
                                "constraint": "end_not_before_start",
                                "proposed_value": str(proposed),
                                "reference_value": str(start_ts),
                                "reference_field": start_field,
                            }
                    except Exception:
                        pass

        if normalized_target in start_columns:
            end_ts, end_field = _parse_context_timestamp(end_columns)
            if end_ts is not None:
                try:
                    if proposed > end_ts:
                        return {
                            "valid": False,
                            "reason": (
                                f"Invalid start timestamp {proposed}: it must not be "
                                f"later than {end_field}={end_ts}."
                            ),
                            "constraint": "start_not_after_end",
                            "proposed_value": str(proposed),
                            "reference_value": str(end_ts),
                            "reference_field": end_field,
                        }
                except TypeError:
                    try:
                        proposed_cmp = pd.Timestamp(proposed).tz_localize(None)
                        end_cmp = pd.Timestamp(end_ts).tz_localize(None)
                        if proposed_cmp > end_cmp:
                            return {
                                "valid": False,
                                "reason": (
                                    f"Invalid start timestamp {proposed}: it must not be "
                                    f"later than {end_field}={end_ts}."
                                ),
                                "constraint": "start_not_after_end",
                                "proposed_value": str(proposed),
                                "reference_value": str(end_ts),
                                "reference_field": end_field,
                            }
                    except Exception:
                        pass

        # ------------------------------------------------------------
        # HARD CONSTRAINT 4: if the encounter explicitly ended in death,
        # discharge must not occur after the recorded death timestamp.
        # ------------------------------------------------------------
        if normalized_target in discharge_columns:
            death_ts, death_field = _parse_context_timestamp(death_columns)

            terminal_flag, terminal_flag_field = _record_value(
                {
                    "hospital_expire_flag",
                    "hospital_expired_flag",
                    "expire_flag",
                    "expired_flag",
                    "death_flag",
                    "died_flag",
                }
            )

            terminal_text, terminal_text_field = _record_value(
                {
                    "discharge_location",
                    "disposition",
                    "discharge_disposition",
                    "hospital_disposition",
                    "disposition_description",
                }
            )

            terminal = False
            if terminal_flag is not None:
                flag_text = str(terminal_flag).strip().lower()
                terminal = flag_text in {"1", "true", "yes", "y", "died", "dead", "expired"}

            if not terminal and terminal_text is not None:
                disposition_text = str(terminal_text).strip().lower()
                terminal = any(
                    token in disposition_text
                    for token in ("died", "dead", "expired", "death")
                )

            if death_ts is not None and terminal:
                try:
                    if proposed > death_ts:
                        return {
                            "valid": False,
                            "reason": (
                                f"Invalid discharge timestamp {proposed}: the target "
                                f"encounter is explicitly terminal and {death_field}="
                                f"{death_ts}; discharge cannot occur after death."
                            ),
                            "constraint": "discharge_not_after_death",
                            "proposed_value": str(proposed),
                            "reference_value": str(death_ts),
                            "reference_field": death_field,
                        }
                except TypeError:
                    try:
                        proposed_cmp = pd.Timestamp(proposed).tz_localize(None)
                        death_cmp = pd.Timestamp(death_ts).tz_localize(None)
                        if proposed_cmp > death_cmp:
                            return {
                                "valid": False,
                                "reason": (
                                    f"Invalid discharge timestamp {proposed}: the target "
                                    f"encounter is explicitly terminal and {death_field}="
                                    f"{death_ts}; discharge cannot occur after death."
                                ),
                                "constraint": "discharge_not_after_death",
                                "proposed_value": str(proposed),
                                "reference_value": str(death_ts),
                                "reference_field": death_field,
                            }
                    except Exception:
                        pass

        # ------------------------------------------------------------
        # HARD CONSTRAINT 5: an explicit ED departure/out time must not
        # occur after hospital discharge.
        # ------------------------------------------------------------
        if normalized_target in discharge_columns:
            ed_out_ts, ed_out_field = _parse_context_timestamp(ed_out_columns)
            if ed_out_ts is not None:
                try:
                    if proposed < ed_out_ts:
                        return {
                            "valid": False,
                            "reason": (
                                f"Invalid discharge timestamp {proposed}: it must not "
                                f"be earlier than {ed_out_field}={ed_out_ts}."
                            ),
                            "constraint": "discharge_not_before_ed_out",
                            "proposed_value": str(proposed),
                            "reference_value": str(ed_out_ts),
                            "reference_field": ed_out_field,
                        }
                except TypeError:
                    try:
                        proposed_cmp = pd.Timestamp(proposed).tz_localize(None)
                        ed_out_cmp = pd.Timestamp(ed_out_ts).tz_localize(None)
                        if proposed_cmp < ed_out_cmp:
                            return {
                                "valid": False,
                                "reason": (
                                    f"Invalid discharge timestamp {proposed}: it must not "
                                    f"be earlier than {ed_out_field}={ed_out_ts}."
                                ),
                                "constraint": "discharge_not_before_ed_out",
                                "proposed_value": str(proposed),
                                "reference_value": str(ed_out_ts),
                                "reference_field": ed_out_field,
                            }
                    except Exception:
                        pass

        return {
            "valid": True,
            "reason": (
                "The proposed temporal replacement is a concrete, parseable "
                "LLM-inferred timestamp and satisfies all applicable deterministic "
                "chronology constraints available in the target record."
            ),
        }

    @staticmethod
    def _build_temporal_inference_prompt(
        prompt: str,
        medical_context: Dict[str, Any],
        row_index: Any,
        column: str,
        validation_feedback: str = "",
    ) -> str:
        """Force a temporal reconstruction pass when a prior response
        returned NoValue or an unusable timestamp."""
        target_record = medical_context.get("target_record", {}) or {}
        same_patient = medical_context.get("same_patient_records", []) or []
        same_admission = medical_context.get("same_admission_records", []) or []
        temporal_records = medical_context.get("temporal_records", []) or []

        validation_feedback_block = ""
        if validation_feedback:
            validation_feedback_block = f"""
PREVIOUS TEMPORAL VALIDATION FAILURE:
{validation_feedback}

The previous proposed timestamp was rejected by deterministic temporal
validation. You MUST produce a different timestamp that satisfies the
specific chronology constraint above. Do not repeat the rejected value or
another value that violates the same constraint.
""".strip()

        return f"""
{prompt}

============================================================
MANDATORY TEMPORAL RECONSTRUCTION RETRY
============================================================

The selected taxonomy is Temporal Inconsistencies and the previous
response did not provide an executable timestamp. You MUST now produce
a concrete replacement timestamp.

The replacement DOES NOT need to be present in candidate_values or any
existing record. It may be a newly inferred timestamp.

Analyze the COMPLETE TARGET RECORD, not only the timestamp columns.

TARGET ROW: {row_index}
TARGET COLUMN: {column}
TARGET RECORD:
{json.dumps(target_record, indent=2, ensure_ascii=False, default=str)}

SUPPLEMENTARY SAME-PATIENT RECORDS:
{json.dumps(same_patient, indent=2, ensure_ascii=False, default=str)}

SUPPLEMENTARY SAME-ADMISSION RECORDS:
{json.dumps(same_admission, indent=2, ensure_ascii=False, default=str)}

SUPPLEMENTARY TEMPORAL RECORDS:
{json.dumps(temporal_records, indent=2, ensure_ascii=False, default=str)}

RECONSTRUCTION RULES:
1. Identify why the original timestamp is inconsistent.
2. Inspect admission type, disease/diagnosis, procedures, treatments,
   medications, clinical events, encounter information, and all dates
   and timestamps in the supplied context.
3. Infer the most plausible date/time that restores chronological
   consistency with the clinical/event sequence.
4. The inferred value can be a NEW timestamp.
5. Do not use mode, frequency, majority vote, random dates, or an
   unrelated patient's information.
6. Do not simply copy an unrelated date because it is available.
7. Explain the inference with 2-3 concrete evidence statements.
8. If several timestamps are plausible, select the most defensible
   one and lower confidence rather than returning NoValue.
9. NEVER return NO_VALUE. NEVER return replacement_value="NoValue".
10. Before finalizing the timestamp, explicitly check every applicable
    HARD TEMPORAL CONSTRAINT listed above against the target record.
11. The explanation MUST describe the actual replacement timestamp and
    must not claim that chronology was restored if any hard constraint is
    violated.

{validation_feedback_block}

RETURN JSON ONLY with decision=REPAIR and one repair for target row
{json.dumps(row_index, default=str)}.
""".strip()

    # ========================================================
    # FIND ROW REPAIR
    # ========================================================

    @staticmethod
    def _find_row_repair(
        repairs,
        row_index,
    ):

        if not isinstance(
            repairs,
            list,
        ):

            return None

        for repair in repairs:

            if not isinstance(
                repair,
                dict,
            ):

                continue

            if (
                repair.get(
                    "row_index"
                )
                == row_index
            ):

                return repair

        if len(repairs) == 1:

            return repairs[0]

        return None

    # ========================================================
    # APPLY TEMPORAL NO-VALUE OUTCOME
    # ========================================================

    @classmethod
    def _apply_no_value(
        cls,
        dataframe: pd.DataFrame,
        column: str,
        row_index: Any,
        repair: Dict[str, Any],
        confidence: float,
    ) -> Dict[str, Any]:
        """
        Apply the explicit Temporal Inconsistency fallback.

        When the LLM cannot establish one specific replacement timestamp,
        the target field is set to the literal marker "NoValue".
        """
        if str(repair.get("repair_status", "")).strip() != "NoValue":
            return {
                "status": "rejected",
                "detail": {
                    "row_index": row_index,
                    "status": "rejected",
                    "reason": "The repair is not a NoValue outcome.",
                },
            }

        if column not in dataframe.columns or row_index not in dataframe.index:
            return {
                "status": "rejected",
                "detail": {
                    "row_index": row_index,
                    "status": "rejected",
                    "reason": "Target row or column was not found.",
                },
            }

        before = cls._safe_value(dataframe.at[row_index, column])

        # A literal NoValue marker cannot coexist with pandas' datetime dtype.
        if not pd.api.types.is_object_dtype(dataframe[column].dtype):
            dataframe[column] = dataframe[column].astype(object)

        dataframe.at[row_index, column] = "NoValue"

        return {
            "status": "repaired",
            "before_value": before,
            "after_value": "NoValue",
            "detail": {
                "row_index": row_index,
                "status": "repaired",
                "repair_status": "Unresolved",
                "repair_method": "NoValue",
                "original_value": before,
                "replacement_value": "NoValue",
                "confidence": confidence,
                "reason": repair.get(
                    "reason",
                    "Insufficient temporal evidence for a specific replacement.",
                ),
                "why_this_value": repair.get("why_this_value", []),
                "evidence": repair.get("evidence", []),
                "supporting_rows": repair.get("supporting_rows", []),
                "proposal_status": "applied",
                "requires_user_approval": False,
            },
        }

    # ========================================================
    # VALIDATE AND APPLY TO PROPOSAL
    # ========================================================

    @classmethod
    def _validate_and_apply(
        cls,
        dataframe: pd.DataFrame,
        column: str,
        row_index: Any,
        repair: Dict[str, Any],
        confidence: float,
    ) -> Dict[str, Any]:

        replacement = repair.get(
            "replacement_value"
        )

        original_from_llm = repair.get(
            "original_value"
        )

        reason = repair.get(
            "reason",
            "",
        )

        why_this_value = repair.get(
            "why_this_value",
            [],
        )
        if not isinstance(why_this_value, list):
            why_this_value = [str(why_this_value)] if why_this_value else []
        why_this_value = [str(item).strip() for item in why_this_value if str(item).strip()][:3]

        evidence = repair.get(
            "evidence",
            [],
        )

        # ----------------------------------------------------
        # Replacement must exist
        # ----------------------------------------------------

        if replacement is None:

            return {
                "status": "rejected",
                "detail": {
                    "row_index": row_index,
                    "status": "rejected",
                    "reason": (
                        "LLM did not provide a "
                        "replacement value."
                    ),
                },
            }

        current_value = dataframe.at[
            row_index,
            column,
        ]

        # ----------------------------------------------------
        # Original-value validation
        # ----------------------------------------------------

        if original_from_llm is not None:

            if not cls._values_equal(
                current_value,
                original_from_llm,
            ):

                return {
                    "status": "rejected",
                    "detail": {
                        "row_index": row_index,
                        "status": "rejected",
                        "reason": (
                            "The LLM original value "
                            "does not match the current "
                            "dataset value."
                        ),
                    },
                }

        # ----------------------------------------------------
        # Evidence is mandatory
        # ----------------------------------------------------

        if not evidence:

            return {
                "status": "rejected",
                "detail": {
                    "row_index": row_index,
                    "status": "rejected",
                    "reason": (
                        "LLM repair did not provide "
                        "supporting evidence."
                    ),
                    "confidence": confidence,
                },
            }

        # ----------------------------------------------------
        # Convert replacement to column datatype
        # ----------------------------------------------------

        try:

            converted = (
                cls._coerce_replacement_value(
                    dataframe[column],
                    replacement,
                )
            )

        except (
            TypeError,
            ValueError,
        ) as exc:

            return {
                "status": "rejected",
                "detail": {
                    "row_index": row_index,
                    "status": "rejected",
                    "reason": (
                        "Replacement failed datatype "
                        "validation."
                    ),
                    "error": str(exc),
                    "replacement_value": (
                        cls._safe_value(
                            replacement
                        )
                    ),
                },
            }

        # ----------------------------------------------------
        # Prevent no-op
        # ----------------------------------------------------

        if cls._values_equal(
            current_value,
            converted,
        ):

            return {
                "status": "rejected",
                "detail": {
                    "row_index": row_index,
                    "status": "rejected",
                    "reason": (
                        "Replacement value is identical "
                        "to the existing value."
                    ),
                },
            }

        # ----------------------------------------------------
        # Categorical validation
        # ----------------------------------------------------

        if isinstance(
            dataframe[column].dtype,
            pd.CategoricalDtype,
        ):

            if (
                converted
                not in dataframe[
                    column
                ].cat.categories
            ):

                try:

                    dataframe[column] = (
                        dataframe[column]
                        .cat
                        .add_categories(
                            [converted]
                        )
                    )

                except (
                    TypeError,
                    ValueError,
                ) as exc:

                    return {
                        "status": "rejected",
                        "detail": {
                            "row_index": row_index,
                            "status": "rejected",
                            "reason": (
                                "Replacement is not "
                                "valid for categorical "
                                "column."
                            ),
                            "error": str(exc),
                        },
                    }

        # ----------------------------------------------------
        # Apply to proposal dataframe
        # ----------------------------------------------------

        before = cls._safe_value(
            current_value
        )

        try:

            dataframe.at[
                row_index,
                column,
            ] = converted

        except (
            TypeError,
            ValueError,
        ) as exc:

            return {
                "status": "rejected",
                "detail": {
                    "row_index": row_index,
                    "status": "rejected",
                    "reason": (
                        "Dataset proposal update failed."
                    ),
                    "error": str(exc),
                },
            }

        after = cls._safe_value(
            dataframe.at[
                row_index,
                column,
            ]
        )

        # ----------------------------------------------------
        # Final validation
        # ----------------------------------------------------

        if cls._is_missing(
            dataframe.at[
                row_index,
                column,
            ]
        ):

            return {
                "status": "rejected",
                "detail": {
                    "row_index": row_index,
                    "status": "rejected",
                    "reason": (
                        "Replacement validation failed "
                        "because the resulting value "
                        "remained missing."
                    ),
                },
            }

        return {
            "status": "repaired",
            "before_value": before,
            "after_value": after,
            "detail": {
                "row_index": row_index,
                "status": "repaired",
                "original_value": before,
                "replacement_value": after,
                "confidence": confidence,
                "confidence_warning": (
                    "Low-confidence LLM proposal. "
                    "Human approval is required."
                    if confidence < 0.50
                    else None
                ),
                "reason": reason,
                "why_this_value": why_this_value,
                "evidence": evidence,
                "proposal_status": "proposed",
                "requires_user_approval": True,
            },
        }

    # ========================================================
    # FAILURE RESULT
    # ========================================================

    @classmethod
    def _failure_result(
        cls,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
        message: str,
        error: str,
    ) -> RepairResult:

        return RepairResult(
            success=False,
            repaired_dataframe=dataframe,
            repaired_count=0,
            repair_method=cls().repair_method,
            confidence=0.0,
            reasoning=error,
            recommendation=(
                RepairMethod.LLM_BASED.value
            ),
            message=message,
            metadata={
                "error": error,
                "selected_taxonomy": (
                    cls._taxonomy_value(
                        assessment
                    )
                ),
                "proposal_only": True,
                "requires_user_approval": True,
                "next_action": "HUMAN_IN_LOOP",
            },
        )

    # ========================================================
    # NO AFFECTED ROWS
    # ========================================================

    @classmethod
    def _no_affected_rows_result(
        cls,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
        attempt_number: int,
        review_feedback: str,
        additional_information: str,
    ) -> RepairResult:

        taxonomy_value = cls._taxonomy_value(
            assessment
        )

        return RepairResult(
            success=False,
            repaired_dataframe=dataframe,
            repaired_count=0,
            repair_method=cls().repair_method,
            confidence=0.0,
            reasoning=(
                "No rows were explicitly identified by "
                "the selected taxonomy."
            ),
            recommendation=(
                RepairMethod.LLM_BASED.value
            ),
            message=(
                "No affected rows were available "
                "for LLM repair."
            ),
            metadata={
                "selected_taxonomy": taxonomy_value,
                "affected_rows": [],
                "actual_repaired_count": 0,
                "repair_failed_rows": [],
                "repair_details": [],
                "attempt_number": attempt_number,
                "max_llm_attempts": cls.MAX_ATTEMPTS,
                "review_feedback": review_feedback,
                "additional_information": (
                    additional_information
                ),
                "proposal_only": True,
                "requires_user_approval": True,
                "next_action": (
                    "RETRY_OR_HUMAN_IN_LOOP"
                    if attempt_number >= cls.MAX_ATTEMPTS
                    else "RETRY"
                ),
            },
        )

    @staticmethod
    def _extract_json_object(text: str) -> str:
        """Extract a JSON object from a model response safely."""
        text = str(text or "").strip()
        if not text:
            raise ValueError("Empty LLM response.")

        if text.startswith("```"):
            text = re.sub(
                r"^```(?:json)?\s*",
                "",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(r"\s*```$", "", text)
            text = text.strip()

        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            pass

        start = text.find("{")
        end = text.rfind("}")

        if start < 0 or end <= start:
            raise ValueError(
                "LLM response did not contain a JSON object."
            )

        candidate = text[start:end + 1]
        json.loads(candidate)
        return candidate

    # ========================================================
    # OPENAI CALL
    # ========================================================

    def _call_llm(
        self,
        prompt: str,
    ) -> str:

        try:
            response = self.client.responses.create(
                model=OPENAI_MODEL,
                input=prompt,
                max_output_tokens=1400,
                text={"format": {"type": "json_object"}},
            )
        except Exception as json_mode_error:
            # Preserve compatibility with OpenAI SDK/model combinations that
            # do not expose Responses API JSON mode. The parser below still
            # performs strict JSON extraction/validation.
            response = self.client.responses.create(
                model=OPENAI_MODEL,
                input=prompt,
                max_output_tokens=1400,
            )

        text = (
            getattr(
                response,
                "output_text",
                None,
            )
            or ""
        )

        if not text.strip():

            raise ValueError(
                "OpenAI returned an empty response."
            )

        return text.strip()

    # ========================================================
    # CONFIDENCE
    # ========================================================

    @staticmethod
    def _safe_confidence(
        value,
    ) -> float:

        try:

            value = float(
                value
            )

        except (
            TypeError,
            ValueError,
        ):

            value = 0.0

        return max(
            0.0,
            min(
                1.0,
                value,
            ),
        )

    # ========================================================
    # DATATYPE CONVERSION
    # ========================================================

    @classmethod
    def _coerce_replacement_value(
        cls,
        series: pd.Series,
        replacement,
    ):

        if replacement is None:

            raise ValueError(
                "Replacement value cannot be None."
            )

        # ----------------------------------------------------
        # Datetime
        # ----------------------------------------------------

        if pd.api.types.is_datetime64_any_dtype(
            series
        ):

            converted = pd.to_datetime(
                replacement,
                errors="raise",
            )

            if pd.isna(
                converted
            ):

                raise ValueError(
                    "Replacement is not a valid datetime."
                )

            return converted

        # ----------------------------------------------------
        # Boolean
        # ----------------------------------------------------

        if pd.api.types.is_bool_dtype(
            series
        ):

            if isinstance(
                replacement,
                bool,
            ):

                return replacement

            value = str(
                replacement
            ).strip().lower()

            if value in {
                "true",
                "1",
                "yes",
                "y",
            }:

                return True

            if value in {
                "false",
                "0",
                "no",
                "n",
            }:

                return False

            raise ValueError(
                "Replacement is not a valid boolean."
            )

        # ----------------------------------------------------
        # Integer
        # ----------------------------------------------------

        if pd.api.types.is_integer_dtype(
            series
        ):

            numeric = float(
                pd.to_numeric(
                    replacement,
                    errors="raise",
                )
            )

            if not numeric.is_integer():

                raise ValueError(
                    "Replacement is not an integer."
                )

            return int(
                numeric
            )

        # ----------------------------------------------------
        # Float
        # ----------------------------------------------------

        if pd.api.types.is_float_dtype(
            series
        ):

            return float(
                pd.to_numeric(
                    replacement,
                    errors="raise",
                )
            )

        # ----------------------------------------------------
        # Numeric
        # ----------------------------------------------------

        if pd.api.types.is_numeric_dtype(
            series
        ):

            return pd.to_numeric(
                replacement,
                errors="raise",
            )

        # ----------------------------------------------------
        # Categorical
        # ----------------------------------------------------

        if isinstance(
            series.dtype,
            pd.CategoricalDtype,
        ):

            return str(
                replacement
            )

        # ----------------------------------------------------
        # String/object
        # ----------------------------------------------------

        if pd.api.types.is_string_dtype(
            series
        ):

            return str(
                replacement
            )

        return replacement

    # ========================================================
    # VALUE COMPARISON
    # ========================================================

    @staticmethod
    def _values_equal(
        left,
        right,
    ):

        if (
            LLMRepair._is_missing(
                left
            )
            and
            LLMRepair._is_missing(
                right
            )
        ):

            return True

        if (
            LLMRepair._is_missing(
                left
            )
            or
            LLMRepair._is_missing(
                right
            )
        ):

            return False

        try:

            result = (
                left == right
            )

            if isinstance(
                result,
                bool,
            ):

                return result

        except (
            TypeError,
            ValueError,
        ):

            pass

        return str(left) == str(right)

    # ========================================================
    # MISSING VALUE CHECK
    # ========================================================
    #
    # This helper only validates whether an individual value is
    # missing during datatype/proposal validation.
    #
    # It does NOT create Missing Values issues or identify
    # missing rows as repair targets.
    # ========================================================

    @staticmethod
    def _is_missing(
        value,
    ):

        if value is None:

            return True

        try:

            result = pd.isna(
                value
            )

            if isinstance(
                result,
                bool,
            ):

                return result

        except (
            TypeError,
            ValueError,
        ):

            pass

        return False

    # ========================================================
    # SAFE VALUE
    # ========================================================

    @staticmethod
    def _safe_value(
        value,
    ):

        if value is None:

            return None

        try:

            if pd.isna(
                value
            ):

                return None

        except (
            TypeError,
            ValueError,
        ):

            pass

        if isinstance(
            value,
            pd.Timestamp,
        ):

            return value.isoformat()

        if isinstance(
            value,
            pd.Timedelta,
        ):

            return str(
                value
            )

        if hasattr(
            value,
            "item",
        ):

            try:

                return value.item()

            except (
                TypeError,
                ValueError,
            ):

                pass

        return value