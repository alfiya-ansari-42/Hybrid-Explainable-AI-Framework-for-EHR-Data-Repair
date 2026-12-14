"""
LLM Response Parser

Parses structured LLM repair decisions.

Supports:

REPAIR
    - row_index
    - original_value
    - replacement_value
    - reason
    - evidence
    - confidence

UNIT NORMALIZATION
    - row_index
    - original_value
    - replacement_value
    - source_unit
    - canonical_unit
    - repair_strategy
    - reason
    - evidence
    - confidence

REPAIR
    - executable repair proposal is required

The parser deliberately preserves structured evidence returned by the
LLM so the Hybrid Repair UI can explain why a value was suggested.

It preserves the LLM's proposed replacement value, canonical unit, confidence,
and explanation as a proposal. The proposal remains pending until the
separate approval/application workflow accepts it.

Important:
    Python detects unit inconsistencies and validates proposal structure.
    The LLM proposes the replacement value and canonical unit. This parser
    preserves those proposed values; it does not perform unit conversion.
"""

import json
import re
from typing import Any, Dict, List


class LLMResponseParser:

    # ========================================================
    # MAIN PARSER
    # ========================================================

    @staticmethod
    def parse(
        response: str,
    ) -> Dict[str, Any]:

        if not isinstance(
            response,
            str,
        ):
            raise ValueError(
                "LLM repair response must be a string."
            )

        response = response.strip()

        if not response:
            raise ValueError(
                "LLM repair returned an empty response."
            )

        # ----------------------------------------------------
        # Parse JSON
        # ----------------------------------------------------

        data = LLMResponseParser._parse_json(
            response
        )

        if not isinstance(
            data,
            dict,
        ):
            raise ValueError(
                "LLM repair response must be a JSON object."
            )

        # ----------------------------------------------------
        # Decision
        # ----------------------------------------------------

        decision = str(
            data.get(
                "decision",
                "REPAIR",
            )
        ).strip().upper()

        if decision not in {"REPAIR", "NO_VALUE"}:
            decision = "REPAIR"

        # ----------------------------------------------------
        # Repairs
        # ----------------------------------------------------

        repairs = data.get(
            "repairs",
            [],
        )

        if not isinstance(
            repairs,
            list,
        ):
            repairs = []

        # Backward/forward compatibility with the thesis output format:
        # some LLM responses use a top-level "value" rather than a
        # repairs array. Convert that response into the canonical internal
        # representation instead of silently dropping the executable repair proposal.
        if not repairs:

            top_level_value = data.get(
                "value",
                data.get(
                    "proposed_value",
                    data.get(
                        "replacement_value",
                        data.get("normalized_value"),
                    ),
                ),
            )

            # ------------------------------------------------
            # Preserve Unit Normalization responses even when
            # replacement_value is intentionally null.
            # ------------------------------------------------
            unit_repair = (
                LLMResponseParser._is_unit_normalization(
                    data
                )
            )

            if (
                top_level_value is not None
                or unit_repair
            ):

                repairs = [
                    {
                        "row_index": data.get(
                            "row_index"
                        ),
                        "original_value": data.get(
                            "original_value"
                        ),
                        "replacement_value": (
                            top_level_value
                        ),
                        "reason": data.get(
                            "reason",
                            "",
                        ),
                        "why_this_value": data.get(
                            "why_this_value",
                        ),
                        "evidence": data.get(
                            "evidence",
                            [],
                        ),
                        "supporting_rows": data.get(
                            "supporting_rows",
                            [],
                        ),
                        "confidence": data.get(
                            "confidence",
                            0.0,
                        ),

                        # Unit Normalization metadata
                        "source_unit": data.get(
                            "source_unit"
                        ),
                        "canonical_unit": data.get(
                            "canonical_unit"
                        ),
                        "repair_strategy": data.get(
                            "repair_strategy"
                        ),
                        "normalized_value": data.get(
                            "normalized_value"
                        ),
                        "unit_column": data.get(
                            "unit_column"
                        ),
                        "normalized_unit": data.get(
                            "normalized_unit"
                        ),
                        "conversion": data.get(
                            "conversion"
                        ),
                    }
                ]

        cleaned_repairs: List[Dict[str, Any]] = []

        for repair in repairs:

            if not isinstance(
                repair,
                dict,
            ):
                continue

            # ------------------------------------------------
            # Determine whether this is Unit Normalization.
            #
            # A Unit Normalization repair is allowed to have
            # replacement_value=None because the deterministic
            # repair layer calculates it.
            # ------------------------------------------------

            # Unit Normalization metadata may be returned at the top level
            # rather than repeated inside every repair object. In that case,
            # apply the same deterministic-conversion safeguards to each row.
            is_unit_normalization = (
                LLMResponseParser._is_unit_normalization(repair)
                or LLMResponseParser._is_unit_normalization(data)
            )

            no_value_repair = (
                decision == "NO_VALUE"
                and str(repair.get("replacement_value", "")).strip()
                == "NoValue"
            )

            replacement = repair.get(
                "replacement_value"
            )

            # Preserve the LLM's proposed replacement value. If the model
            # returns it as normalized_value instead, use that as a fallback.
            # This parser does not perform numerical unit conversion.
            if is_unit_normalization and replacement is None:
                replacement = repair.get(
                    "normalized_value",
                    data.get("normalized_value"),
                )

            # ------------------------------------------------
            # Normal repair validation
            #
            # None remains invalid for ordinary repairs.
            # NO_VALUE is a deliberate temporal outcome.
            # ------------------------------------------------

            if (
                replacement is None
                and not is_unit_normalization
                and not no_value_repair
            ):
                continue

            if decision == "NO_VALUE" and not no_value_repair:
                continue

            row_index = repair.get(
                "row_index"
            )

            original = repair.get(
                "original_value"
            )

            reason = repair.get(
                "reason",
                "",
            )

            evidence = (
                LLMResponseParser._clean_evidence(
                    repair.get(
                        "evidence",
                        [],
                    )
                )
            )

            why_this_value = LLMResponseParser._clean_why_this_value(
                repair.get("why_this_value"),
                reason=reason,
                evidence=evidence,
                original=original,
                replacement=replacement,
            )

            # ------------------------------------------------
            # Per-row confidence is preferred when available.
            # ------------------------------------------------

            repair_confidence = (
                LLMResponseParser._normalize_confidence(
                    repair.get(
                        "confidence",
                        data.get(
                            "confidence",
                            0.0,
                        ),
                    )
                )
            )

            supporting_rows = (
                LLMResponseParser._clean_row_indices(
                    repair.get(
                        "supporting_rows",
                        [],
                    )
                )
            )

            # ------------------------------------------------
            # Preserve Unit Normalization metadata.
            # ------------------------------------------------

            # Prefer row-level metadata, falling back to the top-level
            # response when the model provides unit metadata only once.
            source_unit = repair.get("source_unit", data.get("source_unit"))
            canonical_unit = repair.get("canonical_unit", data.get("canonical_unit"))
            repair_strategy = repair.get("repair_strategy", data.get("repair_strategy"))
            normalized_value = repair.get("normalized_value", data.get("normalized_value"))
            unit_column = repair.get("unit_column", data.get("unit_column"))
            normalized_unit = repair.get("normalized_unit", data.get("normalized_unit"))
            conversion = repair.get("conversion", data.get("conversion"))

            cleaned_repair = {
                "row_index": row_index,
                "original_value": original,
                "replacement_value": replacement,
                "repair_status": (
                    "NoValue"
                    if no_value_repair
                    else "Repaired"
                ),
                "reason": str(
                    reason
                ).strip(),
                "why_this_value": why_this_value,
                "evidence": evidence,
                "supporting_rows": supporting_rows,
                "confidence": round(
                    repair_confidence,
                    4,
                ),
            }

            # ------------------------------------------------
            # Only add Unit Normalization fields when they are
            # actually present / relevant.
            #
            # This prevents changing the structure of ordinary
            # LLM repairs unnecessarily.
            # ------------------------------------------------

            if is_unit_normalization:

                cleaned_repair.update(
                    {
                        "repair_strategy": (
                            str(
                                repair_strategy
                            ).strip()
                            if repair_strategy is not None
                            else "Unit Normalization"
                        ),
                        "source_unit": (
                            LLMResponseParser._clean_optional_text(
                                source_unit
                            )
                        ),
                        "canonical_unit": (
                            LLMResponseParser._clean_optional_text(
                                canonical_unit
                            )
                        ),
                        # Preserve the LLM's proposed value for review.
                        "normalized_value": (
                            normalized_value
                            if normalized_value is not None
                            else replacement
                        ),
                        "unit_column": (
                            LLMResponseParser._clean_optional_text(
                                unit_column
                            )
                        ),
                        "normalized_unit": (
                            LLMResponseParser._clean_optional_text(
                                normalized_unit
                            )
                        ),
                        "conversion": (
                            LLMResponseParser._clean_optional_text(
                                conversion
                            )
                        ),
                        "python_performs_conversion": False,
                        "llm_must_not_calculate_conversion": False,
                        "proposal_only": True,
                        "requires_user_approval": True,
                    }
                )

            cleaned_repairs.append(
                cleaned_repair
            )

        # ----------------------------------------------------
        # A REPAIR response must contain an executable repair.
        #
        # Unit Normalization is executable even when
        # replacement_value is None because the deterministic
        # UnitRepair layer calculates the replacement.
        # ----------------------------------------------------

        if not cleaned_repairs:
            raise ValueError(
                "LLM repair response did not contain an executable repair proposal."
            )

        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        confidence = (
            LLMResponseParser._normalize_confidence(
                data.get(
                    "confidence",
                    0.0,
                )
            )
        )

        # ----------------------------------------------------
        # General reason/evidence
        # ----------------------------------------------------

        reason = data.get(
            "reason",
            "",
        )

        evidence = (
            LLMResponseParser._clean_evidence(
                data.get(
                    "evidence",
                    [],
                )
            )
        )

        # ----------------------------------------------------
        # Proposal / attempt metadata
        # ----------------------------------------------------

        attempt_number = data.get(
            "attempt_number"
        )

        try:

            if attempt_number is not None:

                attempt_number = int(
                    attempt_number
                )

                attempt_number = max(
                    1,
                    min(
                        3,
                        attempt_number,
                    ),
                )

        except (
            TypeError,
            ValueError,
        ):

            attempt_number = None

        # ----------------------------------------------------
        # Preserve top-level Unit Normalization metadata.
        #
        # This is useful when the LLM puts the unit information
        # outside the individual repair object.
        # ----------------------------------------------------

        top_level_unit_metadata = {}

        if (
            LLMResponseParser._is_unit_normalization(
                data
            )
        ):

            top_level_unit_metadata = {
                "unit_normalization": True,
                "source_unit": (
                    LLMResponseParser._clean_optional_text(
                        data.get(
                            "source_unit"
                        )
                    )
                ),
                "canonical_unit": (
                    LLMResponseParser._clean_optional_text(
                        data.get(
                            "canonical_unit"
                        )
                    )
                ),
                "repair_strategy": (
                    LLMResponseParser._clean_optional_text(
                        data.get(
                            "repair_strategy"
                        )
                    )
                    or "Unit Normalization"
                ),
                # Preserve the model's proposed value for review.
                "normalized_value": data.get(
                    "normalized_value",
                    data.get("replacement_value", data.get("value")),
                ),
                "unit_column": (
                    LLMResponseParser._clean_optional_text(
                        data.get(
                            "unit_column"
                        )
                    )
                ),
                "normalized_unit": (
                    LLMResponseParser._clean_optional_text(
                        data.get(
                            "normalized_unit"
                        )
                    )
                ),
                "conversion": (
                    LLMResponseParser._clean_optional_text(
                        data.get(
                            "conversion"
                        )
                    )
                ),
                "python_performs_conversion": False,
                "llm_must_not_calculate_conversion": False,
                "proposal_only": True,
                "requires_user_approval": True,
            }

        return {
            "decision": decision,
            "repairs": cleaned_repairs,
            "confidence": round(
                confidence,
                4,
            ),
            "reason": str(
                reason
            ).strip(),
            "evidence": evidence,
            "attempt_number": attempt_number,
            "max_llm_attempts": 3,
            "proposal_only": True,
            "requires_user_approval": (
                decision == "REPAIR"
                and bool(
                    cleaned_repairs
                )
            ),
            **top_level_unit_metadata,
        }

    @staticmethod
    def _compact_ui_text(value: Any, max_words: int) -> str:
        """Normalize one UI sentence and cap it to a predictable word count."""
        if value is None:
            return ""
        text = re.sub(r"\s+", " ", str(value)).strip()
        text = re.sub(r"^[\s\-•*\d.)]+", "", text).strip()
        words = text.split()
        if len(words) <= max_words:
            return text
        shortened = " ".join(words[:max_words]).rstrip(".,;:")
        return shortened + "…"

    @staticmethod
    def _clean_why_this_value(
        value: Any,
        reason: Any = "",
        evidence: Any = None,
        original: Any = None,
        replacement: Any = None,
    ) -> List[str]:
        """Return exactly three concise UI-facing explanation points.

        Prefer the LLM's structured points when they are genuinely concise.
        If an older model returns fewer than three points, use a transparent
        fallback for any missing explanation points. Fallback text must not claim evidential support that
        the model did not actually provide.
        """
        items: List[str] = []

        def clean(item: Any) -> str:
            if item is None:
                return ""
            return re.sub(r"\s+", " ", re.sub(r"^[\s\-•*\d.)]+", "", str(item))).strip()

        def add(item: Any) -> None:
            text = clean(item)
            if text and text not in items:
                items.append(text)

        if isinstance(value, (list, tuple)):
            for item in value:
                add(item)
        elif isinstance(value, dict):
            for item in value.values():
                add(item)
        elif value is not None:
            for part in re.split(r"(?<=[.!?])\s+|\n+", str(value).strip()):
                add(part)

        # Preserve complete model-generated sentences. The prompt already
        # asks for concise points; truncating at a word count created visible
        # ellipses and removed the actual reasoning users need to evaluate.
        if len(items) >= 3:
            return items[:3]

        reason_text = clean(reason)
        evidence_items = []
        if isinstance(evidence, dict):
            evidence_items = list(evidence.values())
        elif isinstance(evidence, (list, tuple)):
            evidence_items = list(evidence)
        elif evidence:
            evidence_items = [evidence]

        evidence_texts = [clean(x) for x in evidence_items if clean(x)]

        original_text = clean(original)
        replacement_text = clean(replacement)

        # Fallback must not invent a generic claim that the replacement
        # is "most compatible". Use only the supplied reason/evidence and
        # disclose when the model failed to provide a usable explanation.
        issue = reason_text or (
            f"The original value {original_text} is missing or inconsistent; "
            "the model did not provide a specific rationale."
            if original_text else
            "The model did not provide a specific rationale for this proposal."
        )
        issue = issue.rstrip(" .") + "."

        if evidence_texts:
            context = LLMResponseParser._compact_ui_text(evidence_texts[0], 22)
            second_point = f"Supplied evidence: {context}"
        else:
            value_label = (
                f"Proposed value: {replacement_text}. "
                if replacement_text else ""
            )
            second_point = (
                value_label
                + "No specific supporting evidence was returned; verify this proposal manually."
            )
        second_point = second_point.rstrip(" .") + "."

        uncertainty_point = (
            "The available records do not fully confirm this value; verify it if greater certainty is needed."
        )
        uncertainty_point = uncertainty_point.rstrip(" .") + "."
        return [issue, second_point, uncertainty_point]

    # ========================================================
    # UNIT NORMALIZATION DETECTION
    # ========================================================

    @staticmethod
    def _is_unit_normalization(
        repair: Dict[str, Any],
    ) -> bool:
        """
        Determine whether a response/repair object represents
        Unit Normalization.

        This method is intentionally conservative.

        A repair is considered Unit Normalization when:
            - repair_strategy explicitly says Unit Normalization, OR
            - source_unit + canonical_unit are supplied, OR
            - unit_normalization is explicitly true.

        This prevents ordinary repairs with replacement_value=None
        from becoming executable repairs.
        """

        if not isinstance(
            repair,
            dict,
        ):
            return False

        # ----------------------------------------------------
        # Explicit boolean marker
        # ----------------------------------------------------

        unit_normalization = repair.get(
            "unit_normalization"
        )

        if isinstance(
            unit_normalization,
            bool,
        ):

            if unit_normalization:
                return True

        # ----------------------------------------------------
        # Explicit repair strategy
        # ----------------------------------------------------

        strategy = repair.get(
            "repair_strategy"
        )

        if strategy is not None:

            normalized_strategy = (
                str(
                    strategy
                )
                .strip()
                .lower()
            )

            if normalized_strategy in {
                "unit normalization",
                "unit normalisation",
                "unit normalization / conversion",
                "unit normalisation / conversion",
            }:

                return True

        # ----------------------------------------------------
        # Source + canonical unit pair
        # ----------------------------------------------------

        source_unit = repair.get(
            "source_unit"
        )

        canonical_unit = repair.get(
            "canonical_unit"
        )

        if (
            source_unit is not None
            and canonical_unit is not None
            and str(
                source_unit
            ).strip()
            and str(
                canonical_unit
            ).strip()
        ):

            return True

        return False

    # ========================================================
    # OPTIONAL TEXT CLEANING
    # ========================================================

    @staticmethod
    def _clean_optional_text(
        value: Any,
    ) -> str | None:
        """
        Normalize optional textual metadata.

        Empty strings are returned as None so downstream logic
        can distinguish missing metadata from an actual value.
        """

        if value is None:
            return None

        text = str(
            value
        ).strip()

        if not text:
            return None

        return text

    # ========================================================
    # JSON PARSING
    # ========================================================

    @staticmethod
    def _parse_json(
        response: str,
    ) -> Dict[str, Any]:

        # First try the response exactly as returned.
        try:

            data = json.loads(
                response
            )

            if isinstance(
                data,
                dict,
            ):

                return data

        except json.JSONDecodeError:
            pass

        # ----------------------------------------------------
        # Remove accidental Markdown fences.
        # ----------------------------------------------------

        cleaned = response.strip()

        if cleaned.startswith(
            "```"
        ):

            lines = cleaned.splitlines()

            if lines:

                # Remove the opening fence, including ```json,
                # ```JSON, or any other accidental language label.
                lines = lines[1:]

            if (
                lines
                and lines[-1].strip()
                == "```"
            ):

                lines = lines[:-1]

            cleaned = "\n".join(
                lines
            ).strip()

            try:

                data = json.loads(
                    cleaned
                )

                if isinstance(
                    data,
                    dict,
                ):

                    return data

            except json.JSONDecodeError:
                pass

        # ----------------------------------------------------
        # Recover a JSON object when the model accidentally adds
        # a short piece of text before/after the object.
        #
        # This is intentionally conservative: the parser only
        # accepts the first balanced JSON object that can be
        # decoded successfully.
        # ----------------------------------------------------

        candidate = (
            LLMResponseParser._extract_json_object(
                cleaned
            )
        )

        if candidate is not None:

            try:

                data = json.loads(
                    candidate
                )

                if isinstance(
                    data,
                    dict,
                ):

                    return data

            except json.JSONDecodeError:
                pass

        raise ValueError(
            "Invalid JSON returned by LLM repair."
        )

    @staticmethod
    def _extract_json_object(
        text: str,
    ) -> str | None:

        start = text.find(
            "{"
        )

        if start < 0:
            return None

        depth = 0
        in_string = False
        escaped = False

        for position in range(
            start,
            len(text),
        ):

            char = text[position]

            if in_string:

                if escaped:

                    escaped = False
                    continue

                if char == "\\":
                    escaped = True
                    continue

                if char == '"':
                    in_string = False

                continue

            if char == '"':

                in_string = True
                continue

            if char == "{":

                depth += 1

            elif char == "}":

                depth -= 1

                if depth == 0:

                    return text[
                        start : position + 1
                    ]

        return None

    # ========================================================
    # EVIDENCE NORMALIZATION
    # ========================================================

    @staticmethod
    def _clean_evidence(
        evidence: Any,
    ) -> List[Any]:

        if evidence is None:
            return []

        if not isinstance(
            evidence,
            list,
        ):

            # Preserve a single textual evidence item rather than
            # silently dropping it.
            return [
                str(
                    evidence
                ).strip()
            ]

        cleaned: List[Any] = []

        for item in evidence:

            if isinstance(
                item,
                dict,
            ):

                # Preserve structured evidence. This is important:
                # converting dictionaries to strings would prevent the
                # frontend from displaying source row/type/value cleanly.
                cleaned_item = dict(
                    item
                )

                if (
                    "source_type"
                    in cleaned_item
                ):

                    cleaned_item[
                        "source_type"
                    ] = str(
                        cleaned_item[
                            "source_type"
                        ]
                    ).strip()

                if (
                    "column"
                    in cleaned_item
                ):

                    cleaned_item[
                        "column"
                    ] = str(
                        cleaned_item[
                            "column"
                        ]
                    ).strip()

                if (
                    "relationship"
                    in cleaned_item
                ):

                    cleaned_item[
                        "relationship"
                    ] = str(
                        cleaned_item[
                            "relationship"
                        ]
                    ).strip()

                cleaned.append(
                    cleaned_item
                )

            else:

                value = str(
                    item
                ).strip()

                if value:

                    cleaned.append(
                        value
                    )

        # Keep the UI evidence compact. Structured evidence is preserved
        # because the frontend may use its fields individually. Text evidence
        # is capped and the list is limited to the three strongest items.
        compacted = []
        for item in cleaned[:3]:
            if isinstance(item, dict):
                compacted.append(item)
            else:
                compacted.append(LLMResponseParser._compact_ui_text(item, 16))

        return compacted

    # ========================================================
    # SUPPORTING ROW NORMALIZATION
    # ========================================================

    @staticmethod
    def _clean_row_indices(
        row_indices: Any,
    ) -> List[Any]:
        """Keep only usable dataset row identifiers."""

        if row_indices is None:
            return []

        if not isinstance(
            row_indices,
            list,
        ):

            row_indices = [
                row_indices
            ]

        cleaned = []

        for value in row_indices:

            if (
                value is None
                or value == ""
            ):
                continue

            # Preserve numeric row indices as numbers where possible.
            try:

                if (
                    isinstance(
                        value,
                        str,
                    )
                    and value.strip().isdigit()
                ):

                    value = int(
                        value.strip()
                    )

            except Exception:
                pass

            cleaned.append(
                value
            )

        return cleaned

    # ========================================================
    # CONFIDENCE NORMALIZATION
    # ========================================================

    @staticmethod
    def _normalize_confidence(
        confidence: Any,
    ) -> float:

        try:

            confidence = float(
                confidence
            )

        except (
            TypeError,
            ValueError,
        ):

            return 0.0

        # Some LLM responses may return 95 instead of 0.95.
        if confidence > 1:

            confidence /= 100.0

        return max(
            0.0,
            min(
                1.0,
                confidence,
            ),
        )