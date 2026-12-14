"""
Response Parser

Parses and validates the JSON response returned by the
LLM and converts it into an AssessmentResult object.
"""

import json
import re

from modules.common.assessment_result import AssessmentResult
from modules.common.clinical_entity import ClinicalEntity
from modules.common.repair_method import RepairMethod
from modules.common.taxonomy import Taxonomy


class ResponseParser:
    """
    Parses the LLM response.
    """

    @staticmethod
    def parse(
        column_name: str,
        response: str,
        selected_taxonomy: str = None,
    ) -> AssessmentResult:
        """
        Parse the LLM response.

        When selected_taxonomy is supplied by the application,
        it takes precedence over any taxonomy returned by the LLM.
        """

        # --------------------------------------------------
        # Extract JSON from LLM response
        # --------------------------------------------------

        response = response.strip()

        # Case 1: Markdown JSON block
        match = re.search(
            r"```json\s*(\{.*?\})\s*```",
            response,
            flags=re.DOTALL,
        )

        if match:
            response = match.group(1)

        else:
            # Case 2: First JSON object
            match = re.search(
                r"\{.*\}",
                response,
                flags=re.DOTALL,
            )

            if match:
                response = match.group(0)

        # --------------------------------------------------
        # Parse JSON
        # --------------------------------------------------

        try:
            data = json.loads(response)

        except json.JSONDecodeError as exc:
            raise ValueError(
                "The LLM returned invalid JSON."
            ) from exc

        clinical_entity = ResponseParser._clinical_entity(
            data.get("clinical_entity")
        )

        # Version 2: the user's selected taxonomy is authoritative.
        # The LLM response must not override this selection.
        if selected_taxonomy is not None:
            taxonomy = ResponseParser._taxonomy(
                selected_taxonomy
            )
            data["taxonomy"] = taxonomy.value
        else:
            # Backward compatibility for callers not yet updated.
            taxonomy = ResponseParser._taxonomy(
                data.get("taxonomy")
            )

        repair_method = ResponseParser._repair_method(
            data.get("recommended_method")
        )

        confidence = ResponseParser._confidence(
            data.get("confidence", 0.0)
        )

        reasoning = str(
            data.get("reasoning", "")
        ).strip()

        return AssessmentResult(
            column_name=column_name,
            clinical_entity=clinical_entity,
            detected_taxonomy=taxonomy,
            recommended_method=repair_method,
            confidence=confidence,
            reasoning=reasoning,
            metadata=data,
        )

    @staticmethod
    def _confidence(value) -> float:
        """
        Normalize confidence to the range [0,1].
        """

        try:
            confidence = float(value)

        except (TypeError, ValueError):
            confidence = 0.0

        if confidence > 1:
            confidence /= 100.0

        confidence = max(
            0.0,
            min(1.0, confidence),
        )

        return round(confidence, 4)

    @staticmethod
    def _clinical_entity(
        value: str,
    ) -> ClinicalEntity:

        if value is None:
            return ClinicalEntity.OTHER

        value = value.strip().lower()

        for entity in ClinicalEntity:
            if entity.value.lower() == value:
                return entity

        return ClinicalEntity.OTHER

    @staticmethod
    def _taxonomy(
        value: str,
    ) -> Taxonomy:

        if value is None:
            return Taxonomy.UNKNOWN

        value = value.strip().lower()

        for taxonomy in Taxonomy:
            if taxonomy.value.lower() == value:
                return taxonomy

        return Taxonomy.UNKNOWN

    @staticmethod
    def _repair_method(
        value: str,
    ) -> RepairMethod:

        if value is None:
            return RepairMethod.UNKNOWN

        value = value.strip().lower()

        for method in RepairMethod:
            if method.value.lower() == value:
                return method

        return RepairMethod.UNKNOWN