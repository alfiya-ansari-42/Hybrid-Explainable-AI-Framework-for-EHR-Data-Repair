from fastapi import HTTPException

from backend.core.state import app_state

from modules.layer3_method_selection.llm_assessment import LLMAssessment


class MethodSelectionService:
    """
    Service responsible for LLM-based repair-method selection.

    The user-selected taxonomy from Layer 2 remains authoritative.
    The LLM selects the repair method; it must not replace the
    taxonomy explicitly selected by the user.
    """

    @staticmethod
    def _enum_value(value):
        """Return the plain value of an enum or object."""
        if hasattr(value, "value"):
            return value.value

        return str(value) if value is not None else None

    @staticmethod
    def run():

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

        if app_state.selected_taxonomy is None:
            raise HTTPException(
                status_code=400,
                detail="Please select an error taxonomy first.",
            )

        if not app_state.dataset.profile.get(
            "quality_assessment"
        ):
            raise HTTPException(
                status_code=400,
                detail="Please run Quality Assessment first.",
            )

        # ============================================================
        # RUN LLM METHOD SELECTION
        # ============================================================

        llm = LLMAssessment()

        assessment = llm.assess(
            dataset=app_state.dataset,
            column_name=app_state.selected_column,
        )

        if assessment is None:
            raise HTTPException(
                status_code=500,
                detail="LLM method selection returned no result.",
            )

        # ============================================================
        # PRESERVE USER-SELECTED TAXONOMY
        # ============================================================
        #
        # Layer 2 is authoritative for taxonomy selection.
        # The LLM is allowed to recommend a repair method, but it
        # must not silently replace the taxonomy selected by the user.
        #

        user_taxonomy = app_state.selected_taxonomy

        llm_taxonomy = self_taxonomy = (
            MethodSelectionService._enum_value(
                getattr(
                    assessment,
                    "detected_taxonomy",
                    None,
                )
            )
        )

        if llm_taxonomy != user_taxonomy:

            # Preserve the LLM result for traceability while ensuring
            # the active workflow continues with the user's taxonomy.
            metadata = getattr(
                assessment,
                "metadata",
                None,
            )

            if not isinstance(metadata, dict):
                metadata = {}

            metadata["llm_detected_taxonomy"] = llm_taxonomy
            metadata["user_selected_taxonomy"] = user_taxonomy
            metadata["taxonomy_source"] = "user_selection"

            assessment.metadata = metadata

            # Override only the active taxonomy used by the workflow.
            if hasattr(
                assessment,
                "detected_taxonomy",
            ):
                try:
                    taxonomy_type = type(
                        assessment.detected_taxonomy
                    )

                    if hasattr(
                        taxonomy_type,
                        user_taxonomy,
                    ):
                        assessment.detected_taxonomy = (
                            getattr(
                                taxonomy_type,
                                user_taxonomy,
                            )
                        )
                    else:
                        assessment.detected_taxonomy = (
                            user_taxonomy
                        )

                except Exception:
                    assessment.detected_taxonomy = (
                        user_taxonomy
                    )

        # ============================================================
        # STORE CURRENT ASSESSMENT
        # ============================================================

        app_state.assessment = assessment

        # ============================================================
        # RETURN METHOD SELECTION RESULT
        # ============================================================

        return {
            "column_name": (
                assessment.column_name
            ),

            "clinical_entity": (
                MethodSelectionService._enum_value(
                    assessment.clinical_entity
                )
            ),

            "detected_taxonomy": (
                user_taxonomy
            ),

            "recommended_method": (
                MethodSelectionService._enum_value(
                    assessment.recommended_method
                )
            ),

            "confidence": (
                assessment.confidence
            ),

            "reasoning": (
                assessment.reasoning
            ),

            "metadata": (
                assessment.metadata
            ),
        }