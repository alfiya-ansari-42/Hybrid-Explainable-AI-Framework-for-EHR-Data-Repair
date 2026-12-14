"""
Repair Dispatcher

Routes repair execution directly from the taxonomy explicitly
selected by the user.

The repair method is NOT selected by Layer 3 or an LLM.

Taxonomy -> Repair Method routing:

    Placeholder Values
        -> Rule-Based Repair

    Duplicate Records
        -> Rule-Based Repair

    Statistical Anomalies
        -> Statistical Repair

    Implausible Values
        -> LLM-Based Repair

    Temporal Inconsistencies
        -> LLM-Based Repair

    Unit Inconsistencies
        -> Hybrid Unit Repair
           Python performs deterministic conversion;
           the LLM provides explanations only.

    Semantic & Contextual Inconsistencies
        -> LLM-Based Repair

The dispatcher prepares the assessment metadata required by
Layer 5 and forwards proposal/review information to the LLM
repair engine.

The dispatcher itself never commits an LLM proposal to the
live dataset.
"""

from typing import Optional

from modules.common.ehr_dataset import EHRDataset
from modules.common.assessment_result import AssessmentResult
from modules.common.repair_result import RepairResult
from modules.common.repair_method import RepairMethod

from .repair_factory import RepairFactory


# Execution mode is read lazily from the application state so this
# dispatcher remains usable by the lower-level repair modules without
# introducing an import-time dependency cycle.



class RepairDispatcher:
    """
    Dispatch repair execution using the user-selected taxonomy.

    Layer 3 is no longer responsible for selecting the repair
    method. The user-selected taxonomy is the authoritative input.

    Unit Inconsistencies use a hybrid path: this dispatcher sends
    the request to LLMRepair for workflow coordination and explanation,
    while rule_based.UnitRepair performs numerical conversion.
    """

    MAX_LLM_ATTEMPTS = 3

    HUMAN_MODE = "Human-in-the-Loop"
    AUTOMATIC_MODE = "Fully Automatic"

    # =========================================================
    # EXECUTION MODE NORMALIZATION
    # =========================================================

    @staticmethod
    def _execution_mode() -> Optional[str]:
        """
        Return the canonical execution mode selected by the user.

        Layer 5 does not select the execution mode; Layer 4 does.
        This method only reads that state so the repair metadata can
        accurately describe whether the current operation belongs to
        Human-in-the-Loop or Fully Automatic execution.
        """

        try:
            from backend.core.state import app_state
        except Exception:
            return None

        mode = getattr(
            app_state,
            "execution_mode",
            None,
        )

        if mode is None:
            return None

        normalized = str(mode).strip()

        if normalized in {
            "human",
            "Human",
            "human-in-the-loop",
            "Human-in-the-Loop",
        }:
            return RepairDispatcher.HUMAN_MODE

        if normalized in {
            "automatic",
            "Automatic",
            "fully automatic",
            "Fully Automatic",
            "fully-automatic",
            "Fully-Automatic",
            "fully_automatic",
            "Fully_Automatic",
        }:
            return RepairDispatcher.AUTOMATIC_MODE

        # Preserve any future/custom mode instead of silently
        # changing it. The execution service remains authoritative.
        return normalized

    # =========================================================
    # TAXONOMY -> REPAIR METHOD
    # =========================================================

    TAXONOMY_TO_METHOD = {
        "Placeholder Values": RepairMethod.RULE_BASED,
        "Duplicate Records": RepairMethod.RULE_BASED,
        "Statistical Anomalies": RepairMethod.STATISTICAL,
        "Implausible Values": RepairMethod.LLM_BASED,
        "Temporal Inconsistencies": RepairMethod.LLM_BASED,
        # This routes through LLMRepair only because that engine
        # coordinates the unit workflow and explanation. The actual
        # numeric conversion is performed by rule_based.UnitRepair.
        "Unit Inconsistencies": RepairMethod.LLM_BASED,
        "Semantic & Contextual Inconsistencies": RepairMethod.LLM_BASED,
    }

    # =========================================================
    # TAXONOMY NORMALIZATION
    # =========================================================

    @staticmethod
    def _taxonomy_value(taxonomy) -> Optional[str]:
        """
        Safely convert a taxonomy enum/string to its string value.
        """

        if taxonomy is None:
            return None

        value = getattr(
            taxonomy,
            "value",
            taxonomy,
        )

        if value is None:
            return None

        return str(
            value
        ).strip()

    # =========================================================
    # DIRECT ROUTING
    # =========================================================

    @classmethod
    def _method_for_taxonomy(
        cls,
        taxonomy,
    ) -> RepairMethod:
        """
        Determine the repair method directly from the selected
        taxonomy.

        This is deterministic and does not call an LLM.
        """

        taxonomy_value = cls._taxonomy_value(
            taxonomy
        )

        if taxonomy_value not in cls.TAXONOMY_TO_METHOD:
            raise ValueError(
                "Unsupported or missing repair taxonomy: "
                f"{taxonomy_value!r}. "
                "The taxonomy must be one of the seven supported "
                "error taxonomies."
            )

        return cls.TAXONOMY_TO_METHOD[
            taxonomy_value
        ]

    # =========================================================
    # LLM METHOD IDENTIFICATION
    # =========================================================

    @staticmethod
    def _is_llm_method(
        repair_method,
    ) -> bool:
        """
        Determine whether a repair method is LLM-based.

        Supports both RepairMethod enum values and strings.
        """

        if repair_method is None:
            return False

        if isinstance(
            repair_method,
            RepairMethod,
        ):
            return (
                repair_method
                == RepairMethod.LLM_BASED
            )

        value = getattr(
            repair_method,
            "value",
            repair_method,
        )

        normalized = str(
            value
        ).strip().upper()

        return normalized in {
            "LLM",
            "LLM_BASED",
            "LLM-BASED",
            "LLM BASED",
            "LLM REPAIR",
            "LLM-BASED REPAIR",
            "LLM BASED REPAIR",
        }

    # =========================================================
    # MEDICAL COLUMN IDENTIFICATION
    # =========================================================

    @staticmethod
    def _is_medical_column(
        assessment: AssessmentResult,
    ) -> bool:
        """
        Determine whether the selected column is clinically
        meaningful.

        This information is useful for contextual LLM repair,
        but it is NOT used to choose the repair method.

        The taxonomy already determines the repair method.
        """

        metadata = getattr(
            assessment,
            "metadata",
            None,
        ) or {}

        value = metadata.get(
            "is_medical_column"
        )

        if isinstance(
            value,
            bool,
        ):
            return value

        clinical_entity = getattr(
            assessment,
            "clinical_entity",
            None,
        )

        if clinical_entity is not None:

            entity_value = getattr(
                clinical_entity,
                "value",
                clinical_entity,
            )

            if entity_value is not None:

                normalized = str(
                    entity_value
                ).strip().lower()

                if normalized not in {
                    "",
                    "none",
                    "null",
                    "unknown",
                    "identifier",
                    "id",
                }:
                    return True

        return False

    # =========================================================
    # LLM CONTEXT
    # =========================================================

    @staticmethod
    def _prepare_llm_context(
        assessment: AssessmentResult,
    ) -> None:
        """
        Prepare metadata required by the LLM repair workflow.

        This method does not determine taxonomy or repair method.

        The taxonomy and repair method have already been selected
        deterministically before this method is called.
        """

        metadata = getattr(
            assessment,
            "metadata",
            None,
        )

        if metadata is None:
            metadata = {}
            assessment.metadata = metadata

        metadata[
            "llm_repair"
        ] = True

        metadata.setdefault(
            "context_required",
            True,
        )

        metadata.setdefault(
            "do_not_guess",
            True,
        )

        metadata.setdefault(
            "preserve_original_if_repair_failed",
            True,
        )

        # These fields are generated for the current repair attempt.
        # Reset them instead of using setdefault(), which can preserve
        # a previous attempt's proposal or evidence during a retry.
        metadata["context_columns"] = []
        metadata["related_records"] = []
        metadata["context_evidence"] = []
        metadata["llm_decision"] = None
        metadata["llm_proposed_value"] = None
        metadata["llm_confidence"] = None
        metadata["llm_reason"] = None
        metadata["repair_details"] = []

    # =========================================================
    # TAXONOMY-SPECIFIC LLM FLAGS
    # =========================================================

    @staticmethod
    def _prepare_taxonomy_metadata(
        assessment: AssessmentResult,
        taxonomy_value: str,
    ) -> None:
        """
        Store explicit taxonomy information required by Layer 5.

        Unit Inconsistencies receives additional metadata describing
        that the LLM is responsible for semantic unit reasoning
        while Python performs deterministic conversion.
        """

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

        # Remove taxonomy-specific flags from any previous repair.
        # Otherwise reusing an assessment for another taxonomy can
        # accidentally carry stale requirements into the new route.
        # Statistical Anomalies may arrive here after the user has selected
        # a Human-in-the-Loop repair strategy (Mean, Median, Custom, or KNN).
        # Preserve that explicit choice so the statistical repair service can
        # apply the approved strategy and any row-specific KNN estimates.
        # For every other taxonomy, clear stale strategy metadata as before.
        keys_to_clear = (
            "unit_normalization",
            "llm determines canonical unit",
            "python determines canonical unit",
            "python performs conversion",
            "llm_must_not_calculate_conversion",
            "preserve_canonical_rows",
            "scan_complete_attribute_group",
            "requires_evidence",
            "requires_temporal_evidence",
            "requires_contextual_evidence",
        )
        if taxonomy_value != "Statistical Anomalies":
            keys_to_clear = ("repair_strategy",) + keys_to_clear

        for key in keys_to_clear:
            metadata.pop(key, None)

        # -----------------------------------------------------
        # Unit Inconsistency
        # -----------------------------------------------------

        if taxonomy_value == "Unit Inconsistencies":

            # Unit normalization uses exactly the two columns selected by
            # the user: the numeric measurement/value column and its unit
            # column. Do not infer a grouping or measurement-context column.
            selected_column_aliases = {
                "value_column": (
                    "value_column",
                    "selected_value_column",
                ),
                "unit_column": (
                    "unit_column",
                    "selected_unit_column",
                ),
            }

            for canonical_key, aliases in selected_column_aliases.items():
                selected_value = next(
                    (
                        metadata.get(alias)
                        for alias in aliases
                        if metadata.get(alias) not in (None, "")
                    ),
                    None,
                )
                if selected_value is not None:
                    metadata[canonical_key] = str(selected_value).strip()

            # Remove stale configuration from earlier three-column runs.
            for stale_key in (
                "grouping_column",
                "selected_grouping_column",
                "group_column",
                "grouping_is_context_only",
                "measurement_context_column",
            ):
                metadata.pop(stale_key, None)

            metadata[
                "repair_strategy"
            ] = "Unit Normalization"

            metadata[
                "unit_normalization"
            ] = True

            metadata[
                "llm determines canonical unit"
            ] = False

            metadata[
                "python determines canonical unit"
            ] = True

            metadata[
                "python performs conversion"
            ] = True

            metadata[
                "llm_must_not_calculate_conversion"
            ] = True

            metadata[
                "preserve_canonical_rows"
            ] = True

            metadata[
                "scan_complete_attribute_group"
            ] = True

        # -----------------------------------------------------
        # Implausible Values
        # -----------------------------------------------------

        elif taxonomy_value == "Implausible Values":

            metadata[
                "repair_strategy"
            ] = "LLM-Based Medical Reasoning"

            metadata[
                "requires_evidence"
            ] = True

        # -----------------------------------------------------
        # Temporal Inconsistencies
        # -----------------------------------------------------

        elif taxonomy_value == "Temporal Inconsistencies":

            metadata[
                "repair_strategy"
            ] = "LLM-Based Temporal Reasoning"

            metadata[
                "requires_temporal_evidence"
            ] = True

        # -----------------------------------------------------
        # Semantic & Contextual
        # -----------------------------------------------------

        elif (
            taxonomy_value
            == "Semantic & Contextual Inconsistencies"
        ):

            metadata[
                "repair_strategy"
            ] = "LLM-Based Semantic Reasoning"

            metadata[
                "requires_contextual_evidence"
            ] = True

    # =========================================================
    # LLM ATTEMPT NORMALIZATION
    # =========================================================

    @classmethod
    def _normalize_attempt_number(
        cls,
        attempt_number,
    ) -> int:
        """
        Normalize an LLM attempt number to 1..3.
        """

        try:
            value = int(
                attempt_number
            )

        except (
            TypeError,
            ValueError,
        ):
            value = 1

        return max(
            1,
            min(
                cls.MAX_LLM_ATTEMPTS,
                value,
            ),
        )

    # =========================================================
    # REVIEW METADATA
    # =========================================================

    @classmethod
    def _prepare_review_metadata(
        cls,
        assessment: AssessmentResult,
        attempt_number: int,
        review_feedback: Optional[str],
        additional_information: Optional[str],
    ) -> None:
        """
        Store human-review information for the LLM repair engine.
        """

        metadata = getattr(
            assessment,
            "metadata",
            None,
        )

        if metadata is None:
            metadata = {}
            assessment.metadata = metadata

        metadata[
            "attempt_number"
        ] = attempt_number

        metadata[
            "max_llm_attempts"
        ] = cls.MAX_LLM_ATTEMPTS

        metadata[
            "review_feedback"
        ] = review_feedback

        metadata[
            "additional_information"
        ] = additional_information

        # -----------------------------------------------------
        # Execution-mode metadata
        # -----------------------------------------------------
        #
        # Layer 5 generates the LLM proposal in both modes. The
        # distinction is made by the orchestration layer:
        #
        #   HITL      -> proposal is returned and waits for review
        #   Automatic -> proposal is generated and then applied by
        #                 RepairService without a review screen
        #
        # Keeping proposal_only=True here is intentional: it prevents
        # the LLM engine from mutating the live dataset while producing
        # its proposal. Automatic execution applies the cached proposal
        # explicitly after generation.
        # -----------------------------------------------------

        execution_mode = cls._execution_mode()
        automatic = execution_mode == cls.AUTOMATIC_MODE

        metadata[
            "execution_mode"
        ] = execution_mode

        metadata[
            "human_in_loop"
        ] = not automatic

        metadata[
            "automatic_execution"
        ] = automatic

        metadata[
            "approval_required"
        ] = not automatic

        metadata[
            "proposal_only"
        ] = True

        metadata[
            "requires_user_approval"
        ] = not automatic

        metadata[
            "require_user_approval"
        ] = not automatic

    # =========================================================
    # LLM SAFETY METADATA
    # =========================================================

    @staticmethod
    def _prepare_llm_safety_metadata(
        assessment: AssessmentResult,
    ) -> None:
        """
        Apply safety requirements for LLM-generated repair
        proposals.

        The original value is preserved whenever the LLM cannot
        establish a sufficiently supported repair.
        """

        metadata = getattr(
            assessment,
            "metadata",
            None,
        )

        if metadata is None:
            metadata = {}
            assessment.metadata = metadata

        metadata.setdefault(
            "allow_repair_failed",
            True,
        )

        metadata.setdefault(
            "allow_guessing",
            False,
        )

        metadata.setdefault(
            "use_frequency_as_evidence",
            False,
        )

        metadata.setdefault(
            "require_evidence_for_repair",
            True,
        )

        metadata.setdefault(
            "preserve_original_if_repair_failed",
            True,
        )

        execution_mode = RepairDispatcher._execution_mode()
        automatic = execution_mode == RepairDispatcher.AUTOMATIC_MODE

        metadata.setdefault(
            "execution_mode",
            execution_mode,
        )

        metadata.setdefault(
            "human_in_loop",
            not automatic,
        )

        metadata.setdefault(
            "automatic_execution",
            automatic,
        )

        metadata.setdefault(
            "approval_required",
            not automatic,
        )

        metadata.setdefault(
            "require_user_approval",
            not automatic,
        )

        metadata.setdefault(
            "proposal_only",
            True,
        )

    # =========================================================
    # MAIN DISPATCHER
    # =========================================================

    @classmethod
    def repair(
        cls,
        dataset: EHRDataset,
        assessment: AssessmentResult,
        attempt_number: int = 1,
        review_feedback: Optional[str] = None,
        additional_information: Optional[str] = None,
    ) -> RepairResult:

        # -----------------------------------------------------
        # Ensure metadata exists.
        # -----------------------------------------------------

        if getattr(
            assessment,
            "metadata",
            None,
        ) is None:
            assessment.metadata = {}

        # -----------------------------------------------------
        # STEP 1
        # Obtain the selected taxonomy.
        #
        # QualityAssessor already stores the selected taxonomy
        # as detected_taxonomy. Metadata is also supported as a
        # fallback for compatibility.
        # -----------------------------------------------------

        taxonomy = getattr(
            assessment,
            "detected_taxonomy",
            None,
        )

        if taxonomy is None:

            taxonomy = assessment.metadata.get(
                "selected_taxonomy"
            )

        taxonomy_value = cls._taxonomy_value(
            taxonomy
        )

        if taxonomy_value is None:

            raise ValueError(
                "No taxonomy was selected for repair. "
                "The user must select one of the seven supported "
                "error taxonomies before repair."
            )

        # -----------------------------------------------------
        # STEP 2
        # DIRECT TAXONOMY -> REPAIR METHOD ROUTING
        #
        # IMPORTANT:
        # Layer 3 is NOT consulted.
        # assessment.recommended_method is NOT used as the
        # routing authority.
        # -----------------------------------------------------

        repair_method = cls._method_for_taxonomy(
            taxonomy_value
        )

        # -----------------------------------------------------
        # Keep AssessmentResult compatible with the existing
        # architecture.
        #
        # This is a synchronization step, NOT a Layer 3
        # recommendation.
        # -----------------------------------------------------

        assessment.recommended_method = (
            repair_method
        )

        assessment.metadata[
            "selected_taxonomy"
        ] = taxonomy_value

        assessment.metadata[
            "routed_repair_method"
        ] = repair_method.value

        assessment.metadata[
            "routing_source"
        ] = "User-selected taxonomy"

        assessment.metadata[
            "layer3_method_selection"
        ] = False

        # -----------------------------------------------------
        # STEP 3
        # Taxonomy-specific metadata.
        # -----------------------------------------------------

        cls._prepare_taxonomy_metadata(
            assessment=assessment,
            taxonomy_value=taxonomy_value,
        )

        # Unit normalization is intentionally driven only by the two
        # explicitly selected columns (value_column and unit_column).
        # No label, grouping, patient, or admission column is inferred.

        # -----------------------------------------------------
        # STEP 3b
        # Preserve the Layer-4 execution-mode decision in Layer-5
        # metadata. The dispatcher never changes the selected mode.
        # -----------------------------------------------------

        execution_mode = cls._execution_mode()

        assessment.metadata[
            "execution_mode"
        ] = execution_mode

        assessment.metadata[
            "human_in_loop"
        ] = execution_mode == cls.HUMAN_MODE

        assessment.metadata[
            "automatic_execution"
        ] = execution_mode == cls.AUTOMATIC_MODE

        assessment.metadata[
            "approval_required"
        ] = execution_mode == cls.HUMAN_MODE

        # -----------------------------------------------------
        # STEP 4
        # Determine whether this route uses the LLM.
        # -----------------------------------------------------

        is_llm_method = cls._is_llm_method(
            repair_method
        )

        assessment.metadata[
            "is_llm_repair"
        ] = is_llm_method

        # -----------------------------------------------------
        # STEP 5
        # Medical/domain information is contextual only.
        #
        # It does NOT control repair-method selection.
        # -----------------------------------------------------

        is_medical = cls._is_medical_column(
            assessment
        )

        assessment.metadata[
            "is_medical_column"
        ] = is_medical

        # -----------------------------------------------------
        # STEP 6
        # Prepare LLM context whenever the selected taxonomy
        # requires LLM-based repair.
        #
        # This is intentionally NOT restricted to medical
        # columns.
        #
        # Unit, Temporal and Semantic/Contextual routes may
        # require LLM reasoning regardless of the metadata
        # classification.
        # -----------------------------------------------------

        if is_llm_method:

            cls._prepare_llm_context(
                assessment
            )

            cls._prepare_llm_safety_metadata(
                assessment
            )

            normalized_attempt = (
                cls._normalize_attempt_number(
                    attempt_number
                )
            )

            cls._prepare_review_metadata(
                assessment=assessment,
                attempt_number=normalized_attempt,
                review_feedback=review_feedback,
                additional_information=additional_information,
            )

        else:

            normalized_attempt = 1

        # -----------------------------------------------------
        # STEP 7
        # Ensure error rows metadata exists.
        # -----------------------------------------------------

        assessment.metadata.setdefault(
            "error_rows",
            [],
        )

        # -----------------------------------------------------
        # STEP 8
        # Create repair engine.
        #
        # RepairFactory receives the deterministic method and
        # taxonomy selected above.
        # -----------------------------------------------------

        repair_engine = RepairFactory.create(
            repair_method=repair_method,
            taxonomy=taxonomy,
        )

        # -----------------------------------------------------
        # STEP 9
        # Human override.
        # -----------------------------------------------------

        human_value = assessment.metadata.get(
            "user_modified_value"
        )

        if human_value is not None:

            assessment.metadata[
                "final_replacement_value"
            ] = human_value

        else:

            assessment.metadata[
                "final_replacement_value"
            ] = None

        # -----------------------------------------------------
        # STEP 10
        # Execute repair engine.
        #
        # LLM routes always remain proposal-only.
        # -----------------------------------------------------

        if is_llm_method:

            result = repair_engine.repair(
                dataset=dataset,
                assessment=assessment,
                attempt_number=normalized_attempt,
                review_feedback=review_feedback,
                additional_information=additional_information,
            )

        else:

            result = repair_engine.repair(
                dataset=dataset,
                assessment=assessment,
            )

        # -----------------------------------------------------
        # STEP 11
        # Preserve routing/context metadata.
        # -----------------------------------------------------

        if result is not None:

            result_metadata = dict(
                getattr(
                    result,
                    "metadata",
                    None,
                )
                or {}
            )

            # Always preserve routing information.

            result_metadata.setdefault(
                "selected_taxonomy",
                taxonomy_value,
            )

            result_metadata.setdefault(
                "routed_repair_method",
                repair_method.value,
            )

            result_metadata.setdefault(
                "routing_source",
                "User-selected taxonomy",
            )

            result_metadata.setdefault(
                "layer3_method_selection",
                False,
            )

            result_metadata.setdefault(
                "execution_mode",
                execution_mode,
            )

            result_metadata.setdefault(
                "human_in_loop",
                execution_mode == cls.HUMAN_MODE,
            )

            result_metadata.setdefault(
                "automatic_execution",
                execution_mode == cls.AUTOMATIC_MODE,
            )

            result_metadata.setdefault(
                "approval_required",
                execution_mode == cls.HUMAN_MODE,
            )

            result_metadata.setdefault(
                "is_llm_repair",
                is_llm_method,
            )

            result_metadata.setdefault(
                "is_medical_column",
                is_medical,
            )

            # -------------------------------------------------
            # Preserve LLM proposal/evidence information.
            # -------------------------------------------------

            if is_llm_method:

                for key in (
                    "execution_mode",
                    "human_in_loop",
                    "automatic_execution",
                    "approval_required",
                    "context_columns",
                    "related_records",
                    "context_evidence",
                    "llm_decision",
                    "llm_proposed_value",
                    "llm_confidence",
                    "llm_reason",
                    "allow_repair_failed",
                    "require_evidence_for_repair",
                    "preserve_original_if_repair_failed",
                    "attempt_number",
                    "max_llm_attempts",
                    "review_feedback",
                    "additional_information",
                    "proposal_only",
                    "requires_user_approval",
                    "require_user_approval",
                    "repair_details",
                    "llm_proposed_values",
                    "proposed_replacements",
                    "next_action",
                    "repair_strategy",
                    "unit_normalization",
                    "llm determines canonical unit",
                    "python performs conversion",
                    "llm_must_not_calculate_conversion",
                    "preserve_canonical_rows",
                    "scan_complete_attribute_group",
                    # Two-column configuration for unit normalization.
                    "value_column",
                    "selected_value_column",
                    "unit_column",
                    "selected_unit_column",
                    "combined_value_unit",
                ):

                    if key in assessment.metadata:

                        result_metadata.setdefault(
                            key,
                            assessment.metadata[
                                key
                            ],
                        )

                # -------------------------------------------------
                # Keep the concrete proposed value available.
                # -------------------------------------------------

                concrete_after = getattr(
                    result,
                    "after_value",
                    None,
                )

                if concrete_after is not None:

                    result_metadata.setdefault(
                        "llm_proposed_value",
                        concrete_after,
                    )

                    result_metadata.setdefault(
                        "proposed_value",
                        concrete_after,
                    )

            result.metadata = result_metadata

        return result