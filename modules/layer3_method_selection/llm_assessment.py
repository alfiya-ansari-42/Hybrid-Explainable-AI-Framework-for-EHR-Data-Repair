"""
LLM Assessment

Coordinates the complete LLM-based assessment workflow.

The user selects the quality taxonomy before this module runs.
The LLM provides contextual reasoning and a repair-method recommendation.
The Python policy layer protects final repair-method routing.
"""

from openai import OpenAI

from config import OPENAI_MODEL

from modules.common.assessment_result import AssessmentResult
from modules.common.ehr_dataset import EHRDataset
from modules.common.repair_method import RepairMethod
from modules.common.taxonomy import Taxonomy

from .assessment_context import AssessmentContext
from .prompt_builder import PromptBuilder
from .response_parser import ResponseParser


class LLMAssessment:
    """
    Performs LLM-based assessment for a selected EHR column.
    """

    def __init__(self) -> None:

        self.model = OPENAI_MODEL
        self.client = OpenAI()

    # =================================================
    # MAIN ASSESSMENT
    # =================================================

    def assess(
        self,
        dataset: EHRDataset,
        column_name: str,
    ) -> AssessmentResult:
        """
        Assess a selected column using the LLM.
        """

        # -------------------------------------------------
        # Read the user's selected taxonomy from Layer 2
        # -------------------------------------------------

        quality_assessment = dataset.profile.get(
            "quality_assessment",
            {},
        )
        selected_taxonomy = quality_assessment.get(
            "selected_taxonomy"
        )

        if selected_taxonomy is None:
            raise ValueError(
                "No user-selected taxonomy was found in "
                "dataset.profile['quality_assessment']['selected_taxonomy']."
            )

        # -------------------------------------------------
        # Build assessment context
        # -------------------------------------------------

        context = AssessmentContext.build(
            dataset=dataset,
            column_name=column_name,
        )
        context["selected_taxonomy"] = (
            selected_taxonomy.value
            if hasattr(selected_taxonomy, "value")
            else str(selected_taxonomy)
        )

        # -------------------------------------------------
        # Build LLM prompt
        # -------------------------------------------------

        prompt = PromptBuilder.build(
            context
        )

        # -------------------------------------------------
        # Call LLM
        # -------------------------------------------------

        response_text = self._call_llm(
            prompt
        )

        print(
            "\n"
            + "=" * 80
        )

        print(
            "RAW LLM RESPONSE"
        )

        print(
            "=" * 80
        )

        print(
            response_text
        )

        print(
            "=" * 80
            + "\n"
        )

        # -------------------------------------------------
        # Parse LLM response
        # -------------------------------------------------

        assessment = ResponseParser.parse(
            column_name=column_name,
            response=response_text,
            selected_taxonomy=(
                context["selected_taxonomy"]
            ),
        )

        # -------------------------------------------------
        # Get issues detected by Layer 2
        # -------------------------------------------------

        detected_issues = (
            dataset.profile
            .get(
                "quality_assessment",
                {},
            )
            .get(
                "issues",
                {},
            )
            .get(
                column_name,
                [],
            )
        )

        # Version 2 policy: the user's selection is authoritative.
        # No taxonomy detection, fallback, or override is performed here.
        assessment.detected_taxonomy = ResponseParser._taxonomy(
            context["selected_taxonomy"]
        )
        assessment.metadata["selected_taxonomy"] = (
            assessment.detected_taxonomy.value
        )

        # -------------------------------------------------
        # Determine domain
        # -------------------------------------------------

        domain_info = context.get(
            "data_domain",
            {},
        )

        domain = domain_info.get(
            "domain",
            "Unknown",
        )

        # -------------------------------------------------
        # Determine final repair method
        #
        # This is the thesis routing policy.
        # -------------------------------------------------

        final_method = (
            self._select_repair_method(
                taxonomy=(
                    assessment
                    .detected_taxonomy
                ),
                domain=domain,
            )
        )

        original_method = (
            assessment
            .recommended_method
        )

        # -------------------------------------------------
        # Store final method
        # -------------------------------------------------

        assessment.recommended_method = (
            final_method
        )

        # -------------------------------------------------
        # Preserve method-policy information
        # -------------------------------------------------

        # -------------------------------------------------
        # Medical LLM repair workflow flag
        #
        # This flag is intentionally enabled ONLY when the
        # selected column belongs to the Clinical / Medical
        # domain and the final routing decision is
        # LLM-Based Repair.
        #
        # The Hybrid Repair layer can use this metadata to
        # activate the enhanced medical workflow:
        #   evidence -> explanation -> approval -> retry
        #   -> human-in-the-loop escalation.
        #
        # Non-medical columns continue through the existing
        # repair workflow without this enhanced behavior.
        # -------------------------------------------------

        is_medical_llm_repair = (
            final_method == RepairMethod.LLM_BASED
            and (
                domain == "Clinical / Medical"
                or assessment.detected_taxonomy == Taxonomy.UNIT_INCONSISTENCIES
            )
        )

        assessment.metadata[
            "method_policy"
        ] = {

            "data_domain":
                domain,

            "llm_recommended_method":
                (
                    original_method.value
                    if hasattr(
                        original_method,
                        "value",
                    )
                    else str(
                        original_method
                    )
                ),

            "final_method":
                final_method.value,

            "policy_applied":
                True,

            "medical_llm_repair":
                is_medical_llm_repair,

            "enhanced_medical_workflow":
                is_medical_llm_repair,

            "user_approval_required":
                is_medical_llm_repair,

            "max_llm_repair_attempts":
                3 if is_medical_llm_repair else 0,

            "human_in_loop_after_max_attempts":
                is_medical_llm_repair,
        }

        # Keep the same information at the top level of
        # assessment metadata so the API/UI can consume it
        # without needing to understand the internal policy
        # object structure.
        assessment.metadata[
            "medical_llm_repair"
        ] = is_medical_llm_repair

        assessment.metadata[
            "enhanced_medical_workflow"
        ] = is_medical_llm_repair

        # -------------------------------------------------
        # Find affected rows
        # -------------------------------------------------

        error_rows = []

        selected_taxonomy = (
            assessment.detected_taxonomy
        )

        for issue in detected_issues:

            issue_taxonomy = (
                issue.get(
                    "taxonomy"
                )
            )

            if (
                issue_taxonomy
                == selected_taxonomy
            ):

                error_rows = issue.get(
                    "row_indices",
                    issue.get(
                        "error_rows",
                        issue.get(
                            "affected_rows",
                            [],
                        ),
                    ),
                )

                break

        # -------------------------------------------------
        # Store metadata
        # -------------------------------------------------

        assessment.metadata[
            "error_rows"
        ] = error_rows

        assessment.metadata[
            "selected_taxonomy"
        ] = (
            assessment
            .detected_taxonomy
            .value
        )

        assessment.metadata[
            "data_domain"
        ] = domain

        if assessment.detected_taxonomy == Taxonomy.UNIT_INCONSISTENCIES:
            assessment.metadata["unit_normalization_required"] = True
            assessment.metadata["unit_context"] = context.get("unit_context", {})
            assessment.metadata["unit_normalization"] = assessment.metadata.get(
                "unit_normalization", {}
            )

        # -------------------------------------------------
        # Store assessment
        # -------------------------------------------------

        dataset.assessments.append(
            assessment
        )

        return assessment

    # =================================================
    # REPAIR METHOD POLICY
    # =================================================

    @staticmethod
    def _select_repair_method(
        taxonomy: Taxonomy,
        domain: str,
    ) -> RepairMethod:
        """
        Apply the thesis repair-method routing policy.

        Clinical / Medical:
            ALL detected taxonomies
            -> LLM-Based Repair

        Personal / Administrative:
            Statistical Anomalies
            -> Statistical Repair

            Other deterministic issues
            -> Rule-Based Repair

        Unknown:
            Statistical Anomalies
            -> Statistical Repair

            Other issues
            -> Rule-Based Repair
        """

        # -------------------------------------------------
        # CLINICAL / MEDICAL
        #
        # This check MUST happen first.
        #
        # Every medically meaningful column is handled
        # by the LLM-based repair layer.
        # -------------------------------------------------

        if (
            domain == "Clinical / Medical"
            or taxonomy == Taxonomy.UNIT_INCONSISTENCIES
        ):

            return RepairMethod.LLM_BASED

        # -------------------------------------------------
        # PERSONAL / ADMINISTRATIVE
        # -------------------------------------------------

        if (
            domain
            == "Personal / Administrative"
        ):

            if (
                taxonomy
                == Taxonomy.STATISTICAL_ANOMALIES
            ):

                return (
                    RepairMethod.STATISTICAL
                )

            return (
                RepairMethod.RULE_BASED
            )

        # -------------------------------------------------
        # UNKNOWN DOMAIN
        # -------------------------------------------------

        if (
            taxonomy
            == Taxonomy.STATISTICAL_ANOMALIES
        ):

            return (
                RepairMethod.STATISTICAL
            )

        return (
            RepairMethod.RULE_BASED
        )

    # =================================================
    # TAXONOMY FALLBACK
    # =================================================

    @staticmethod
    def _fallback_to_detected_taxonomy(
        assessment: AssessmentResult,
        detected_issues,
    ) -> AssessmentResult:
        """
        Prevent unsupported LLM taxonomies from entering
        the repair layer.
        """

        if not detected_issues:

            assessment.detected_taxonomy = (
                Taxonomy.UNKNOWN
            )

            assessment.metadata[
                "taxonomy_policy_fallback"
            ] = True

            return assessment

        first_issue = (
            detected_issues[0]
        )

        fallback_taxonomy = (
            first_issue.get(
                "taxonomy",
                Taxonomy.UNKNOWN,
            )
        )

        assessment.detected_taxonomy = (
            fallback_taxonomy
        )

        assessment.metadata[
            "taxonomy_policy_fallback"
        ] = True

        return assessment

    # =================================================
    # LLM CALL
    # =================================================

    def _call_llm(
        self,
        prompt: str,
    ) -> str:
        """
        Call the OpenAI API.
        """

        response = (
            self.client.responses.create(
                model=self.model,
                input=prompt,
                max_output_tokens=512,
            )
        )

        return (
            response.output_text
            or "{}"
        )