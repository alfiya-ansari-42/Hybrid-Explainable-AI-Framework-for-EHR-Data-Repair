"""
Repair Factory

Creates the appropriate repair engine based on the repair
method determined from the user's explicitly selected taxonomy.

The factory does NOT ask an LLM to select a repair method.

Taxonomy -> RepairMethod routing is performed by
RepairDispatcher.

This factory only maps the resulting RepairMethod and
taxonomy to the concrete repair engine.
"""

from modules.common.repair_method import RepairMethod


# ============================================================
# Rule-Based Repairs
# ============================================================

from .rule_based.placeholder_value_repair import (
    PlaceholderValueRepair,
)

from .rule_based.duplicate_record_repair import (
    DuplicateRecordRepair,
)


# ============================================================
# Statistical Repairs
# ============================================================

from .statistical.iqr_repair import (
    IQRRepair,
)


# ============================================================
# LLM-Based Repair
# ============================================================

from .llm.llm_repair import (
    LLMRepair,
)


class RepairFactory:
    """
    Factory responsible for creating the concrete repair engine.

    The repair method has already been determined by
    RepairDispatcher from the user's selected taxonomy.

    Supported routing:

        Placeholder Values
            -> Rule-Based
            -> PlaceholderValueRepair

        Duplicate Records
            -> Rule-Based
            -> DuplicateRecordRepair

        Statistical Anomalies
            -> Statistical
            -> IQRRepair

        Implausible Values
            -> LLM-Based
            -> LLMRepair

        Temporal Inconsistencies
            -> LLM-Based
            -> LLMRepair

        Unit Inconsistencies
            -> LLM-Based
            -> LLMRepair
            -> Unit Normalization strategy

        Semantic & Contextual Inconsistencies
            -> LLM-Based
            -> LLMRepair
    """

    # ========================================================
    # Main Factory
    # ========================================================

    @staticmethod
    def create(
        repair_method: RepairMethod,
        taxonomy=None,
    ):
        """
        Create the appropriate repair engine.

        Parameters
        ----------
        repair_method:
            RepairMethod selected deterministically by the
            RepairDispatcher.

        taxonomy:
            User-selected taxonomy. It is used to make sure
            the selected method is compatible with the
            requested taxonomy.

        Returns
        -------
        Repair engine instance
        """

        taxonomy_value = (
            RepairFactory._taxonomy_value(
                taxonomy
            )
        )

        # ====================================================
        # Rule-Based Repair
        # ====================================================

        if repair_method == RepairMethod.RULE_BASED:

            if taxonomy_value == (
                "Placeholder Values"
            ):

                return PlaceholderValueRepair()

            if taxonomy_value == (
                "Duplicate Records"
            ):

                return DuplicateRecordRepair()

            raise ValueError(
                "Unsupported Rule-Based taxonomy: "
                f"{taxonomy_value!r}"
            )

        # ====================================================
        # Statistical Repair
        # ====================================================

        if repair_method == RepairMethod.STATISTICAL:

            if taxonomy_value == (
                "Statistical Anomalies"
            ):

                return IQRRepair()

            raise ValueError(
                "Unsupported Statistical taxonomy: "
                f"{taxonomy_value!r}"
            )

        # ====================================================
        # LLM-Based Repair
        # ====================================================

        if repair_method == RepairMethod.LLM_BASED:

            supported_llm_taxonomies = {
                "Implausible Values",
                "Temporal Inconsistencies",
                "Unit Inconsistencies",
                "Semantic & Contextual Inconsistencies",
            }

            if taxonomy_value not in (
                supported_llm_taxonomies
            ):

                raise ValueError(
                    "Unsupported LLM-Based taxonomy: "
                    f"{taxonomy_value!r}"
                )

            return LLMRepair()

        # ====================================================
        # Unsupported Method
        # ====================================================

        raise ValueError(
            "Unsupported repair method: "
            f"{repair_method!r}"
        )

    # ========================================================
    # Taxonomy normalization
    # ========================================================

    @staticmethod
    def _taxonomy_value(
        taxonomy,
    ):
        """
        Safely extract the string value from a Taxonomy enum
        or a plain string.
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