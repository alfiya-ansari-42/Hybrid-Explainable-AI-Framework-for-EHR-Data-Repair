
from fastapi import HTTPException

from backend.core.state import app_state


class ExecutionService:
    """
    Service responsible for setting the execution mode for the
    currently selected repair operation.

    Supported modes:
        - Human-in-the-Loop
        - Fully Automatic
        - Direct Automated Resolution

    Actual repair execution remains the responsibility of the
    downstream repair workflow.
    """

    HUMAN_MODE = "Human-in-the-Loop"
    AUTOMATIC_MODE = "Fully Automatic"
    DIRECT_MODE = "Direct Automated Resolution"

    VALID_MODES = {
        HUMAN_MODE,
        AUTOMATIC_MODE,
        DIRECT_MODE,
    }

    # DAR is supported only for these two taxonomies.
    DAR_TAXONOMIES = {
        "Placeholder Values",
        "Duplicate Records",
    }

    # -----------------------------------------------------
    # MODE NORMALIZATION
    # -----------------------------------------------------

    @staticmethod
    def _normalize_mode(mode: str) -> str:
        """Normalize frontend/backend execution-mode aliases."""

        if mode is None:
            raise HTTPException(
                status_code=400,
                detail="Execution mode is required.",
            )

        mode = str(mode).strip()

        mode_aliases = {
            # Human-in-the-Loop
            "human": ExecutionService.HUMAN_MODE,
            "Human": ExecutionService.HUMAN_MODE,
            "human-in-the-loop": ExecutionService.HUMAN_MODE,
            "Human-in-the-Loop": ExecutionService.HUMAN_MODE,

            # Fully Automatic
            "automatic": ExecutionService.AUTOMATIC_MODE,
            "Automatic": ExecutionService.AUTOMATIC_MODE,
            "fully automatic": ExecutionService.AUTOMATIC_MODE,
            "Fully Automatic": ExecutionService.AUTOMATIC_MODE,
            "fully_automated": ExecutionService.AUTOMATIC_MODE,
            "Fully Automated": ExecutionService.AUTOMATIC_MODE,
            "fully-automatic": ExecutionService.AUTOMATIC_MODE,

            # Direct Automated Resolution
            "direct": ExecutionService.DIRECT_MODE,
            "Direct": ExecutionService.DIRECT_MODE,
            "direct automated resolution": ExecutionService.DIRECT_MODE,
            "Direct Automated Resolution": ExecutionService.DIRECT_MODE,
            "direct_automated_resolution": ExecutionService.DIRECT_MODE,
            "Direct_Automated_Resolution": ExecutionService.DIRECT_MODE,
            "DAR": ExecutionService.DIRECT_MODE,
            "dar": ExecutionService.DIRECT_MODE,
        }

        normalized_mode = mode_aliases.get(mode)

        if normalized_mode is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Invalid execution mode. Choose "
                    "'Human-in-the-Loop', 'Fully Automatic', "
                    "or 'Direct Automated Resolution'."
                ),
            )

        return normalized_mode

    # -----------------------------------------------------
    # TAXONOMY NORMALIZATION
    # -----------------------------------------------------

    @staticmethod
    def _normalize_taxonomy(taxonomy):
        """Convert an enum-like taxonomy into its string value."""

        if taxonomy is None:
            return None

        value = getattr(taxonomy, "value", taxonomy)

        if value is None:
            return None

        return str(value).strip()

    # -----------------------------------------------------
    # DAR TAXONOMY VALIDATION
    # -----------------------------------------------------

    @staticmethod
    def _validate_direct_mode_taxonomy():
        """
        Permit DAR only for Placeholder Values and Duplicate Records.
        """

        taxonomy = ExecutionService._normalize_taxonomy(
            getattr(app_state, "selected_taxonomy", None)
        )

        if taxonomy not in ExecutionService.DAR_TAXONOMIES:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Direct Automated Resolution is available only "
                    "for Placeholder Values and Duplicate Records."
                ),
            )

        return taxonomy

    # -----------------------------------------------------
    # SET EXECUTION MODE
    # -----------------------------------------------------

    @staticmethod
    def set_execution_mode(mode: str):
        """
        Set the execution mode for the currently selected operation.

        Placeholder Values and Duplicate Records:
            DAR is mandatory.

        Remaining five taxonomies:
            Human-in-the-Loop and Fully Automatic are available.
            DAR is prohibited.

        This method sets the mode but does not execute the repair.
        """

        # ---------------------------------------------
        # Dataset validation
        # ---------------------------------------------

        if getattr(app_state, "dataset", None) is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload a dataset first.",
            )

        # ---------------------------------------------
        # Column validation
        # ---------------------------------------------

        if not getattr(app_state, "selected_column", None):
            raise HTTPException(
                status_code=400,
                detail="Please select a column first.",
            )

        # ---------------------------------------------
        # Taxonomy validation
        # ---------------------------------------------

        if not getattr(app_state, "selected_taxonomy", None):
            raise HTTPException(
                status_code=400,
                detail="Please select an error taxonomy first.",
            )

        # ---------------------------------------------
        # Normalize execution mode and taxonomy
        # ---------------------------------------------

        normalized_mode = ExecutionService._normalize_mode(mode)

        taxonomy = ExecutionService._normalize_taxonomy(
            getattr(app_state, "selected_taxonomy", None)
        )

        # ---------------------------------------------
        # Taxonomy-specific execution-mode validation
        # ---------------------------------------------

        if taxonomy in ExecutionService.DAR_TAXONOMIES:
            if normalized_mode != ExecutionService.DIRECT_MODE:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{taxonomy} must use Direct Automated Resolution. "
                        "Human-in-the-Loop and Fully Automatic modes are "
                        "disabled for this taxonomy."
                    ),
                )

        # Reject DAR for the remaining five taxonomies.
        if normalized_mode == ExecutionService.DIRECT_MODE:
            taxonomy = (
                ExecutionService._validate_direct_mode_taxonomy()
            )

        # ---------------------------------------------
        # Store execution mode
        # ---------------------------------------------

        app_state.execution_mode = normalized_mode

        # Preserve the execution mode on the dataset object when possible.
        dataset = getattr(app_state, "dataset", None)

        if dataset is not None:
            try:
                dataset.execution_mode = normalized_mode
            except (AttributeError, TypeError):
                # Application state remains the authoritative source.
                pass

        # ---------------------------------------------
        # Build response
        # ---------------------------------------------

        response = {
            "success": True,
            "selected_column": app_state.selected_column,
            "selected_taxonomy": taxonomy,
            "execution_mode": app_state.execution_mode,
            "message": (
                f"Execution mode set to "
                f"'{app_state.execution_mode}'."
            ),
        }

        # ---------------------------------------------
        # Direct Automated Resolution metadata
        # ---------------------------------------------

        if normalized_mode == ExecutionService.DIRECT_MODE:
            response["direct_resolution"] = True
            response["next_step"] = "direct_resolution"

            if taxonomy == "Placeholder Values":
                response["direct_resolution_type"] = "placeholder_values"

            elif taxonomy == "Duplicate Records":
                response["direct_resolution_type"] = "duplicate_records"

        else:
            response["direct_resolution"] = False
            response["next_step"] = "hybrid_repair"

            if normalized_mode == ExecutionService.HUMAN_MODE:
                response["requires_human_review"] = True
                response["automatic_execution"] = False

            elif normalized_mode == ExecutionService.AUTOMATIC_MODE:
                response["requires_human_review"] = False
                response["automatic_execution"] = True

        return response
