from backend.core.state import app_state
from backend.models.explainability import Explainability


class ExplainabilityService:
    """
    Service responsible for generating explainability information
    for every completed repair operation in the current session.

    Each column repair is represented independently while all
    explanations are returned as one unified repair-session result.
    """

    @staticmethod
    def _first_value(operation, metadata, *keys, default=None):
        """Return the first non-empty value from operation/metadata."""
        for key in keys:
            value = operation.get(key)
            if value is not None and value != "":
                return value
            value = metadata.get(key)
            if value is not None and value != "":
                return value
        return default

    @staticmethod
    def _normalize_execution_mode(value):
        """Normalize execution-mode aliases for a consistent explanation."""
        if value is None:
            return None
        value = str(value).strip()
        aliases = {
            "human": "Human-in-the-Loop",
            "Human": "Human-in-the-Loop",
            "human-in-the-loop": "Human-in-the-Loop",
            "Human-in-the-Loop": "Human-in-the-Loop",
            "automatic": "Fully Automatic",
            "Automatic": "Fully Automatic",
            "fully automatic": "Fully Automatic",
            "Fully Automatic": "Fully Automatic",
            "fully_automatic": "Fully Automatic",
            "fully-automatic": "Fully Automatic",
            "Fully Automated": "Fully Automatic",
            "direct": "Direct Automated Resolution",
            "Direct": "Direct Automated Resolution",
            "direct automated resolution": "Direct Automated Resolution",
            "Direct Automated Resolution": "Direct Automated Resolution",
            "direct_automated_resolution": "Direct Automated Resolution",
            "DAR": "Direct Automated Resolution",
            "dar": "Direct Automated Resolution",
        }
        return aliases.get(value, value)

    @staticmethod
    def _row_count(dataset):
        """Get row count without assuming a specific dataset container."""
        if dataset is None:
            return 0
        rows = getattr(dataset, "rows", None)
        if rows is not None:
            try:
                return int(rows)
            except (TypeError, ValueError):
                pass
        try:
            return int(len(dataset))
        except (TypeError, ValueError):
            pass
        try:
            return int(len(dataset.index))
        except (AttributeError, TypeError, ValueError):
            return 0

    @staticmethod
    def _build_execution_metadata(operation, metadata, execution_mode):
        """Preserve metadata and explicitly record the execution context."""
        result = dict(metadata)
        result["execution_mode"] = execution_mode

        human_mode = execution_mode == "Human-in-the-Loop"
        automatic_mode = execution_mode == "Fully Automatic"

        result["human_in_loop"] = bool(
            operation.get("human_in_loop", result.get("human_in_loop", human_mode))
        )
        result["automatic_execution"] = bool(
            operation.get(
                "automatic_execution",
                result.get("automatic_execution", automatic_mode),
            )
        )

        human_decision = ExplainabilityService._first_value(
            operation, result,
            "human_decision", "user_decision", "decision", "review_decision"
        )
        if human_decision is not None:
            result["human_decision"] = str(human_decision)

        modified_value = ExplainabilityService._first_value(
            operation, result,
            "user_modified_value", "modified_value", "final_replacement_value"
        )
        if modified_value is not None:
            result["user_modified_value"] = modified_value

        approval_required = ExplainabilityService._first_value(
            operation, result, "approval_required"
        )
        if approval_required is None:
            approval_required = human_mode
        result["approval_required"] = bool(approval_required)
        return result

    @staticmethod
    def generate_explanation():

        # ---------------------------------
        # Dataset Validation
        # ---------------------------------

        if app_state.dataset is None:
            raise ValueError(
                "No dataset uploaded."
            )

        # ---------------------------------
        # Repair History Validation
        # ---------------------------------

        if not app_state.repair_operations:
            raise ValueError(
                "No repair operations have been executed."
            )

        explanations = []

        # ---------------------------------
        # Generate Explanation Per Operation
        # ---------------------------------

        for operation in app_state.repair_operations:

            metadata = (
                operation.get(
                    "metadata",
                    {}
                )
                or {}
            )

            # ---------------------------------
            # Basic Operation Information
            # ---------------------------------

            selected_column = (
                operation.get(
                    "selected_column"
                )
                or operation.get(
                    "column"
                )
                or metadata.get(
                    "selected_column"
                )
                or metadata.get(
                    "column"
                )
                or app_state.selected_column
            )

            clinical_entity = (
                operation.get(
                    "clinical_entity"
                )
                or metadata.get(
                    "clinical_entity"
                )
            )

            detected_taxonomy = (
                operation.get(
                    "detected_taxonomy"
                )
                or operation.get(
                    "taxonomy"
                )
                or metadata.get(
                    "detected_taxonomy"
                )
                or metadata.get(
                    "taxonomy"
                )
            )

            recommended_method = (
                operation.get(
                    "repair_method"
                )
                or operation.get(
                    "recommended_method"
                )
                or metadata.get(
                    "repair_method"
                )
                or metadata.get(
                    "recommended_method"
                )
            )

            execution_mode = ExplainabilityService._normalize_execution_mode(
                ExplainabilityService._first_value(
                    operation,
                    metadata,
                    "execution_mode",
                    default=app_state.execution_mode,
                )
            )

            explanation_metadata = ExplainabilityService._build_execution_metadata(
                operation,
                metadata,
                execution_mode,
            )

            # ---------------------------------
            # Confidence
            # ---------------------------------

            confidence = operation.get(
                "confidence",
                metadata.get(
                    "confidence",
                    0.0
                )
            )

            try:
                confidence = float(
                    confidence or 0.0
                )
            except (
                TypeError,
                ValueError,
            ):
                confidence = 0.0

            if 0 <= confidence <= 1:
                confidence *= 100

            confidence = round(
                confidence,
                2
            )

            # ---------------------------------
            # Repair Status
            # ---------------------------------

            success = operation.get(
                "success"
            )

            if success is None:

                status = operation.get(
                    "status"
                )

                if status:
                    repair_status = str(
                        status
                    )
                else:
                    repair_status = "Unknown"

            else:

                repair_status = (
                    "Success"
                    if success
                    else "Failed"
                )

            # ---------------------------------
            # Extended Operation Metadata
            # ---------------------------------

            operation_id = (
                operation.get(
                    "operation_id"
                )
                or metadata.get(
                    "operation_id"
                )
            )

            repaired_count = int(
                operation.get(
                    "repaired_count",
                    metadata.get(
                        "repaired_count",
                        0
                    )
                )
                or 0
            )

            total_rows = int(
                operation.get(
                    "total_rows",
                    metadata.get(
                        "total_rows",
                        ExplainabilityService._row_count(
                            app_state.dataset
                        )
                    )
                )
                or 0
            )

            affected_rows_count = int(
                operation.get(
                    "affected_rows_count",
                    metadata.get(
                        "affected_rows_count",
                        repaired_count
                    )
                )
                or 0
            )

            affected_rate = operation.get(
                "affected_rate",
                metadata.get(
                    "affected_rate"
                )
            )

            if affected_rate is None:

                affected_rate = (
                    (
                        affected_rows_count
                        / total_rows
                    )
                    * 100
                    if total_rows > 0
                    else 0.0
                )

            try:
                affected_rate = float(
                    affected_rate
                )
            except (
                TypeError,
                ValueError,
            ):
                affected_rate = 0.0

            affected_rate = round(
                affected_rate,
                2
            )

            execution_time = operation.get(
                "execution_time_seconds",
                metadata.get(
                    "execution_time_seconds",
                    0.0
                )
            )

            try:
                execution_time = float(
                    execution_time or 0.0
                )
            except (
                TypeError,
                ValueError,
            ):
                execution_time = 0.0

            before_value = operation.get(
                "before_value",
                metadata.get(
                    "before_value"
                )
            )

            after_value = operation.get(
                "after_value",
                metadata.get(
                    "after_value"
                )
            )

            timestamp = operation.get(
                "timestamp",
                metadata.get(
                    "timestamp"
                )
            )

            reasoning = (
                operation.get(
                    "reasoning"
                )
                or metadata.get(
                    "reasoning"
                )
            )

            recommendation = (
                operation.get(
                    "recommendation"
                )
                or metadata.get(
                    "recommendation"
                )
            )

            # ---------------------------------
            # Build Explainability Object
            # ---------------------------------

            explanation = Explainability(

                selected_column=(
                    selected_column
                ),

                clinical_entity=(
                    clinical_entity
                ),

                detected_taxonomy=(
                    detected_taxonomy
                ),

                recommended_method=(
                    recommended_method
                ),

                confidence=(
                    confidence
                ),

                execution_mode=(
                    execution_mode
                ),

                repair_status=(
                    repair_status
                ),

                reasoning=(
                    reasoning
                ),

                recommendation=(
                    recommendation
                ),

                metadata=explanation_metadata,

                operation_id=(
                    operation_id
                ),

                repaired_count=(
                    repaired_count
                ),

                total_rows=(
                    total_rows
                ),

                affected_rows_count=(
                    affected_rows_count
                ),

                affected_rate=(
                    affected_rate
                ),

                before_value=(
                    before_value
                ),

                after_value=(
                    after_value
                ),

                execution_time_seconds=(
                    execution_time
                ),

                timestamp=(
                    timestamp
                ),
            )

            explanations.append(
                explanation
            )

        # ---------------------------------
        # Return Unified Explainability
        # ---------------------------------

        return {
            "total_operations": len(
                explanations
            ),

            "explanations": explanations,
        }