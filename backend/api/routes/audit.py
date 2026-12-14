from fastapi import APIRouter

from backend.core.state import app_state


router = APIRouter()


@router.get("/")
def get_audit_log():
    """
    Return the complete audit trail for the current
    sequential repair session.

    Every repair operation is represented independently,
    while all operations remain part of the same session.
    """

    audit = []

    for entry in app_state.audit_log:

        metadata = entry.metadata or {}

        # ---------------------------------
        # Operation Identification
        # ---------------------------------

        operation_id = (
            entry.operation_id
            or metadata.get("operation_id")
        )

        # ---------------------------------
        # Dataset / Row Statistics
        # ---------------------------------

        total_rows = (
            entry.total_rows
            if entry.total_rows is not None
            else metadata.get(
                "total_rows",
                0,
            )
        )

        affected_rows_count = (
            entry.affected_rows_count
            if entry.affected_rows_count is not None
            else metadata.get(
                "affected_rows_count",
                entry.repaired_count,
            )
        )

        affected_rate = (
            entry.affected_rate
            if entry.affected_rate is not None
            else metadata.get(
                "affected_rate",
                0.0,
            )
        )

        # ---------------------------------
        # Execution Information
        # ---------------------------------

        execution_time_seconds = (
            entry.execution_time_seconds
            if entry.execution_time_seconds is not None
            else metadata.get(
                "execution_time_seconds"
            )
        )

        # ---------------------------------
        # Before / After Values
        # ---------------------------------

        before_value = (
            entry.before_value
            if entry.before_value is not None
            else metadata.get(
                "before_value"
            )
        )

        after_value = (
            entry.after_value
            if entry.after_value is not None
            else metadata.get(
                "after_value"
            )
        )

        # ---------------------------------
        # Execution Mode Context
        # ---------------------------------
        #
        # Prefer the execution mode stored on the individual
        # audit entry. Fall back to metadata for entries created
        # by older/current code paths that may not populate the
        # dedicated field.
        #
        # Do NOT use the current global app_state execution mode
        # here: the audit trail represents historical operations,
        # and each operation must retain its own mode.

        execution_mode = (
            entry.execution_mode
            or metadata.get("execution_mode")
        )

        human_in_loop = metadata.get(
            "human_in_loop",
            execution_mode == "Human-in-the-Loop",
        )

        automatic_execution = metadata.get(
            "automatic_execution",
            execution_mode == "Fully Automatic",
        )

        approval_required = metadata.get(
            "approval_required",
            execution_mode == "Human-in-the-Loop",
        )

        human_decision = metadata.get(
            "human_decision"
        )

        user_modified_value = metadata.get(
            "user_modified_value"
        )

        # ---------------------------------
        # Audit Entry
        # ---------------------------------

        audit.append(
            {
                "timestamp": entry.timestamp,

                "operation_id": operation_id,

                "column": entry.column,

                "clinical_entity": (
                    entry.clinical_entity
                    or metadata.get(
                        "clinical_entity"
                    )
                ),

                "taxonomy": entry.taxonomy,

                "repair_method": entry.repair_method,

                "execution_mode": execution_mode,

                "human_in_loop": human_in_loop,

                "automatic_execution": automatic_execution,

                "approval_required": approval_required,

                "human_decision": human_decision,

                "user_modified_value": user_modified_value,

                "confidence": entry.confidence,

                "repaired_count": entry.repaired_count,

                "total_rows": total_rows,

                "affected_rows_count": (
                    affected_rows_count
                ),

                "affected_rate": affected_rate,

                "execution_time_seconds": (
                    execution_time_seconds
                ),

                "before_value": before_value,

                "after_value": after_value,

                "status": entry.status,

                "reasoning": entry.reasoning,

                "recommendation": entry.recommendation,

                "metadata": metadata,
            }
        )

    # ---------------------------------
    # Session-Level Summary
    # ---------------------------------

    return {
        "total_entries": len(audit),

        "total_repair_operations": len(
            app_state.repair_operations
        ),

        "audit": audit,
    }