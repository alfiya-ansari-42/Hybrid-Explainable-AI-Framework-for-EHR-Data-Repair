from copy import deepcopy

from backend.core.state import app_state
from backend.models.report import Report


class ReportService:
    """
    Service responsible for generating a unified report for
    all completed repair operations in the current repair session.

    Each column repair is represented as one report entry,
    while the returned response contains session-level totals.
    """

    @staticmethod
    def generate_report():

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

        dataset = app_state.dataset

        reports = []

        successful_operations = 0
        total_repaired_rows = 0

        # ---------------------------------
        # Generate Report Per Operation
        # ---------------------------------

        for operation in app_state.repair_operations:

            metadata = deepcopy(
                operation.get(
                    "metadata",
                    {}
                )
                or {}
            )

            # Keep the report aligned with the actual execution path.
            # The operation-level value always has priority over the
            # current application state because the state may have
            # changed after an earlier operation was completed.
            execution_mode = (
                operation.get("execution_mode")
                or metadata.get("execution_mode")
                or app_state.execution_mode
            )

            mode_aliases = {
                "human": "Human-in-the-Loop",
                "human-in-the-loop": "Human-in-the-Loop",
                "Human-in-the-Loop": "Human-in-the-Loop",
                "automatic": "Fully Automatic",
                "fully automatic": "Fully Automatic",
                "fully_automatic": "Fully Automatic",
                "Fully Automatic": "Fully Automatic",
                "direct": "Direct Automated Resolution",
                "direct automated resolution": "Direct Automated Resolution",
                "Direct Automated Resolution": "Direct Automated Resolution",
            }
            execution_mode = mode_aliases.get(
                str(execution_mode).strip(),
                execution_mode,
            ) if execution_mode is not None else None

            # These fields are intentionally stored inside metadata rather
            # than added to the Report dataclass, so the current report
            # model/API remains backward compatible.
            metadata["execution_mode"] = execution_mode

            if execution_mode == "Human-in-the-Loop":
                metadata.setdefault("human_in_loop", True)
                metadata.setdefault("automatic_execution", False)
                metadata.setdefault("approval_required", True)
            elif execution_mode == "Fully Automatic":
                metadata.setdefault("human_in_loop", False)
                metadata.setdefault("automatic_execution", True)
                metadata.setdefault("approval_required", False)
            elif execution_mode == "Direct Automated Resolution":
                metadata.setdefault("human_in_loop", False)
                metadata.setdefault("automatic_execution", True)
                metadata.setdefault("approval_required", False)

            # ---------------------------------
            # Operation Statistics
            # ---------------------------------

            total_rows = int(
                operation.get(
                    "total_rows",
                    metadata.get(
                        "total_rows",
                        dataset.rows,
                    ),
                )
                or 0
            )

            repaired_count = int(
                operation.get(
                    "repaired_count",
                    metadata.get(
                        "repaired_count",
                        0,
                    ),
                )
                or 0
            )

            affected_rows_count = int(
                operation.get(
                    "affected_rows_count",
                    metadata.get(
                        "affected_rows_count",
                        repaired_count,
                    ),
                )
                or 0
            )

            affected_rate = float(
                operation.get(
                    "affected_rate",
                    metadata.get(
                        "affected_rate",
                        (
                            (
                                affected_rows_count
                                / total_rows
                            )
                            * 100
                            if total_rows > 0
                            else 0.0
                        ),
                    ),
                )
                or 0.0
            )

            execution_time = operation.get(
                "execution_time_seconds",
                metadata.get(
                    "execution_time_seconds",
                    0.0,
                ),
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

            # ---------------------------------
            # Operation Status
            # ---------------------------------

            success = bool(
                operation.get(
                    "success",
                    False,
                )
            )

            if success:
                successful_operations += 1

            total_repaired_rows += repaired_count

            repair_status = (
                "Success"
                if success
                else "Failed"
            )

            # ---------------------------------
            # Operation Identification
            # ---------------------------------

            operation_id = (
                operation.get(
                    "operation_id"
                )
                or metadata.get(
                    "operation_id"
                )
            )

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
            )

            taxonomy = (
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

            repair_method = (
                operation.get(
                    "repair_method"
                )
                or metadata.get(
                    "repair_method"
                )
            )

            clinical_entity = (
                operation.get(
                    "clinical_entity"
                )
                or metadata.get(
                    "clinical_entity"
                )
            )

            # ---------------------------------
            # Confidence
            # ---------------------------------

            confidence = operation.get(
                "confidence",
                metadata.get(
                    "confidence",
                    0.0,
                ),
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
                2,
            )

            # ---------------------------------
            # Before / After Values
            # ---------------------------------

            before_value = operation.get(
                "before_value",
                metadata.get(
                    "before_value"
                ),
            )

            after_value = operation.get(
                "after_value",
                metadata.get(
                    "after_value"
                ),
            )

            # ---------------------------------
            # Final Execution / Human Decision Metadata
            # ---------------------------------

            human_decision = (
                operation.get("human_decision")
                or metadata.get("human_decision")
            )

            if human_decision is not None:
                metadata["human_decision"] = human_decision

            user_modified_value = (
                operation.get("user_modified_value")
                if "user_modified_value" in operation
                else metadata.get("user_modified_value")
            )

            if user_modified_value is not None:
                metadata["user_modified_value"] = user_modified_value

            # A rejected HITL proposal is a completed human decision, but
            # it must not be counted as a successful repair operation.
            # Keep the existing success flag authoritative for all other
            # cases.
            if (
                str(human_decision).strip().lower()
                in {"rejected", "reject"}
            ):
                repair_status = "Rejected"

            # ---------------------------------
            # Build Report
            # ---------------------------------

            reports.append(
                Report(
                    dataset_name=getattr(
                        dataset,
                        "name",
                        "Uploaded Dataset",
                    ),

                    total_rows=total_rows,

                    total_columns=dataset.columns,

                    selected_column=selected_column,

                    clinical_entity=clinical_entity,

                    taxonomy=taxonomy,

                    repair_method=repair_method,

                    execution_mode=execution_mode,

                    confidence=confidence,

                    repaired_count=repaired_count,

                    repair_status=repair_status,

                    reasoning=operation.get(
                        "reasoning",
                        metadata.get(
                            "reasoning"
                        ),
                    ),

                    recommendation=operation.get(
                        "recommendation",
                        metadata.get(
                            "recommendation"
                        ),
                    ),

                    metadata=metadata,

                    operation_id=operation_id,

                    affected_rows_count=(
                        affected_rows_count
                    ),

                    affected_rate=round(
                        affected_rate,
                        2,
                    ),

                    execution_time_seconds=(
                        execution_time
                    ),

                    timestamp=operation.get(
                        "timestamp",
                        metadata.get(
                            "timestamp"
                        ),
                    ),

                    before_value=before_value,

                    after_value=after_value,
                )
            )

        # ---------------------------------
        # Session-Level Summary
        # ---------------------------------

        return {
            "total_operations": len(
                reports
            ),

            "successful_operations": (
                successful_operations
            ),

            "total_repaired_rows": (
                total_repaired_rows
            ),

            "reports": reports,
        }