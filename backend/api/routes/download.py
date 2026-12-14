import json
from dataclasses import asdict
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from backend.core.state import app_state


router = APIRouter()


# ============================================================================
# REPAIRED DATASET
# ============================================================================

@router.get("/repaired-dataset")
def download_repaired_dataset():
    """
    Download the final repaired dataset as a CSV file.

    The in-memory dataframe remains the authoritative source while the backend
    process is alive. A persistent CSV export is used as a fallback after a
    backend reload/restart, which prevents the Reports page from showing a
    ready repair while the download endpoint has lost its in-memory state.
    """

    dataset = getattr(app_state, "dataset", None)
    repair_operations = getattr(
        app_state,
        "repair_operations",
        [],
    ) or []

    # ------------------------------------------------------------
    # 1. Normal in-memory path
    # ------------------------------------------------------------
    if dataset is not None:
        if not repair_operations:
            raise HTTPException(
                status_code=400,
                detail="No completed repair operations available.",
            )

        repaired_df = getattr(
            dataset,
            "current_data",
            None,
        )

        if repaired_df is None:
            raise HTTPException(
                status_code=400,
                detail="Repaired dataframe is empty.",
            )

        if repaired_df.empty and getattr(dataset, "rows", 0) > 0:
            raise HTTPException(
                status_code=400,
                detail="Repaired dataframe is empty.",
            )

        repaired_df = repaired_df.copy(
            deep=True
        )

        filename = getattr(
            app_state,
            "repaired_dataset_filename",
            None,
        ) or "repaired_dataset.csv"

    # ------------------------------------------------------------
    # 2. Persistent fallback after backend reload/restart
    # ------------------------------------------------------------
    else:
        configured_path = getattr(
            app_state,
            "repaired_dataset_path",
            None,
        )

        persistent_path = (
            Path(configured_path)
            if configured_path
            else (
                Path(__file__).resolve().parents[2]
                / "outputs"
                / "repaired_datasets"
                / "repaired_dataset.csv"
            )
        )

        if not persistent_path.exists():
            raise HTTPException(
                status_code=400,
                detail="No dataset available.",
            )

        try:
            repaired_df = pd.read_csv(
                persistent_path
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=(
                    "The persisted repaired dataset could not be read: "
                    f"{exc}"
                ),
            ) from exc

        if repaired_df.empty:
            raise HTTPException(
                status_code=400,
                detail="Repaired dataframe is empty.",
            )

        filename = (
            getattr(
                app_state,
                "repaired_dataset_filename",
                None,
            )
            or persistent_path.name
        )

    csv_buffer = StringIO()

    repaired_df.to_csv(
        csv_buffer,
        index=False,
    )

    csv_buffer.seek(0)

    return StreamingResponse(
        csv_buffer,
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{filename}"'
            ),
        },
    )


# ============================================================================
# AUDIT LOG
# ============================================================================

@router.get("/audit-log")
def download_audit_log():
    """
    Download the complete audit log for all repair
    operations in the current session as JSON.
    """

    if not app_state.audit_log:
        raise HTTPException(
            status_code=400,
            detail="No audit log available.",
        )

    audit_data = []

    for entry in app_state.audit_log:

        if hasattr(
            entry,
            "__dataclass_fields__",
        ):
            audit_data.append(
                asdict(entry)
            )

        elif isinstance(
            entry,
            dict,
        ):
            audit_data.append(
                entry
            )

        else:
            audit_data.append(
                {
                    "audit_entry": str(entry)
                }
            )

    json_bytes = json.dumps(
        audit_data,
        indent=4,
        default=str,
    ).encode("utf-8")

    return StreamingResponse(
        BytesIO(json_bytes),
        media_type="application/json",
        headers={
            "Content-Disposition":
                'attachment; filename="audit_log.json"',
        },
    )


# ============================================================================
# REPAIR REPORT
# ============================================================================

@router.get("/repair-report")
def download_repair_report():
    """
    Download a consolidated machine-readable repair report
    containing all completed repair operations.
    """

    if app_state.dataset is None:
        raise HTTPException(
            status_code=400,
            detail="No dataset available.",
        )

    if not app_state.repair_operations:
        raise HTTPException(
            status_code=400,
            detail="No completed repair operations available.",
        )

    dataset = app_state.dataset

    # ------------------------------------------------------------------------
    # Repair Operations
    # ------------------------------------------------------------------------

    operations = []

    for operation in app_state.repair_operations:

        if hasattr(
            operation,
            "__dataclass_fields__",
        ):
            operation_data = asdict(operation)

        elif isinstance(
            operation,
            dict,
        ):
            operation_data = dict(operation)

        else:
            operation_data = {
                "operation": str(operation),
            }

        operations.append(
            operation_data
        )

    # ------------------------------------------------------------------------
    # Audit Information
    # ------------------------------------------------------------------------

    audit_data = []

    for entry in app_state.audit_log:

        if hasattr(
            entry,
            "__dataclass_fields__",
        ):
            audit_data.append(
                asdict(entry)
            )

        elif isinstance(
            entry,
            dict,
        ):
            audit_data.append(
                entry
            )

        else:
            audit_data.append(
                {
                    "audit_entry": str(entry),
                }
            )

    # ------------------------------------------------------------------------
    # Session Summary
    # ------------------------------------------------------------------------

    successful_operations = sum(
        1
        for operation in operations
        if str(
            operation.get(
                "status",
                "completed",
            )
        ).lower()
        in {
            "success",
            "successful",
            "completed",
            "approved",
        }
    )

    total_repaired_rows = sum(
        int(
            operation.get(
                "repaired_count",
                0,
            )
            or 0
        )
        for operation in operations
    )

    # ------------------------------------------------------------------------
    # Dataset Information
    # ------------------------------------------------------------------------

    dataset_data = {
        "rows": dataset.rows,
        "columns": dataset.columns,
        "column_names": dataset.column_names,
    }

    # ------------------------------------------------------------------------
    # Consolidated Report
    # ------------------------------------------------------------------------

    report = {
        "report_type":
            "Hybrid Explainable AI - EHR Data Quality Repair Report",

        "dataset":
            dataset_data,

        "session_summary":
            {
                "total_operations":
                    len(operations),

                "successful_operations":
                    successful_operations,

                "total_repaired_rows":
                    total_repaired_rows,
            },

        "repair_operations":
            operations,

        "audit":
            {
                "events_recorded":
                    len(audit_data),

                "events":
                    audit_data,
            },
    }

    # ------------------------------------------------------------------------
    # JSON Serialization
    # ------------------------------------------------------------------------

    json_bytes = json.dumps(
        report,
        indent=4,
        default=str,
    ).encode("utf-8")

    return StreamingResponse(
        BytesIO(json_bytes),
        media_type="application/json",
        headers={
            "Content-Disposition":
                'attachment; filename="repair_report.json"',
        },
    )