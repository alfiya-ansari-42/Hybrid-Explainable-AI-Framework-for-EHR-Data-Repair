from dataclasses import asdict

from fastapi import APIRouter, HTTPException

from backend.core.state import app_state
from backend.services.report_service import ReportService


router = APIRouter()


@router.get("/")
def get_report():
    """Return repair operations and complete dataset/session totals."""
    try:
        result = ReportService.generate_report()

        if isinstance(result, dict) and "reports" in result:
            reports = [asdict(report) for report in result["reports"]]
            dataset = app_state.dataset

            total_rows = int(dataset.rows) if dataset is not None else None
            total_columns = int(dataset.columns) if dataset is not None else None
            dataset_name = (
                getattr(dataset, "name", None)
                or (reports[0].get("dataset_name") if reports else None)
                or "Uploaded Dataset"
            )

            successful_operations = int(result.get("successful_operations", 0) or 0)
            total_operations = int(result.get("total_operations", len(reports)) or 0)
            total_repaired_rows = int(result.get("total_repaired_rows", 0) or 0)
            columns_processed = len({
                report.get("selected_column")
                for report in reports
                if report.get("selected_column")
            })

            summary = {
                "total_operations": total_operations,
                "successful_operations": successful_operations,
                "repaired_rows": total_repaired_rows,
                "columns_processed": columns_processed,
            }

            # Keep legacy response keys while supplying the shape expected by
            # the Reports page, so summary values are not shown as blanks.
            return {
                "dataset_name": dataset_name,
                "total_rows": total_rows,
                "total_columns": total_columns,
                "total_operations": total_operations,
                "successful_operations": successful_operations,
                "total_repaired_rows": total_repaired_rows,
                "summary": summary,
                "operations": reports,
                "repair_operations": reports,
                "reports": reports,
            }

        report = asdict(result)
        dataset = app_state.dataset
        report.setdefault("total_rows", int(dataset.rows) if dataset is not None else None)
        report.setdefault("total_columns", int(dataset.columns) if dataset is not None else None)
        report.setdefault("operations", [report])
        report.setdefault("repair_operations", [report])
        report.setdefault("reports", [report])
        return report

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
