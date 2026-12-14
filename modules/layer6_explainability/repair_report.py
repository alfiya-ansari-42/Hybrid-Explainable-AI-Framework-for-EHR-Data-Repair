"""
Repair Report

Generates human-readable reports summarizing
repair decisions, methods, and outcomes.
Each generated report is preserved as a separate timestamped JSON file.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

from config import REPORT_DIR

from modules.common.repair_result import RepairResult


class RepairReport:
    """Creates repair summary reports."""

    def __init__(self):
        self.report_directory = Path(REPORT_DIR)
        self.report_directory.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        repair_result: RepairResult,
    ) -> Dict[str, Any]:
        """Generate, save, and return a repair report."""
        report = {
            "repair_status": (
                "Successful" if repair_result.success else "Failed"
            ),
            "repair_method": (
                repair_result.repair_method.value
                if repair_result.repair_method
                else None
            ),
            "confidence": repair_result.confidence,
            "records_modified": repair_result.repaired_count,
            "reasoning": repair_result.reasoning,
            "recommendation": repair_result.recommendation,
            "message": repair_result.message,
            "metadata": repair_result.metadata,
        }

        self._save_report(report)
        return report

    def _save_report(self, report: Dict[str, Any]) -> Path:
        """Save a report to a unique timestamped JSON file.

        Exclusive file creation (mode ``x``) prevents an existing report from
        being overwritten, including when two calls generate the same timestamp.
        Returns the path used, which is useful for logging and testing.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        counter = 0

        while True:
            suffix = f"_{counter}" if counter else ""
            file_path = self.report_directory / (
                f"repair_report_{timestamp}{suffix}.json"
            )
            try:
                with file_path.open("x", encoding="utf-8") as file:
                    json.dump(report, file, indent=4, default=str)
                return file_path
            except FileExistsError:
                # Preserve the existing report and try a distinct filename.
                counter += 1

    @staticmethod
    def combine_reports(
        reports: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Combine multiple repair reports into a summary."""
        return {
            "total_repairs": len(reports),
            "successful_repairs": sum(
                1
                for report in reports
                if report.get("repair_status") == "Successful"
            ),
            "reports": reports,
        }
