"""
Audit Logger

Stores complete repair decisions and execution history
for explainability and traceability.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from config import REPAIR_LOG_DIR

from modules.common.decision_trace import DecisionTrace


class AuditLogger:
    """Handles audit logging for repair operations."""

    def __init__(self):
        self.log_directory = Path(REPAIR_LOG_DIR)
        self.log_directory.mkdir(parents=True, exist_ok=True)

    def log(self, decision_trace: DecisionTrace) -> Dict[str, Any]:
        """Persist a decision trace without overwriting an existing audit log."""
        log_entry = decision_trace.summary()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        counter = 0

        while True:
            suffix = f"_{counter}" if counter else ""
            file_path = self.log_directory / (
                f"repair_audit_{timestamp}{suffix}.json"
            )
            try:
                with file_path.open("x", encoding="utf-8") as file:
                    json.dump(log_entry, file, indent=4, default=str)
                break
            except FileExistsError:
                # Never overwrite a previous audit entry; retry with a new name.
                counter += 1

        return log_entry

    @staticmethod
    def create_trace(
        column_name: str,
        clinical_entity,
        taxonomy,
        repair_method,
        execution_mode: str,
        confidence: float,
        reasoning: str,
        repair_applied: bool,
        repair_successful: bool,
    ) -> DecisionTrace:
        """Create a decision trace object."""
        return DecisionTrace(
            column_name=column_name,
            clinical_entity=clinical_entity,
            detected_taxonomy=taxonomy,
            recommended_method=repair_method,
            execution_mode=execution_mode,
            confidence=confidence,
            reasoning=reasoning,
            repair_applied=repair_applied,
            repair_successful=repair_successful,
        )
