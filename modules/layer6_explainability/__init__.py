"""
Layer 6: Explainability

Provides transparency for the repair process through
audit logging and repair reporting.
"""

from .audit_logger import AuditLogger
from .repair_report import RepairReport

__all__ = [
    "AuditLogger",
    "RepairReport",
]