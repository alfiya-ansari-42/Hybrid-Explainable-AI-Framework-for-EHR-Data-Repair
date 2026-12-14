
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from modules.common.ehr_dataset import EHRDataset


@dataclass
class ApplicationState:
    """
    Shared application state.

    This is the single source of truth for the current workflow.

    Dataset-wide diagnosis is stored separately from the existing
    manually selected column/taxonomy assessment context.

    In the existing assessment workflow, the user selects:
        1. Primary column
        2. Error taxonomy
        3. Related columns when required
        4. Unit column / combined value-unit mode for
           Unit Inconsistencies

    These selections are stored here so that the assessment
    and repair layers use the same workflow context.
    """

    dataset: Optional[EHRDataset] = None

    # ==========================================================
    # NEW: DATASET-WIDE AI DIAGNOSIS STATE
    # ==========================================================

    # Column-wise AI diagnosis generated after profiling.
    # None means no diagnosis exists for the current dataset.
    # The diagnosis service defines and validates its structure.
    dataset_diagnosis: Optional[Dict[str, Any]] = None

    # User-approved recommendations awaiting assessment.
    # Each item identifies the column, taxonomy, and relevant
    # configuration for the existing assessment workflow.
    diagnosis_selections: List[Dict[str, Any]] = field(
        default_factory=list
    )

    def clear_diagnosis(self) -> None:
        """
        Invalidate diagnosis results and user selections.

        Call this whenever the dataset changes and the existing
        diagnosis is no longer valid.
        """
        self.dataset_diagnosis = None
        self.diagnosis_selections.clear()

    # ==========================================================
    # EXISTING: MANUAL COLUMN AND TAXONOMY SELECTION
    # ==========================================================

    # Primary column selected by the user.
    selected_column: Optional[str] = None

    # One of the seven supported taxonomies.
    selected_taxonomy: Optional[str] = None

    # Additional columns explicitly selected by the user
    # for taxonomy-specific comparisons.
    #
    # Examples:
    #   Duplicate Records:
    #       ["hadm_id", "itemid", "charttime"]
    #
    #   Temporal Inconsistencies:
    #       ["admittime", "dischtime"]
    #
    #   Other taxonomies:
    #       usually empty.
    related_columns: List[str] = field(
        default_factory=list
    )

    # Explicit unit column selected by the user for
    # Unit Inconsistencies.
    #
    # Example:
    #   selected_column = "valuenum"
    #   unit_column = "valueuom"
    #
    # None when units are embedded in the primary column
    # or when the selected taxonomy does not require units.
    unit_column: Optional[str] = None

    # True when the primary column contains both the
    # numerical value and its unit.
    #
    # Example:
    #   "120 mg/dL"
    #   "5 mmol/L"
    combined_value_unit: bool = False

    # Optional grouping identifier selected for Unit
    # Inconsistency analysis.
    # This is context only: rows sharing an identifier
    # are not assumed to have equal measurements.
    grouping_column: Optional[str] = None

    # ==========================================================
    # EXISTING: ASSESSMENT AND REPAIR STATE
    # ==========================================================

    assessment: Optional[Dict[str, Any]] = None

    repair_result: Optional[Dict[str, Any]] = None

    # Proposals are specific to the active column/taxonomy context.
    # They must never survive a context change or a full state reset.
    medical_llm_pending_proposal: Optional[Dict[str, Any]] = None
    statistical_pending_proposal: Optional[Dict[str, Any]] = None

    def clear_pending_proposals(self) -> None:
        """
        Invalidate uncommitted proposals without
        touching committed repairs.
        """
        self.medical_llm_pending_proposal = None
        self.statistical_pending_proposal = None

    # All completed repair operations in the current
    # sequential repair session.
    repair_operations: List[Dict[str, Any]] = field(
        default_factory=list
    )

    # Backward-compatible repair history alias.
    repair_history: List[Dict[str, Any]] = field(
        default_factory=list
    )

    audit_log: List[Dict[str, Any]] = field(
        default_factory=list
    )

    reports: Dict[str, Any] = field(
        default_factory=dict
    )

    execution_mode: Optional[str] = None

    # Persistent export of the latest successfully repaired dataset.
    # This survives a backend process restart so the Reports download
    # action does not depend exclusively on in-memory app_state.dataset.
    repaired_dataset_path: Optional[str] = None
    repaired_dataset_filename: Optional[str] = None

    # ==========================================================
    # RESET APPLICATION STATE
    # ==========================================================

    def reset(self) -> None:
        """
        Reset the application state.

        All user selections from the current assessment workflow
        are cleared, including taxonomy-specific configuration
        and dataset-wide diagnosis results.
        """

        self.dataset = None

        # NEW: Clear dataset diagnosis and approvals.
        self.clear_diagnosis()

        # Primary selection
        self.selected_column = None

        # Taxonomy selection
        self.selected_taxonomy = None

        # Taxonomy-specific selections
        self.related_columns.clear()
        self.unit_column = None
        self.combined_value_unit = False
        self.grouping_column = None

        # Assessment / repair state
        self.assessment = None
        self.repair_result = None
        self.clear_pending_proposals()

        # Session history
        self.repair_operations.clear()
        self.repair_history.clear()

        # Logs / reports
        self.audit_log.clear()
        self.reports.clear()

        self.execution_mode = None

        # Clear the in-memory reference to the previous export.
        # The physical export is intentionally retained so a
        # backend reload/restart can still serve the latest
        # completed repair to the Reports page.
        self.repaired_dataset_path = None
        self.repaired_dataset_filename = None


# Global shared state
app_state = ApplicationState()
