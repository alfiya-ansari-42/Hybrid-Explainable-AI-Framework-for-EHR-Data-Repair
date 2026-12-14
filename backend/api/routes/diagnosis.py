
"""
Dataset Diagnosis API Routes

Endpoints:
    POST   /api/diagnosis/
        Run dataset-wide AI diagnosis.

    GET    /api/diagnosis/
        Retrieve the stored diagnosis.

    DELETE /api/diagnosis/
        Clear the stored diagnosis.

The routes delegate all processing to DiagnosisService.
"""

from fastapi import APIRouter

from backend.services.diagnosis_service import (
    DiagnosisService,
)


router = APIRouter()


# ==========================================================
# RUN DATASET DIAGNOSIS
# ==========================================================

@router.post("/")
def run_dataset_diagnosis():
    """
    Run AI diagnosis on the currently uploaded dataset.

    Returns:
        Dataset-wide diagnosis containing:
            - Dataset information
            - Diagnosis summary
            - One diagnosis result per column
            - Applicable taxonomies
            - Suggested methods
            - Evidence and explanations
    """

    return DiagnosisService.run_diagnosis()


# ==========================================================
# GET STORED DATASET DIAGNOSIS
# ==========================================================

@router.get("/")
def get_dataset_diagnosis():
    """
    Retrieve the latest completed dataset diagnosis.
    """

    return DiagnosisService.get_diagnosis()


# ==========================================================
# CLEAR DATASET DIAGNOSIS
# ==========================================================

@router.delete("/")
def clear_dataset_diagnosis():
    """
    Clear the stored dataset diagnosis and its selections.
    """

    return DiagnosisService.clear_diagnosis()
