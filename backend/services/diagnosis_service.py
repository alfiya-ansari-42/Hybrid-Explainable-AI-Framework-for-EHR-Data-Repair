"""
Dataset Diagnosis Service

Connects the dataset-wide diagnosis engine to the
application state and backend API.

This service is independent of the existing manual
Quality Assessment and Repair workflow.

It does not:
    - Modify the uploaded dataframe.
    - Execute repairs.
    - Change the manually selected column.
    - Change the manually selected taxonomy.
    - Modify existing assessment results.
    - Modify completed repair operations.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import HTTPException

from backend.core.state import app_state

from modules.layer3_method_selection.dataset_diagnosis.diagnosis_engine import (
    DatasetDiagnosisEngine,
)


logger = logging.getLogger(__name__)


class DiagnosisService:
    """Application service for dataset-wide AI diagnosis."""

    # ========================================================
    # RUN DATASET DIAGNOSIS
    # ========================================================

    @staticmethod
    def run_diagnosis(
        filename: str | None = None,
    ) -> dict[str, Any]:
        """
        Run dataset-wide diagnosis for the currently uploaded dataset.

        The original dataframe and existing manual workflow state
        are not modified.
        """

        # 1. Validate uploaded dataset.
        dataset = app_state.dataset

        if dataset is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Please upload a dataset before running "
                    "AI diagnosis."
                ),
            )

        if getattr(dataset, "current_data", None) is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "The uploaded dataset does not contain "
                    "usable data."
                ),
            )

        # 2. Initialize diagnosis engine.
        try:
            engine = DatasetDiagnosisEngine()
        except Exception:
            # Log the traceback locally. Do not log API keys,
            # prompt contents, or patient records.
            logger.exception(
                "Dataset diagnosis engine initialization failed."
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    "Unable to initialize the dataset diagnosis "
                    "engine. Check the server configuration and "
                    "backend logs."
                ),
            ) from None

        # 3. Execute diagnosis.
        try:
            diagnosis = engine.diagnose(
                dataset=dataset,
                filename=filename,
            )

        except HTTPException:
            raise

        except ValueError as exc:
            logger.exception(
                "Dataset diagnosis validation failed."
            )
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        except TypeError as exc:
            logger.exception(
                "Dataset diagnosis encountered a type error."
            )
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        except Exception:
            # This is the important diagnostic change:
            # the full traceback will now appear in the backend
            # terminal while the client receives a safe message.
            logger.exception(
                "Dataset diagnosis execution failed."
            )
            raise HTTPException(
                status_code=502,
                detail=(
                    "Dataset diagnosis could not be completed. "
                    "Check the backend terminal for the detailed "
                    "error traceback."
                ),
            ) from None

        # 4. Validate result.
        if not isinstance(diagnosis, dict):
            logger.error(
                "Diagnosis engine returned %s instead of dict.",
                type(diagnosis).__name__,
            )
            raise HTTPException(
                status_code=500,
                detail=(
                    "The diagnosis engine returned an invalid result."
                ),
            )

        if diagnosis.get("status") != "completed":
            logger.error(
                "Diagnosis engine returned unexpected status: %r",
                diagnosis.get("status"),
            )
            raise HTTPException(
                status_code=500,
                detail=(
                    "Dataset diagnosis did not complete successfully."
                ),
            )

        # 5. Store diagnosis separately.
        app_state.dataset_diagnosis = diagnosis

        # A new diagnosis invalidates previous recommendation
        # selections, but does not modify the manual workflow.
        app_state.diagnosis_selections.clear()

        # 6. Return result.
        return diagnosis

    # ========================================================
    # GET STORED DIAGNOSIS
    # ========================================================

    @staticmethod
    def get_diagnosis() -> dict[str, Any]:
        """Return the diagnosis currently stored in application state."""

        if app_state.dataset is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload a dataset first.",
            )

        diagnosis = app_state.dataset_diagnosis

        if not isinstance(diagnosis, dict):
            raise HTTPException(
                status_code=404,
                detail=(
                    "No dataset diagnosis is available. "
                    "Run AI diagnosis first."
                ),
            )

        return diagnosis

    # ========================================================
    # CLEAR STORED DIAGNOSIS
    # ========================================================

    @staticmethod
    def clear_diagnosis() -> dict[str, Any]:
        """
        Clear the dataset diagnosis and its pending selections.

        Does not modify the dataset or existing repair workflow.
        """

        app_state.clear_diagnosis()

        return {
            "success": True,
            "message": "Dataset diagnosis cleared successfully.",
        }
