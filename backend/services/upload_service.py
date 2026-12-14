import tempfile
from pathlib import Path

from fastapi import HTTPException, UploadFile

from backend.core.config import (
    ALLOWED_DATASET_EXTENSIONS,
    MAX_UPLOAD_SIZE_BYTES,
)
from backend.core.state import app_state

from modules.layer1_data_acquisition.uploader import DatasetUploader
from modules.layer1_data_acquisition.validator import DatasetValidator
from modules.layer1_data_acquisition.preprocessor import DatasetPreprocessor


class UploadService:
    """
    Service responsible for uploading, validating, preprocessing,
    and initializing a new repair session.
    """

    @staticmethod
    async def upload_dataset(file: UploadFile):

        # ---------------------------------
        # File Validation
        # ---------------------------------

        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="Please select a dataset file.",
            )

        extension = Path(file.filename).suffix.lower()

        if extension not in ALLOWED_DATASET_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Unsupported dataset file type. "
                    f"Supported types: "
                    f"{', '.join(sorted(ALLOWED_DATASET_EXTENSIONS))}"
                ),
            )

        temp_path = None

        try:
            # ---------------------------------
            # Read Uploaded File
            # ---------------------------------

            file_content = await file.read()

            if not file_content:
                raise HTTPException(
                    status_code=400,
                    detail="The uploaded dataset is empty.",
                )

            if len(file_content) > MAX_UPLOAD_SIZE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Uploaded dataset exceeds the maximum allowed size.",
                )

            # ---------------------------------
            # Save Uploaded File Temporarily
            # ---------------------------------

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=extension,
            ) as temp:
                temp.write(file_content)
                temp_path = Path(temp.name)

            # ---------------------------------
            # Load Dataset
            # ---------------------------------

            dataset = DatasetUploader.load(temp_path)

            # ---------------------------------
            # Validate Dataset
            # ---------------------------------

            validation = DatasetValidator.validate(dataset)

            if validation.has_errors:
                raise HTTPException(
                    status_code=400,
                    detail=validation.errors,
                )

            # ---------------------------------
            # Preprocess Dataset
            # ---------------------------------

            dataset = DatasetPreprocessor.preprocess(dataset)

            if dataset is None:
                raise HTTPException(
                    status_code=422,
                    detail="Dataset preprocessing returned no dataset.",
                )

            dataframe = dataset.current_data

            if dataframe is None:
                raise HTTPException(
                    status_code=422,
                    detail="Dataset contains no usable data.",
                )

            # ---------------------------------
            # Start New Repair Session
            # ---------------------------------

            app_state.reset()
            app_state.dataset = dataset

            # ---------------------------------
            # Dataset Information
            # ---------------------------------

            missing_values = (
                dataframe.isna()
                .sum()
                .to_dict()
            )

            duplicate_rows = int(
                dataframe.duplicated()
                .sum()
            )

            preview = (
                dataframe
                .head(5)
                .fillna("")
                .to_dict(orient="records")
            )

            # ---------------------------------
            # Return Upload Result
            # ---------------------------------

            return {
                "success": True,
                "message": "Dataset uploaded successfully.",
                "filename": file.filename,
                "rows": dataset.rows,
                "columns": dataset.columns,
                "column_names": dataset.column_names,
                "missing_values": missing_values,
                "duplicate_rows": duplicate_rows,
                "preview": preview,
            }

        except HTTPException:
            raise

        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=str(e),
            ) from e

        finally:
            # ---------------------------------
            # Remove Temporary File
            # ---------------------------------

            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except Exception:
                    pass