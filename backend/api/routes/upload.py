from fastapi import APIRouter, File, UploadFile

from backend.services.upload_service import UploadService


router = APIRouter()


@router.post("/")
async def upload_dataset(
    file: UploadFile = File(...),
):
    """
    Upload, validate, preprocess, and initialize
    a new repair session.
    """

    return await UploadService.upload_dataset(
        file
    )