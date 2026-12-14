# backend/core/exceptions.py


class AppException(Exception):
    """Base exception for the backend application."""

    def __init__(
        self,
        message: str = "An application error occurred.",
        status_code: int = 500,
        code: str = "APP_ERROR",
    ):
        self.message = message
        self.status_code = status_code
        self.code = code

        super().__init__(message)

    def to_dict(self) -> dict:
        return {
            "error": self.code,
            "message": self.message,
        }


# ==========================================================
# Dataset / Upload Exceptions
# ==========================================================

class DatasetError(AppException):
    """Base exception for dataset-related errors."""

    def __init__(
        self,
        message: str = "Dataset processing failed.",
        status_code: int = 400,
        code: str = "DATASET_ERROR",
    ):
        super().__init__(
            message=message,
            status_code=status_code,
            code=code,
        )


class DatasetNotFoundError(DatasetError):
    """Raised when the requested dataset cannot be found."""

    def __init__(
        self,
        message: str = "Dataset not found.",
    ):
        super().__init__(
            message=message,
            status_code=404,
            code="DATASET_NOT_FOUND",
        )


class UnsupportedFileTypeError(DatasetError):
    """Raised when an uploaded file type is not supported."""

    def __init__(
        self,
        message: str = "Unsupported dataset file type.",
    ):
        super().__init__(
            message=message,
            status_code=400,
            code="UNSUPPORTED_FILE_TYPE",
        )


class InvalidDatasetError(DatasetError):
    """Raised when a dataset cannot be read or processed."""

    def __init__(
        self,
        message: str = "The dataset is invalid or could not be processed.",
    ):
        super().__init__(
            message=message,
            status_code=422,
            code="INVALID_DATASET",
        )


# ==========================================================
# Processing Exceptions
# ==========================================================

class ProcessingError(AppException):
    """Base exception for data-processing failures."""

    def __init__(
        self,
        message: str = "Data processing failed.",
        status_code: int = 500,
        code: str = "PROCESSING_ERROR",
    ):
        super().__init__(
            message=message,
            status_code=status_code,
            code=code,
        )


class ProfilingError(ProcessingError):
    """Raised when dataset profiling fails."""

    def __init__(
        self,
        message: str = "Dataset profiling failed.",
    ):
        super().__init__(
            message=message,
            status_code=500,
            code="PROFILING_ERROR",
        )


class AssessmentError(ProcessingError):
    """Raised when data-quality assessment fails."""

    def __init__(
        self,
        message: str = "Data-quality assessment failed.",
    ):
        super().__init__(
            message=message,
            status_code=500,
            code="ASSESSMENT_ERROR",
        )


# ==========================================================
# Repair Exceptions
# ==========================================================

class RepairError(ProcessingError):
    """Base exception for repair-related failures."""

    def __init__(
        self,
        message: str = "Data repair failed.",
        status_code: int = 500,
        code: str = "REPAIR_ERROR",
    ):
        super().__init__(
            message=message,
            status_code=status_code,
            code=code,
        )


class RepairNotFoundError(RepairError):
    """Raised when a repair proposal cannot be found."""

    def __init__(
        self,
        message: str = "Repair proposal not found.",
    ):
        super().__init__(
            message=message,
            status_code=404,
            code="REPAIR_NOT_FOUND",
        )


class RepairApprovalError(RepairError):
    """Raised when a repair approval/review operation fails."""

    def __init__(
        self,
        message: str = "Repair approval operation failed.",
    ):
        super().__init__(
            message=message,
            status_code=400,
            code="REPAIR_APPROVAL_ERROR",
        )


class UnsupportedTaxonomyError(RepairError):
    """Raised when an unsupported error taxonomy is requested."""

    def __init__(
        self,
        taxonomy: str,
    ):
        super().__init__(
            message=f"Unsupported error taxonomy: {taxonomy}",
            status_code=400,
            code="UNSUPPORTED_TAXONOMY",
        )


# ==========================================================
# LLM Exceptions
# ==========================================================

class LLMError(AppException):
    """Base exception for LLM-related failures."""

    def __init__(
        self,
        message: str = "LLM processing failed.",
        status_code: int = 500,
        code: str = "LLM_ERROR",
    ):
        super().__init__(
            message=message,
            status_code=status_code,
            code=code,
        )


class LLMConfigurationError(LLMError):
    """Raised when the LLM is not configured correctly."""

    def __init__(
        self,
        message: str = "LLM configuration is missing or invalid.",
    ):
        super().__init__(
            message=message,
            status_code=500,
            code="LLM_CONFIGURATION_ERROR",
        )


class LLMResponseError(LLMError):
    """Raised when an LLM response cannot be processed."""

    def __init__(
        self,
        message: str = "Invalid or unusable LLM response.",
    ):
        super().__init__(
            message=message,
            status_code=502,
            code="LLM_RESPONSE_ERROR",
        )


# ==========================================================
# State / Resource Exceptions
# ==========================================================

class StateError(AppException):
    """Raised when an invalid application state is encountered."""

    def __init__(
        self,
        message: str = "Invalid application state.",
    ):
        super().__init__(
            message=message,
            status_code=409,
            code="STATE_ERROR",
        )


class ResourceNotFoundError(AppException):
    """Raised when a requested application resource is missing."""

    def __init__(
        self,
        message: str = "Requested resource not found.",
    ):
        super().__init__(
            message=message,
            status_code=404,
            code="RESOURCE_NOT_FOUND",
        )