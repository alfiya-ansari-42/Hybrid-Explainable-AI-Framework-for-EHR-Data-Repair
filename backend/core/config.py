# backend/core/config.py

import os
from pathlib import Path


# ==========================================================
# Project Paths
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
REPORT_DIR = DATA_DIR / "reports"
TEMP_DIR = DATA_DIR / "temp"


# Create required directories automatically
for directory in (
    DATA_DIR,
    UPLOAD_DIR,
    OUTPUT_DIR,
    REPORT_DIR,
    TEMP_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


# ==========================================================
# Application Settings
# ==========================================================

APP_NAME = os.getenv(
    "APP_NAME",
    "Hybrid Explainable AI Framework for Automated EHR Data Repair",
)

APP_VERSION = os.getenv(
    "APP_VERSION",
    "1.0.0",
)

DEBUG = os.getenv(
    "DEBUG",
    "False",
).lower() in {"true", "1", "yes"}


# ==========================================================
# API / CORS Settings
# ==========================================================

FRONTEND_URL = os.getenv(
    "FRONTEND_URL",
    "http://localhost:5173",
)

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        FRONTEND_URL,
    ).split(",")
    if origin.strip()
]


# ==========================================================
# Dataset Settings
# ==========================================================

MAX_UPLOAD_SIZE_MB = int(
    os.getenv(
        "MAX_UPLOAD_SIZE_MB",
        "100",
    )
)

MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

ALLOWED_DATASET_EXTENSIONS = {
    ".csv",
    ".xlsx",
    ".xls",
    ".json",
}


# ==========================================================
# Repair Settings
# ==========================================================

# Number of rows shown in repair/review responses.
# The complete affected-row count must still be preserved
# separately by the repair services.
DEFAULT_REPAIR_PREVIEW_LIMIT = int(
    os.getenv(
        "DEFAULT_REPAIR_PREVIEW_LIMIT",
        "50",
    )
)

MAX_REPAIR_PREVIEW_LIMIT = int(
    os.getenv(
        "MAX_REPAIR_PREVIEW_LIMIT",
        "1000",
    )
)


# ==========================================================
# Error Taxonomy
# ==========================================================

ERROR_TAXONOMIES = [
    "Placeholder Values",
    "Duplicate Records",
    "Statistical Anomalies",
    "Implausible Values",
    "Temporal Inconsistencies",
    "Unit Inconsistencies",
    "Semantic & Contextual Inconsistencies",
]


# Taxonomies handled by the LLM-based repair layer only.
LLM_ONLY_TAXONOMIES = {
    "Implausible Values",
    "Temporal Inconsistencies",
    "Unit Inconsistencies",
}


# Taxonomies suitable for rule-based / deterministic repair.
RULE_BASED_TAXONOMIES = {
    "Placeholder Values",
    "Duplicate Records",
    "Statistical Anomalies",
}


# ==========================================================
# LLM Settings
# ==========================================================

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY",
    "",
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "gpt-6-luna"
)

LLM_TEMPERATURE = float(
    os.getenv(
        "LLM_TEMPERATURE",
        "0.0",
    )
)

LLM_MAX_TOKENS = int(
    os.getenv(
        "LLM_MAX_TOKENS",
        "2000",
    )
)


# ==========================================================
# Validation / Processing Settings
# ==========================================================

RANDOM_STATE = int(
    os.getenv(
        "RANDOM_STATE",
        "42",
    )
)

MAX_SAMPLE_ROWS = int(
    os.getenv(
        "MAX_SAMPLE_ROWS",
        "1000",
    )
)


# ==========================================================
# Environment Helpers
# ==========================================================

def is_debug() -> bool:
    """Return whether debug mode is enabled."""
    return DEBUG


def get_upload_dir() -> Path:
    """Return the dataset upload directory."""
    return UPLOAD_DIR


def get_output_dir() -> Path:
    """Return the processed-output directory."""
    return OUTPUT_DIR


def get_report_dir() -> Path:
    """Return the report directory."""
    return REPORT_DIR


def get_temp_dir() -> Path:
    """Return the temporary-file directory."""
    return TEMP_DIR


def is_allowed_dataset(filename: str) -> bool:
    """Check whether a dataset file extension is supported."""
    return Path(filename).suffix.lower() in ALLOWED_DATASET_EXTENSIONS


def is_llm_only_taxonomy(taxonomy: str) -> bool:
    """Check whether a taxonomy must use the LLM repair layer."""
    return taxonomy in LLM_ONLY_TAXONOMIES


def is_supported_taxonomy(taxonomy: str) -> bool:
    """Check whether a taxonomy belongs to the thesis taxonomy."""
    return taxonomy in ERROR_TAXONOMIES