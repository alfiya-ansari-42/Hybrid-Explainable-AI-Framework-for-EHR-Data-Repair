
"""
Project Configuration

Hybrid Explainable AI Framework for Automated
Electronic Health Record Data Repair
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ==========================================================
# Project Directories
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets"

OUTPUT_DIR = BASE_DIR / "outputs"

ASSESSMENT_DIR = OUTPUT_DIR / "assessments"

REPORT_DIR = OUTPUT_DIR / "reports"

REPAIR_LOG_DIR = OUTPUT_DIR / "repair_logs"

LOG_DIR = OUTPUT_DIR / "logs"


# ==========================================================
# OpenAI Configuration
# ==========================================================

# Load variables from the project's .env file.
load_dotenv(BASE_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY is not set. "
        "Add your OpenAI API key to the project's .env file."
    )

# GPT-6 Astra configuration.
# The OPENAI_MODEL environment variable overrides this default.
OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-6-luna"
)


# ==========================================================
# Framework Configuration
# ==========================================================

RANDOM_STATE = 42

MAX_SAMPLE_ROWS = 10

DISPLAY_ROWS = 10

CONFIDENCE_THRESHOLD = 0.80


# ==========================================================
# Create Required Directories
# ==========================================================

for directory in (
    OUTPUT_DIR,
    ASSESSMENT_DIR,
    REPORT_DIR,
    REPAIR_LOG_DIR,
    LOG_DIR,
):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )
