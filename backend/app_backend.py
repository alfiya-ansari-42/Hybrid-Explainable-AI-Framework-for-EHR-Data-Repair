
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import (
    upload,
    profiling,
    diagnosis,  # NEW: Dataset-wide AI diagnosis
    column_selection,
    assessment,
    method_selection,
    execution,
    repair,
    direct_resolution,
    audit,
    reports,
    explainability,
    download,
    dashboard,
)


app = FastAPI(
    title="Hybrid Explainable AI Framework for Automated EHR Data Repair",
    version="1.0.0",
)


# ==========================================================
# CORS CONFIGURATION
# ==========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================================
# ROOT / HEALTH
# ==========================================================

@app.get("/")
def root():
    return {
        "message": "Backend is running",
        "status": "ok",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
    }


# ==========================================================
# DASHBOARD
# ==========================================================

app.include_router(
    dashboard.router,
)


# ==========================================================
# LAYER 1 - DATA ACQUISITION
# ==========================================================

app.include_router(
    upload.router,
    prefix="/api/upload",
    tags=["1. Upload Dataset"],
)

app.include_router(
    profiling.router,
    prefix="/api/profiling",
    tags=["2. Data Profiling"],
)


# ==========================================================
# NEW: DATASET-WIDE AI DIAGNOSIS
# ==========================================================

app.include_router(
    diagnosis.router,
    prefix="/api/diagnosis",
    tags=["3. AI Dataset Diagnosis"],
)


# ==========================================================
# LAYER 2 - DATA QUALITY ASSESSMENT
# ==========================================================

app.include_router(
    column_selection.router,
    prefix="/api/columns",
    tags=["4. Column Selection"],
)

app.include_router(
    assessment.router,
    prefix="/api/assessment",
    tags=["5. Quality Assessment"],
)


# ==========================================================
# LAYER 3 - LLM METHOD SELECTION
# ==========================================================

app.include_router(
    method_selection.router,
    prefix="/api/method-selection",
    tags=["6. LLM Method Selection"],
)


# ==========================================================
# LAYER 4 - REPAIR EXECUTION MODE
# ==========================================================

app.include_router(
    execution.router,
    prefix="/api/execution",
    tags=["7. Repair Execution Mode"],
)


# ==========================================================
# DIRECT AUTOMATED RESOLUTION
# ==========================================================

app.include_router(
    direct_resolution.router,
    prefix="/api/direct-resolution",
    tags=["8. Direct Automated Resolution"],
)


# ==========================================================
# LAYER 5 - HYBRID REPAIR
# ==========================================================

app.include_router(
    repair.router,
    prefix="/api/repair",
    tags=["9. Hybrid Repair"],
)


# ==========================================================
# LAYER 6 - EXPLAINABILITY
# ==========================================================

app.include_router(
    explainability.router,
    prefix="/api/explainability",
    tags=["10. Explainability"],
)


# ==========================================================
# LAYER 7 - AUDIT
# ==========================================================

app.include_router(
    audit.router,
    prefix="/api/audit",
    tags=["11. Audit Framework"],
)


# ==========================================================
# LAYER 8 - REPORTS
# ==========================================================

app.include_router(
    reports.router,
    prefix="/api/reports",
    tags=["12. Reports"],
)


# ==========================================================
# LAYER 9 - DOWNLOAD
# ==========================================================

app.include_router(
    download.router,
    prefix="/api/download",
    tags=["13. Download"],
)
