import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.artifacts import ArtifactError, verify_artifacts
from backend.database import (
    DatabaseConfigurationError,
    get_database_url,
    get_engine,
)
from backend.api.counterfactual import router as counterfactual_router
from backend.api.decision import router as decision_router
from backend.api.explain import router as explain_router
from backend.api.forecast import router as forecast_router
from backend.api.network import router as network_router
from backend.api.incidents import router as incidents_router
from backend.api.soc import router as soc_router
from backend.api.stream import router as stream_router


def _get_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    if raw.strip():
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

@asynccontextmanager
async def lifespan(_: FastAPI):
    get_database_url()
    yield


app = FastAPI(
    title="ThreatMind API",
    description="Predictive Cyber Attack World Model with Counterfactual Defense Planning",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(ArtifactError)
async def artifact_error_handler(
    _: Request,
    exc: ArtifactError,
) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": {
                "status": "unavailable",
                "service": "inference",
                "error": str(exc),
            }
        },
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(network_router)
app.include_router(counterfactual_router)
app.include_router(explain_router)
app.include_router(forecast_router)
app.include_router(decision_router)
app.include_router(soc_router)
app.include_router(incidents_router)
app.include_router(stream_router)


@app.get("/")
def root():
    return {
        "project": "ThreatMind",
        "status": "online",
        "version": "1.0.0",
    }


@app.get("/health")
def health():
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unavailable",
                "service": "threatmind-backend",
                "error": "Database connectivity check failed. Verify DATABASE_URL and database availability.",
            },
        ) from exc

    return {
        "status": "healthy",
        "service": "threatmind-backend",
    }


@app.get("/ready")
def readiness():
    database_ready = True
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
    except (DatabaseConfigurationError, SQLAlchemyError):
        database_ready = False

    try:
        artifact_report = verify_artifacts(required_only=True)
    except ArtifactError as exc:
        artifact_report = {
            "ready": False,
            "required_failures": [],
            "error": str(exc),
        }

    inference_ready = artifact_report["ready"]
    response = {
        "status": "ready" if database_ready and inference_ready else "unavailable",
        "checks": {
            "database": {
                "status": "healthy" if database_ready else "unavailable",
            },
            "inference_artifacts": {
                "status": "ready" if inference_ready else "unavailable",
                "required_failures": artifact_report["required_failures"],
                "error": artifact_report.get("error"),
            },
        },
    }
    if not database_ready or not inference_ready:
        raise HTTPException(status_code=503, detail=response)
    return response