"""FastAPI entry point for PSYNERGY AI."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.contracts.schemas import HealthResponse

load_dotenv()

APP_NAME = os.getenv("APP_NAME", "PSYNERGY AI")
APP_ENV = os.getenv("APP_ENV", "development")
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    application = FastAPI(
        title=APP_NAME,
        version="0.1.0",
        description="Multi-Agent AI Framework for Personalized and Proactive Psychological Health Support",
    )

    allowed_origins = list(
        {
            FRONTEND_ORIGIN,
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        }
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    api_v1 = APIRouter(prefix="/api/v1")

    @api_v1.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check() -> HealthResponse:
        """Verify that the PSYNERGY AI backend service is running."""
        return HealthResponse(
            status="ok",
            app_name=APP_NAME,
            environment=APP_ENV,
        )

    application.include_router(api_v1)
    return application


app = create_app()
